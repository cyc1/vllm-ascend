# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend layout adaptation for vLLM's native offloading connector."""

# =============================================================================
# 【源码阅读导读】Ascend 原生 KV Offload 连接器：布局规范化边界
#
# 文件职责：
#   把 Ascend 上“非标准”的 KV cache 布局（K/V 分离的多张量、packed tensor、
#   SFA indexer 的稀疏缓存、Mamba 的多状态张量）翻译成上游 vLLM 原生 offload
#   框架能够理解的规范形式 CanonicalKVCaches：一组二维 int8
#   [num_blocks, page_size_bytes] 的零拷贝视图 + 每层/每组的引用关系。
#   整个过程只做视图构造，不复制数据。
#
# 在整体链路中的位置：
#   Scheduler 侧仍沿用上游 OffloadingConnector（负责准入、eviction、CPU 块管理）；
#   本文件只替换 Worker 侧的规范化边界 AscendOffloadingConnectorWorker，
#   其上游是 vllm ...offloading.worker.OffloadingConnectorWorker。
#   下游由 NPUOffloadingWorker（cpu_npu.py）按这些规范视图建立 NPU/CPU 双份张量，
#   并交给 SingleDirectionNPUOffloadingHandler 执行批量 DMA。
#
# 阅读顺序 / 关键类：
#   1. _make_int8_block_view      —— 单个张量 -> [blocks, page_bytes] 视图（含连续性校验）
#   2. _canonicalize_split_cache  —— 多分量张量（K/V、scale、recurrent state）合并/择一
#   3. AscendOffloadingConnectorWorker.register_kv_caches —— 主入口：按组回填 refs
#   4. AscendOffloadingConnector  —— 构造期把上游 worker 替换为 Ascend 版本
#
# 关键概念：
#   - canonical tensor：一份物理存储只登记一次，多个 layer 通过 CanonicalKVCacheRef 引用；
#   - page mapping：描述“逻辑页 -> 本地页”的映射，仅在单个视图覆盖整页时可用；
#   - packed tensor：一个张量里连续存放 K 和 V，block_stride 非零表示块间有额外步长；
#   - HISPARSE_INDEXER 组：SFA/DSA 的 topk indexer 缓存，走 hisparse 专门的视图转换。
#
# 注意：
#   - 只登记调度器真正会 offload 的组（get_offloading_group_ids），否则组数与
#     GPULoadStoreSpec.group_sizes 不一致会导致 block id 错位；
#   - 所有布局裁剪都必须保留原始物理 stride，copy 大小用 unpadded 页大小；
#   - 若发现布局无需适配，直接回落上游实现，避免重复逻辑。
# =============================================================================

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    MambaSpec,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
)

from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import get_kv_cache_tensor_layers


def _make_int8_block_view(
    tensor: torch.Tensor,
    num_blocks: int,
    physical_blocks_per_manager_block: int,
    bytes_per_physical_block: int,
) -> torch.Tensor:
    """Build a zero-copy ``[num_blocks, page_bytes]`` cache view."""
    # 【阅读提示】零拷贝构造 int8 二维视图：复用原张量的 untyped storage，
    # 用 as_strided 把“一个 manager block = N 个物理 block”表达成一次 strided 读取。
    # 顺带做三项硬校验：块内载荷连续、物理块不重叠、跨块合并不接受非连续 stride。
    required_blocks = num_blocks * physical_blocks_per_manager_block
    if tensor.ndim < 1 or tensor.shape[0] < required_blocks:
        # 物理块数不足：一个 manager block 需要连续拼接 N 个物理块。
        raise ValueError(
            "KV cache tensor has too few physical blocks: "
            f"shape={tuple(tensor.shape)}, num_blocks={num_blocks}, "
            "physical_blocks_per_manager_block="
            f"{physical_blocks_per_manager_block}"
        )

    element_size = tensor.element_size()
    physical_stride_bytes = tensor.stride(0) * element_size
    expected_stride = 1
    for size, stride in zip(reversed(tensor.shape[1:]), reversed(tensor.stride()[1:])):
        # 从最内层维度向外校验块内载荷连续：stride 必须等于累积尺寸。
        if size > 1 and stride != expected_stride:
            raise ValueError(
                "Cannot offload an Ascend KV cache whose block payload is "
                f"non-contiguous: shape={tuple(tensor.shape)}, "
                f"stride={tensor.stride()}"
            )
        expected_stride *= size
    if physical_stride_bytes < bytes_per_physical_block:
        # 相邻物理块共享存储（stride 小于块大小）会让 DMA 读写区域重叠。
        raise ValueError(
            "Ascend KV cache blocks overlap in storage: "
            f"stride_bytes={physical_stride_bytes}, "
            f"physical_block_bytes={bytes_per_physical_block}"
        )
    if physical_blocks_per_manager_block > 1 and physical_stride_bytes != bytes_per_physical_block:
        # 合并多块时要求块间无空隙，否则单一 strided 视图无法正确表达。
        raise ValueError(
            "Cannot coalesce a non-contiguous Ascend KV cache layout: "
            f"stride_bytes={physical_stride_bytes}, "
            f"physical_block_bytes={bytes_per_physical_block}"
        )

    page_size_bytes = bytes_per_physical_block * physical_blocks_per_manager_block
    manager_stride_bytes = physical_stride_bytes * physical_blocks_per_manager_block
    byte_offset = tensor.storage_offset() * element_size
    # set_ 复用原 storage 构造 int8 视图，as_strided 再表达 manager block 的行布局。
    raw = torch.empty(0, dtype=torch.int8, device=tensor.device).set_(tensor.untyped_storage())
    return torch.as_strided(
        raw,
        (num_blocks, page_size_bytes),
        (manager_stride_bytes, 1),
        byte_offset,
    )


def _canonicalize_split_cache(
    cache_parts: Sequence[torch.Tensor],
    num_blocks: int,
    unpadded_page_size_bytes: int,
) -> tuple[tuple[torch.Tensor, int], ...]:
    """Canonicalize separate K/V, scale, or recurrent-state tensors."""
    # 【阅读提示】处理“K/V 分离”这类多分量缓存：先按分量大小降序尝试找到一个
    # 覆盖全部分量首块的整页视图（backends 常同时暴露分量 view 与 full-page view）；
    # 找不到则退化为逐分量 canonicalize，并用 page_size 能否整除来确认覆盖完整。
    # 返回 (视图, 每块字节数) 列表，调用方据此决定是否还可用 page mapping。
    parts = tuple(cache_parts)
    if not parts or any(not isinstance(part, torch.Tensor) for part in parts):
        # 空缓存或含非张量分量直接报错：后续 stride 计算依赖张量语义。
        raise TypeError("An Ascend KV cache must contain one or more tensors")

    part_block_bytes = tuple(math.prod(part.shape[1:]) * part.element_size() for part in parts)
    if any(size <= 0 for size in part_block_bytes):
        # 任一分量为空都无法拼出完整逻辑页。
        raise ValueError("Ascend KV cache components must be non-empty")

    # Some backends expose component views and an overlapping full-page view.
    # Use the full view only if it really contains every component's first
    # physical block; comparing shapes alone can silently omit V or scales.
    # 中文：部分后端同时暴露分量视图与重叠的整页视图。只有整页视图确实覆盖
    # 每个分量的首个物理块时才采用它；只比较 shape 可能悄悄漏掉 V 或 scales。
    selected: tuple[tuple[torch.Tensor, int], ...] | None = None
    # 按分量字节数降序试：最可能覆盖整页的候选排在最前。
    for part, part_bytes in sorted(zip(parts, part_block_bytes), key=lambda item: item[1], reverse=True):
        if unpadded_page_size_bytes % part_bytes:
            # 分量大小不能整除整页，说明它代表不了完整页，跳过。
            continue
        factor = unpadded_page_size_bytes // part_bytes
        candidate_start = part.data_ptr()
        candidate_end = candidate_start + part_bytes
        candidate_storage_ptr = part.untyped_storage().data_ptr()
        # 同一 storage 且地址区间覆盖全部分量，才算真正的 full-page 视图。
        contains_all_parts = all(
            other.untyped_storage().data_ptr() == candidate_storage_ptr
            and candidate_start <= other.data_ptr()
            and other.data_ptr() + other_bytes <= candidate_end
            for other, other_bytes in zip(parts, part_block_bytes)
        )
        if contains_all_parts and part.shape[0] >= num_blocks * factor:
            selected = ((part, part_bytes),)
            break

    if selected is None:
        # 无整页视图则退化为逐分量登记，但总量必须正好覆盖一个逻辑页。
        bytes_per_physical_block = sum(part_block_bytes)
        if unpadded_page_size_bytes % bytes_per_physical_block:
            raise ValueError(
                "Ascend KV cache components do not cover one logical page: "
                f"component_bytes={part_block_bytes}, "
                f"page_size_bytes={unpadded_page_size_bytes}"
            )
        selected = tuple(zip(parts, part_block_bytes))

    bytes_per_physical_block = sum(size for _, size in selected)
    # factor 表示一个逻辑页由几个物理块拼成，传给视图构造决定行内合并数。
    factor = unpadded_page_size_bytes // bytes_per_physical_block
    return tuple(
        (
            _make_int8_block_view(
                part,
                num_blocks,
                factor,
                part_bytes,
            ),
            part_bytes * factor,
        )
        for part, part_bytes in selected
    )


class AscendOffloadingConnectorWorker(OffloadingConnectorWorker):
    """Offloading worker boundary supporting Ascend's split KV layouts."""

    # 【阅读提示】这是本文件的核心：替换上游 worker 的“KV cache 规范化边界”。
    # 流程：1) 只取调度器实际 offload 的组；2) 探测是否真的需要布局适配
    # （Attention 组拿到多张量 / Mamba 组拿到 list），否则直接交回上游实现；
    # 3) 逐层把 K/V 分离、packed、SFA indexer、Mamba 缓存规范化为 int8 二维视图；
    # 4) 用 derive_canonical_mappings 生成可选 page mapping，最后 _init_worker。
    # 注意 add_view 以 (data_ptr, stride0, shape1) 去重，保证同存储只登记一次。
    def register_kv_caches(
        self,
        kv_caches: dict[
            str,
            torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        ],
    ) -> None:
        kv_cache_config = self.kv_cache_config
        # 只登记调度器真正 offload 的组，保证组数与下游 GPULoadStoreSpec 一致。
        # Only the groups the scheduler actually offloads, i.e. the same
        # selection as vLLM's native offloading worker. Hybrid models expose
        # extra non-prefix-cacheable groups (e.g. DeepSeek-V4.1 Engram and
        # sparse attention); registering those here would make the group count
        # diverge from GPULoadStoreSpec.group_sizes and misalign block ids.
        selected_groups = tuple(
            kv_cache_config.kv_cache_groups[group_id] for group_id in get_offloading_group_ids(kv_cache_config)
        )

        requires_layout_adaptation = False
        # 探测是否存在 Ascend 特有布局：Attention 组多张量、Mamba 组 list。
        for group in selected_groups:
            group_spec = get_group_layout(group)
            per_layer_specs = group_spec.kv_cache_specs if isinstance(group_spec, UniformTypeKVCacheSpecs) else {}
            for layer_name in group.layer_names:
                layer_spec = per_layer_specs.get(layer_name, group_spec)
                layer_cache = kv_caches[layer_name]
                if (isinstance(layer_spec, AttentionSpec) and not isinstance(layer_cache, torch.Tensor)) or (
                    isinstance(layer_spec, MambaSpec) and isinstance(layer_cache, list)
                ):
                    requires_layout_adaptation = True
                    break
            if requires_layout_adaptation:
                break

        if not requires_layout_adaptation:
            # 标准布局直接交回上游实现，避免重复逻辑与行为分叉。
            super().register_kv_caches(kv_caches)  # type: ignore[arg-type]
            return

        num_blocks = kv_cache_config.num_blocks
        # 由上游生成 page mapping（逻辑页 -> 本地页），仅部分布局可用。
        mappings = derive_canonical_mappings(
            self.vllm_config,
            kv_cache_config,
            kv_caches,  # type: ignore[arg-type]
        )
        # packed 层的块 stride 可能大于逻辑页大小，需按下标单独判断。
        layer_is_packed = {
            layer_name: bool(kv_tensor.block_stride)
            for kv_tensor in kv_cache_config.kv_cache_tensors
            for layer_name in get_kv_cache_tensor_layers(kv_tensor)
        }

        canonical_tensors: list[CanonicalKVCacheTensor] = []
        # key=(data_ptr, stride0, shape1) -> 张量下标，用于同一物理存储去重。
        tensor_indices: dict[tuple[int, int, int], int] = {}
        refs_by_layer: dict[str, list[CanonicalKVCacheRef]] = {}

        def add_view(
            layer_name: str,
            tensor: torch.Tensor,
            copy_size_bytes: int,
            mapping: CanonicalPageMapping | None = None,
        ) -> None:
            # 【内部函数】登记一个 canonical 视图并按需建立 layer 引用：
            # 同 (data_ptr, stride, page 字节) 视为同一份存储，只登记一次。
            key = (tensor.data_ptr(), tensor.stride(0), tensor.shape[1])
            tensor_idx = tensor_indices.get(key)
            if tensor_idx is None:
                tensor_idx = len(canonical_tensors)
                tensor_indices[key] = tensor_idx
                canonical_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=tensor,
                        page_size_bytes=tensor.shape[1],
                    )
                )
            if mapping is not None:
                # page mapping 只描述完整本地页，大小必须与拷贝大小一致。
                assert mapping.local_page_size_bytes == copy_size_bytes
            refs_by_layer.setdefault(layer_name, []).append(
                CanonicalKVCacheRef(
                    tensor_idx=tensor_idx,
                    page_size_bytes=copy_size_bytes,
                    mapping=mapping,
                )
            )

        for group in selected_groups:
            group_spec = get_group_layout(group)
            per_layer_specs = group_spec.kv_cache_specs if isinstance(group_spec, UniformTypeKVCacheSpecs) else {}
            for layer_name in group.layer_names:
                # 同一层可能被多个组引用，已登记过就跳过，避免重复 ref。
                if layer_name in refs_by_layer:
                    continue
                layer_spec = per_layer_specs.get(layer_name, group_spec)
                layer_cache = kv_caches[layer_name]

                if isinstance(layer_spec, AttentionSpec):
                    if isinstance(layer_cache, torch.Tensor):
                        # 单张量：按 packed/non-packed 取块 stride 后构造 int8 视图。
                        page_size_bytes = layer_spec.page_size_bytes
                        element_size = layer_cache.element_size()
                        block_stride_bytes = (
                            layer_cache.stride(0) * element_size
                            if layer_is_packed.get(layer_name, False)
                            else page_size_bytes
                        )
                        raw = torch.empty(0, dtype=torch.int8, device=layer_cache.device).set_(
                            layer_cache.untyped_storage()
                        )
                        view = torch.as_strided(
                            raw,
                            (num_blocks, page_size_bytes),
                            (block_stride_bytes, 1),
                            layer_cache.storage_offset() * element_size,
                        )
                        add_view(
                            layer_name,
                            view,
                            layer_spec.unpadded_page_size_bytes,
                            mappings.get(layer_name),
                        )
                    elif isinstance(layer_cache, (tuple, list)):
                        if group.role is KVCacheGroupRole.HISPARSE_INDEXER and isinstance(
                            layer_spec, AscendSFAIndexerCacheSpec
                        ):
                            # SFA indexer 的稀疏缓存先转成可连续搬运的视图集合。
                            from vllm_ascend.hisparse.binding import hisparse_indexer_transfer_views

                            layer = self.vllm_config.compilation_config.static_forward_context[layer_name]
                            layer_cache = hisparse_indexer_transfer_views(layer_cache, layer)
                        views = _canonicalize_split_cache(
                            layer_cache,
                            num_blocks,
                            layer_spec.unpadded_page_size_bytes,
                        )
                        # A page mapping describes the complete local page and
                        # is valid only when one canonical view covers it. For
                        # genuinely split K/V refs, leave mapping unset rather
                        # than applying incorrect offsets to every component.
                        # 中文：page mapping 描述的是完整本地页，只有在单一规范视图
                        # 覆盖整页时才有效；真正的 K/V 分离视图宁可留空，也不要给
                        # 每个分量套用错误偏移。
                        mapping = mappings.get(layer_name) if len(views) == 1 else None
                        for view, copy_size_bytes in views:
                            add_view(
                                layer_name,
                                view,
                                copy_size_bytes,
                                mapping,
                            )
                    else:
                        raise TypeError(f"Unsupported KV cache type for {layer_name}: {type(layer_cache).__name__}")
                elif isinstance(layer_spec, MambaSpec):
                    # Mamba 的 conv/ssm 多状态以 list 给出，总字节需与 spec 对齐。
                    if not isinstance(layer_cache, list) or not layer_cache:
                        raise TypeError(f"Mamba KV cache for {layer_name} must be a non-empty list")
                    unpadded_page_size_bytes = sum(
                        math.prod(state.shape[1:]) * state.element_size() for state in layer_cache
                    )
                    expected_page_size_bytes = replace(layer_spec, page_size_padded=None).page_size_bytes
                    if unpadded_page_size_bytes != expected_page_size_bytes:
                        raise ValueError(
                            f"Mamba KV cache page size mismatch for {layer_name}: "
                            f"tensors={unpadded_page_size_bytes}, "
                            f"spec={expected_page_size_bytes}"
                        )
                    for view, copy_size_bytes in _canonicalize_split_cache(
                        layer_cache,
                        num_blocks,
                        unpadded_page_size_bytes,
                    ):
                        add_view(layer_name, view, copy_size_bytes)
                else:
                    raise NotImplementedError(f"Unsupported KV cache spec: {type(layer_spec).__name__}")

        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        for group in selected_groups:
            # 按组顺序拼接各层 refs，顺序必须与调度器下发的块规格严格对齐。
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in group.layer_names:
                group_refs.extend(refs_by_layer[layer_name])
            group_data_refs.append(group_refs)

        if not canonical_tensors:
            # 没有任何可搬运张量说明适配失败，报错避免空 worker 静默运行。
            raise ValueError("No KV cache tensors were registered for native offloading")
        # 交给上游完成 worker 初始化，后续 DMA 只认这份 CanonicalKVCaches。
        self._init_worker(
            CanonicalKVCaches(
                tensors=canonical_tensors,
                group_data_refs=group_data_refs,
            )
        )


class AscendOffloadingConnector(OffloadingConnector):
    """vLLM OffloadingConnector with an Ascend layout adapter."""

    # 【类说明】连接器装配入口：调度器侧完全沿用上游；worker 侧在 super().__init__
    # 建好上游 worker 后，原地替换成 AscendOffloadingConnectorWorker。
    # 上游创建的具体 worker 实例；None 表示当前是调度器角色。
    connector_worker: OffloadingConnectorWorker | None

    # 【阅读提示】先让上游按 role 建好 scheduler/worker，再把 worker 实例替换成
    # Ascend 版本（spec/vllm_config/kv_cache_config 相同）；scheduler 侧完全不动。
    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        # 调度器角色下 connector_worker 为 None，只有 worker 侧需要替换。
        connector_worker = self.connector_worker
        if connector_worker is not None:
            # 复用上游已建的 spec 与配置，仅换成做布局规范化的 Ascend worker。
            self.connector_worker = AscendOffloadingConnectorWorker(
                connector_worker.spec,
                vllm_config,
                kv_cache_config,
            )
