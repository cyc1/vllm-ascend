# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared cache types, configuration values, byte views and allocation."""

# =============================================================================
# 【源码阅读导读】Layerwise 复用布局发现
#
# 文件职责：
#   从 kv_cache_config 中识别 LayerwiseReuseLayout，提供
#   get_layerwise_reuse_layout / apply_layerwise_kv_cache_plan。
#
# 在整体链路中的位置：
#   Connector/Worker 用它判断是否启用共享 buffer 复用。
#
# 阅读顺序 / 关键类：
#   1. get_layerwise_reuse_layout；
#   2. apply_layerwise_kv_cache_plan；
#   3. has_shared_kv_sources。
#
# 关键概念：
#   - 复用布局来自 cache_planner；
#   - shared source：同一物理 KV 被多个逻辑层引用。
#
# 注意：
#   - 没有复用布局时，layerwise 仍可工作，只是不做跨层复用。
# =============================================================================

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from copy import copy
from dataclasses import dataclass, replace
from math import lcm
from typing import Any

import regex as re
import torch
from vllm.config import KVTransferConfig
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    KVCacheTensor,
)

from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec

# 按具体 spec 类型给出“该 cache 能否跨层复用”的规则；未列出的类型默认拒绝。
SpecReuseRules = Mapping[type[KVCacheSpec], bool | Callable[[KVCacheSpec], bool]]


# 每个模型家族的复用策略：哪些 spec 可复用、允许哪些后端。
@dataclass(frozen=True)
class CacheReusePolicy:
    # spec 类型 -> 是否可复用（或由实例决定的判定函数）。
    spec_reuse_rules: SpecReuseRules
    # 空元组表示该模型不允许任何后端使用共享 buffer。
    supported_backends: tuple[str, ...] = ()


# 规划结果：描述“哪些层共享哪块物理 buffer”，worker/connector 据此调度。
@dataclass(frozen=True)
class LayerwiseReuseLayout:
    # 本 stage 参与复用的物理层号（模型全局）。
    layers: tuple[int, ...]
    # cache 条目名 -> 物理层号；PP 映射到 stage 局部层号时使用。
    cache_layer_indices: dict[str, int]
    # 共享 backing 的 slot 描述；空表示没有可用复用，保留原生 tensor。
    kv_cache_tensors: tuple[KVCacheTensor, ...]
    # Preserve each native physical window, including padding and components.
    # 每个 cache 条目原生字节窗口大小，用于在共享 backing 上切出等价视图。
    cache_view_sizes: dict[str, int]
    # Target layer -> source layers whose saves must finish before buffer reuse.
    # A target may reuse several buffers, e.g. {4: (0, 2)} waits for both saves.
    # Empty saves signal completion independently, so waiting only for the
    # largest source index does not guarantee that earlier saves have finished.
    # 目标层 -> 必须先完成保存的源层集合；空保存独立完成，所以必须逐个等待。
    prefetch_layer_map: dict[int, tuple[int, ...]]
    # 不参与轮转、独占固定 slot 的层；通常包含第 0 层。
    independent_layers: list[int]
    # 预取窗口深度，控制有多少后续层可以提前提交加载。
    num_prefetch_layers: int
    # 真正发生过 buffer 轮转复用的 cache 条目名。
    reused_cache_names: frozenset[str]
    # draft/speculative 层名，不参与共享 buffer 轮转。
    draft_entry_names: frozenset[str]

    @property
    def has_layer_reuse(self) -> bool:
        # 只有存在“等源层写完再覆盖”的依赖，才算真正启用了跨层复用。
        return bool(self.prefetch_layer_map)


# 规划结果回写到 extra_config：worker/connector 只读这里，不重复规划。
LAYERWISE_REUSE_BACKING_BYTES = "_layerwise_reuse_backing_bytes"
_LAYERWISE_REUSE_LAYOUT = "_layerwise_reuse_layout"


# 读取共享 backing 总字节数；None 表示本 rank 未启用共享 buffer。
def get_layerwise_reuse_backing_bytes(config: KVCacheConfig | None) -> int | None:
    # 没有配置对象时无法判断，按未启用处理。
    transfer_config = getattr(config, "kv_transfer_config", None)
    if transfer_config is None:
        return None
    # extra_config 由 planner 写入；缺失即没有共享 backing。
    return transfer_config.kv_connector_extra_config.get(LAYERWISE_REUSE_BACKING_BYTES)


# 取 planner 产出的完整布局；None 表示沿用原生逐层 tensor。
def get_layerwise_reuse_layout(config: KVCacheConfig | None) -> LayerwiseReuseLayout | None:
    # 没有配置对象时无法识别布局。
    transfer_config = getattr(config, "kv_transfer_config", None)
    if transfer_config is None:
        return None
    # 布局与 config 一起下发，保证 worker/connector 看到同一份计划。
    return transfer_config.kv_connector_extra_config.get(_LAYERWISE_REUSE_LAYOUT)


# 把规划结果应用到本 rank 的 KVCacheConfig：替换 tensor 并注入布局。
def apply_layerwise_kv_cache_plan(
    config: KVCacheConfig, transfer_config: KVTransferConfig, reuse_layout: LayerwiseReuseLayout
) -> KVCacheConfig:
    # 浅拷贝配置：只改本 rank 视图，不影响调度侧共享对象。
    worker_config = copy(config)
    # 用共享 backing 的 slot 描述替换原生逐层 tensor。
    worker_config.kv_cache_tensors = list(reuse_layout.kv_cache_tensors)
    # replace 生成新 transfer config，避免原地修改 extra_config。
    worker_config.kv_transfer_config = replace(
        transfer_config,
        kv_connector_extra_config={**transfer_config.kv_connector_extra_config, _LAYERWISE_REUSE_LAYOUT: reuse_layout},
    )
    # 返回带布局的副本，worker 后续初始化都基于它。
    return worker_config


_NUM_SHARED_BUFFERS = "layerwise_num_shared_buffers"
_PREFETCH_LAYERS = "layerwise_prefetch_layers"
_INDEPENDENT_LAYERS = "layerwise_independent_layers"
_DEFAULT_MAX_PREFETCH_LAYERS = 8


def allocate_shared_indexer_cache(
    specs: dict[str, AscendSFAIndexerCacheSpec],
    num_blocks: int,
    allocate: Callable[[int], torch.Tensor],
) -> dict[str, tuple[torch.Tensor, ...]]:
    """Share raw bytes while retaining each layer's data and scale layout.

    The caller must fence reuse between layers. Returned byte views contain
    exactly the layer's logical capacity, so reshape and transfer code never
    mistake spare backing capacity for extra blocks.
    """
    # 先逐层算 data/scale 的字节区间，再按最大需求申请一块 backing。
    regions: dict[str, tuple[int, int, int]] = {}
    capacity = 0
    for name, spec in specs.items():
        # 行数 = 块数 × DCP 复制系数 × 页大小 × KV 头数。
        rows = num_blocks * spec.sfa_dcp_replicated_indexer_size * spec.block_size * spec.num_kv_heads
        # data 与 scale 分开计算，scale 需按自身 dtype 对齐。
        data_bytes = rows * spec.head_size * get_dtype_size(spec.dtype)
        scale_bytes = rows * spec.scale_dim * get_dtype_size(spec.scale_dtype)
        scale_alignment = get_dtype_size(spec.scale_dtype)
        # scale 起点向上对齐，避免未对齐访问。
        scale_offset = ((data_bytes + scale_alignment - 1) // scale_alignment) * scale_alignment
        regions[name] = (data_bytes, scale_offset, scale_bytes)
        # 共享 backing 取所有层中最大的 (scale 末尾或 data 末尾)。
        capacity = max(capacity, scale_offset + scale_bytes if scale_bytes else data_bytes)
    # 一次性申请最大容量；所有层随后都在这块内存上切视图。
    backing = allocate(capacity)
    views: dict[str, tuple[torch.Tensor, ...]] = {}
    # 相同 (data, scale_offset, scale_bytes) 的层复用同一个视图，避免重复切片。
    region_views: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}
    for name, region in regions.items():
        if region not in region_views:
            data_bytes, scale_offset, scale_bytes = region
            # data 视图只暴露本层逻辑容量，不能把备用容量当成额外 block。
            data = backing[:data_bytes]
            region_views[region] = (
                (data, backing[scale_offset : scale_offset + scale_bytes]) if scale_bytes else (data,)
            )
        views[name] = region_views[region]
    return views


# 视图起点/跨度必须同时满足所有分量 dtype 的对齐，取它们的最小公倍数。
def cache_view_alignment(spec: KVCacheSpec) -> int:
    # 多分量 spec 用 dtypes，单分量回退 dtype；默认按 uint8 处理。
    dtypes = getattr(spec, "dtypes", (getattr(spec, "dtype", torch.uint8),))
    # 各分量元素大小的 lcm 即整体对齐要求。
    alignment = lcm(*(get_dtype_size(dtype) for dtype in dtypes))
    # 带量化 scale 时还要满足 scale dtype 的对齐。
    if getattr(spec, "scale_dim", 0):
        alignment = lcm(alignment, get_dtype_size(spec.scale_dtype))
    return alignment


def get_cache_views(
    config: KVCacheConfig, specs: dict[str, KVCacheSpec], view_sizes: dict[str, int] | None = None
) -> dict[str, tuple[int, int, int]]:
    """Validate physical byte windows without collecting packs or planning reuse."""
    # 没有 block 就没有可验证的窗口。
    if config.num_blocks <= 0:
        raise ValueError("Cache views require at least one block")
    # Cache name -> (descriptor index, byte start, byte end).
    views = {}
    # 逐个原生 descriptor 还原每个 cache 条目的字节窗口。
    for index, tensor in enumerate(config.kv_cache_tensors):
        # host 常驻 tensor 不参与 device 侧复用。
        if tensor.host_resident:
            continue
        # descriptor 必须声明层且容量为正，否则无法切视图。
        if not tensor.layers or tensor.size <= 0:
            raise ValueError("Cache descriptors require layers and positive backing capacity")
        # 偏移/跨度必须非负且 stride 为正。
        if tensor.layer_stride < 0 or tensor.block_stride <= 0 or tensor.offset < 0:
            raise ValueError("Cache descriptors require nonnegative offsets and positive block strides")
        # 同一 descriptor 内的层按 ordinal 连续排布。
        for ordinal, name in enumerate(tensor.layers):
            start = tensor.offset + ordinal * tensor.layer_stride
            spec = specs[name]
            alignment = cache_view_alignment(spec)
            # 起点与 block 跨度都需满足元素对齐。
            if start % alignment or tensor.block_stride % alignment:
                raise ValueError(f"Cache view for {name} is not aligned to its element sizes")
            # 已知视图大小时直接截取；否则取到 descriptor 末尾。
            end = (
                start + view_sizes[name]
                if view_sizes is not None
                else min(start + config.num_blocks * tensor.block_stride, tensor.size)
            )
            # 至少要容纳 num_blocks 个 block（末块只取 page 大小）。
            required = (
                start + (config.num_blocks - 1) * tensor.block_stride + min(spec.page_size_bytes, tensor.block_stride)
            )
            # 空窗口、越界或容量不足都视为布局错误。
            if end <= start or end > tensor.size or required > end:
                raise ValueError(f"Cache view for {name} exceeds its backing")
            # 同名 cache 只能出现一次，否则视图来源不唯一。
            if name in views:
                raise ValueError("Each cache view must occur in exactly one descriptor")
            views[name] = (index, start, end)
    return views


def allocate_cache_backing(
    config: KVCacheConfig,
    specs: dict[str, KVCacheSpec],
    allocate: Callable[[int], torch.Tensor],
    view_sizes: dict[str, int],
) -> dict[str, torch.Tensor]:
    """Allocate one backing and preserve identical byte views for aliased layers."""
    # 共享 backing 只适用于 device 常驻 tensor。
    if any(tensor.host_resident for tensor in config.kv_cache_tensors):
        raise NotImplementedError("Explicit cache backing allocation requires device-resident tensors")
    # 先校验并还原每个 cache 条目的字节窗口。
    views = get_cache_views(config, specs, view_sizes)
    sizes = {tensor.size for tensor in config.kv_cache_tensors}
    # 所有 descriptor 必须指向同一容量，才能共用一块 allocation。
    if len(sizes) != 1:
        raise ValueError("Layerwise cache descriptors must share one backing capacity")
    # 只申请一次，得到唯一 backing。
    backing = allocate(sizes.pop())
    regions = {}
    result = {}
    # 字节窗口相同的层复用同一个视图，保持别名语义。
    for name, (_, start, end) in views.items():
        region = (start, end)
        if region not in regions:
            regions[region] = backing[start:end]
        result[name] = regions[region]
    return result


# 从 cache 条目名解析物理层号；MTP/draft 层排在 target 层之后。
def get_physical_layer_index(layer_name: str, base_layers: int) -> int:
    # mtp.layers.N 属于 draft 层，映射到 base_layers 之后，避免与 target 撞号。
    match = re.search(
        r"(?:^|\.)mtp(?:\.layers)?\.(\d+)(?:\.|$)",
        layer_name,
    )
    if match:
        return base_layers + int(match.group(1))
    # 普通 transformer 层名直接取 layers.N。
    match = re.search(r"layers\.(\d+)", layer_name)
    if match:
        return int(match.group(1))
    # 兜底取第一个数字；完全没有数字时按第 0 层处理。
    match = re.search(r"(\d+)", layer_name)
    return int(match.group(1)) if match else 0


@dataclass(frozen=True)
class LayerwiseCacheConfig:
    num_shared_buffers: int | None
    num_prefetch_layers: int
    independent_layers: list[int]

    @classmethod
    def parse(
        cls,
        num_layers: int,
        extra_config: dict[str, Any] | None = None,
        *,
        stage_layers: Collection[int] | None = None,
    ) -> LayerwiseCacheConfig:
        """Parse model-global layer indices and project them onto the stage, if supplied."""
        # 配置中的层号是模型全局的；PP 下要投影到本 stage 的层集合。
        stage_num_layers = num_layers if stage_layers is None else len(stage_layers)
        shared_buffers_value = extra_config.get(_NUM_SHARED_BUFFERS) if extra_config else None
        num_shared_buffers = None
        if shared_buffers_value is None:
            # 未配置共享 buffer 时只校验层数合法。
            if num_layers < 1:
                raise ValueError("num_layers must be at least 1")
        else:
            # 显式配置时必须为正整数。
            num_shared_buffers = _parse_int_config(shared_buffers_value, _NUM_SHARED_BUFFERS)
            if num_shared_buffers < 1:
                raise ValueError(f"{_NUM_SHARED_BUFFERS} must be at least 1")

        prefetch_value = extra_config.get(_PREFETCH_LAYERS) if extra_config else None
        if prefetch_value is None:
            # 默认预取深度不超过共享槽位数或本 stage 层数，并封顶 8。
            num_prefetch_layers = min(num_shared_buffers or max(1, stage_num_layers), _DEFAULT_MAX_PREFETCH_LAYERS)
        else:
            # 显式配置必须为正整数。
            num_prefetch_layers = _parse_int_config(prefetch_value, _PREFETCH_LAYERS)
            if num_prefetch_layers < 1:
                raise ValueError(f"{_PREFETCH_LAYERS} must be at least 1")

        independent_value = extra_config.get(_INDEPENDENT_LAYERS) if extra_config else None
        if independent_value is None:
            # 默认仅第 0 层独占，作为其他层轮转的锚点。
            layer_indices = [0]
        elif isinstance(independent_value, str) and independent_value.strip().lower() == "all":
            # "all" 表示所有层独占，即关闭跨层复用。
            layer_indices = list(range(num_layers))
        elif isinstance(independent_value, list):
            # 列表形式逐项转 int，保留用户给出的顺序无关语义。
            layer_indices = [_parse_int_config(index, _INDEPENDENT_LAYERS) for index in independent_value]
        else:
            raise TypeError(f"{_INDEPENDENT_LAYERS} must be a list of integers or 'all'")

        normalized_indices = set()
        for layer_index in layer_indices:
            # 负数按 Python 下标语义从末尾换算。
            if layer_index < 0:
                layer_index += num_layers
            # 换算后仍越界则拒绝启动。
            if layer_index < 0 or layer_index >= num_layers:
                raise ValueError(
                    f"{_INDEPENDENT_LAYERS} contains out-of-range layer index "
                    f"{layer_index}; valid range is [0, {num_layers - 1}]"
                )
            normalized_indices.add(layer_index)
        if stage_layers is not None:
            # 只保留本 stage 实际持有的层。
            normalized_indices.intersection_update(stage_layers)
        independent_layers = sorted(normalized_indices)

        return cls(
            num_shared_buffers=num_shared_buffers,
            num_prefetch_layers=num_prefetch_layers,
            independent_layers=independent_layers,
        )


def has_shared_kv_sources(vllm_config: Any) -> bool:
    """Identify source sharing from the text-model structure, not its name."""
    # 以文本模型结构判断，而不是猜模型名，避免新模型漏判。
    model = vllm_config.model_config
    config = getattr(model, "hf_text_config", None) or model.hf_config
    sources = getattr(config, "kv_source_layer_ids", None)
    # 没声明源层列表就视为不存在共享。
    if not isinstance(sources, (list, tuple)) or not sources:
        return False
    # 源层数少于隐藏层数，说明多个查询层复用同一组 KV 源。
    return len(sources) < config.num_hidden_layers


# 配置解析辅助：拒绝 bool，其它可 int() 的值才接受。
def _parse_int_config(value: Any, name: str) -> int:
    # bool 是 int 子类，必须显式拒绝，避免 True 被当成 1。
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    try:
        return int(value)
    except (TypeError, ValueError) as err:
        raise TypeError(f"{name} must be an integer, got {value!r}") from err


# 把 group 级 spec 展开到每个逻辑层：同名层的布局可能不同。
def get_layerwise_kv_cache_specs(
    kv_cache_config: KVCacheConfig,
) -> dict[str, KVCacheSpec]:
    """Expand group specs into a cache spec for every logical layer."""
    layer_specs: dict[str, KVCacheSpec] = {}
    for group in kv_cache_config.kv_cache_groups:
        # group 可能是统一类型，也可能逐层不同。
        group_spec = get_group_layout(group)
        for layer_name in group.layer_names:
            # 统一类型：从映射里取本层对应的 spec。
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                layer_specs[layer_name] = group_spec.kv_cache_specs[layer_name]
            # 非统一类型：整组共用同一个 spec。
            else:
                layer_specs[layer_name] = group_spec
    return layer_specs
