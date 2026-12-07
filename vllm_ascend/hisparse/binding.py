# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bind shared-slab views while retaining Core HiSparse allocation."""

# =============================================================================
# 【源码阅读导读】HiSparse KV 视图绑定
#
# 文件职责：
#   把 HiSparse cache 绑定为可传输视图：indexer spec 对齐、C8 打包、
#   Host/Device 组件拆分。
#
# 在整体链路中的位置：
#   HiSparse worker 注册 KV、AscendStore/Offload 传输时使用。
#
# 阅读顺序 / 关键类：
#   1. prepare_hisparse_cache_views；
#   2. align_hisparse_indexer_specs / get_hisparse_indexer_specs；
#   3. hisparse_indexer_transfer_views；
#   4. write_hisparse_indexer_c8。
#
# 关键概念：
#   - indexer：SFA 的稀疏索引 KV；
#   - C8：量化打包布局；
#   - view：不复制数据的张量视图。
#
# 注意：
#   - 视图必须与物理布局一致，否则 H2D/D2H 会写错位置。
# =============================================================================

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec, MLAAttentionSpec, SparseCacheRole

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts, get_group_layout
from vllm_ascend.core.kv_cache_interface import AlignedKVCacheTensor, AscendSFAIndexerCacheSpec
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    # vLLM 0.34 用两个独立 spec 表示 Hot/Resident 合成页；更新版本合并为单一 HiSparsePageSpec。
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec

    _SYNTHETIC_PAGE_SPECS: tuple[type[KVCacheSpec], ...] = (HiSparseHotSpec, HiSparseResidentSpec)
else:
    from vllm.v1.kv_cache_interface import HiSparsePageSpec

    _SYNTHETIC_PAGE_SPECS = (HiSparsePageSpec,)

# Ascend PA_BSND requires block_size >= 16 and divisible by 16.
# Ascend PA_BSND 分页要求 block_size ≥ 16 且为 16 的整数倍。
PA_BLOCK_ALIGNMENT = 16


def _align_hisparse_slab_views(kv_cache_config: KVCacheConfig, kv_caches: dict[str, Any]) -> list[AlignedKVCacheTensor]:
    """Rebase Core's device views onto one aligned slice, without allocating or copying KV."""
    # 把 Core 的设备 KV 视图重定位到同一块对齐切片上；只改视图元数据，不分配也不拷贝 KV。
    device_tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
    reserved = [t for t in device_tensors if isinstance(t, AlignedKVCacheTensor)]
    if not reserved:
        # 没有预留张量时：若布局声明需要对齐，说明配置缺失，直接报错。
        if any(
            getattr(get_group_layout(g), "requires_aligned_device_slab", False) for g in kv_cache_config.kv_cache_groups
        ):
            raise RuntimeError("HiSparse AscendStore device views require a slab alignment reservation.")
        return []
    logical_size_bytes, alignment = reserved[0].logical_size, reserved[0].alignment
    # 所有预留项必须数量一致且逻辑大小/对齐相同，否则无法共用同一 slab。
    if len(reserved) != len(device_tensors) or any(
        (t.logical_size, t.alignment) != (logical_size_bytes, alignment) for t in reserved
    ):
        raise ValueError("HiSparse device views require a consistent slab alignment reservation.")
    first_view = kv_caches[reserved[0].layers[0]]
    backing_storage = first_view.untyped_storage()
    # 预留字节 = 逻辑大小 + 对齐填充；底层分配必须足够大才能向后偏移到对齐地址。
    reserved_bytes = logical_size_bytes + alignment - 1
    if backing_storage.nbytes() < reserved_bytes:
        raise ValueError("HiSparse device slab is missing its reserved alignment padding.")

    # Skip the fewest bytes needed to reach the next aligned address (zero if aligned).
    # 计算跳到下一个对齐地址所需的最小字节数；已对齐时为 0。
    align_offset_bytes = -backing_storage.data_ptr() % alignment
    aligned_storage = backing_storage[align_offset_bytes : align_offset_bytes + logical_size_bytes]
    for tensor in reserved:
        for name in tensor.layers:
            view = kv_caches[name]
            # 同组各层视图必须来自同一块底层分配，否则重定位后地址不一致。
            if view.untyped_storage().data_ptr() != backing_storage.data_ptr():
                raise ValueError("HiSparse device cache views must share one backing allocation.")
            if view.ndim == 1 and view.element_size() == 1:
                # Core gives Resident and Hot the flat byte buffer. Drop all allocator padding.
                # 一维单字节视图即 Resident/Hot 的原始字节缓冲：去掉分配器填充，只保留逻辑字节。
                if view.storage_offset() != 0 or view.stride(0) != 1 or view.numel() < reserved_bytes:
                    raise ValueError("HiSparse raw device view must cover the reserved slab from its base.")
                kv_caches[name] = view.new_empty(0).set_(aligned_storage, 0, (logical_size_bytes,), (1,))
            else:
                # Typed offsets are in elements and remain relative to the shared slab base.
                # 带类型视图的偏移按元素计，仍相对共享 slab 基址，故 offset/size/stride 原样保留。
                kv_caches[name] = view.new_empty(0).set_(
                    aligned_storage, view.storage_offset(), view.size(), view.stride()
                )
    return reserved


def prepare_hisparse_cache_views(
    kv_cache_config: KVCacheConfig, kv_caches: dict[str, Any], forward_context: dict[str, Any]
) -> None:
    """Replace the view objects before Core binds them to layers or registers them with connectors.

    Callers that retain individual tensors before this hook would keep the original views.
    """
    # 中文说明：必须在 Core 绑定层或注册 connector 之前调用；此前已缓存张量引用的调用方
    # 会继续持有替换前的旧视图，导致传输地址与物理布局不一致。
    # 先在副本上操作，全部处理成功后再一次性回写，避免中途失败留下半更新状态。
    prepared_caches = kv_caches.copy()
    reserved = _align_hisparse_slab_views(kv_cache_config, prepared_caches)
    _bind_indexer_views(prepared_caches, get_hisparse_indexer_specs(kv_cache_config), forward_context)
    kv_caches.update(prepared_caches)
    # 对齐完成后把预留张量的 size 恢复为逻辑大小，让规划阶段看到真实可用字节数。
    for tensor in reserved:
        tensor.size = tensor.logical_size


def align_hisparse_indexer_specs(
    specs: dict[str, KVCacheSpec],
    *,
    packed_row_bytes: int | None = None,
) -> dict[str, KVCacheSpec]:
    """Declare dense indexer-page and C8 sub-page alignment to Core's planner.

    Core includes this alignment when sizing each physical device block, before
    choosing the block count. Non-sparse source MLA specs and host layout stay
    intact.
    """
    # 中文说明：在 Core 定出每个物理设备块尺寸（即选择 block 数量之前）时，把这些对齐约束
    # 一并纳入；非稀疏的源 MLA spec 与 Host 布局保持不变。
    if packed_row_bytes is not None and packed_row_bytes <= 0:
        raise ValueError("HiSparse packed row width must be positive")
    aligned = {}
    for name, spec in specs.items():
        current = spec.get_block_stride_alignment()
        alignment = current
        updates: dict[str, Any] = {}
        # 按 spec 类型追加各自的对齐约束，最终取所有约束的最小公倍数。
        if isinstance(spec, AscendSFAIndexerCacheSpec):
            _validate_indexer_spec(spec)
            if spec.cache_sparse_li_c8:
                # K and scale occupy separate contiguous regions within each
                # page. Reserve both before Core computes the layer stride.
                # 每页内 K 与 scale 是两段连续区域，需在 Core 计算层 stride 前同时预留。
                updates["page_size_padded"] = max(spec.page_size_bytes, spec.page_size_padded or 0)
                alignment = math.lcm(alignment, spec.head_size, torch.float32.itemsize)
            else:
                alignment = math.lcm(alignment, spec.page_size_bytes)
        elif packed_row_bytes is not None and isinstance(spec, _SYNTHETIC_PAGE_SPECS):
            # Core derives these synthetic specs without the source row alignment.
            # Declare it before shared-slab sizing, never round runtime addresses.
            # 合成页 spec 由 Core 推导、默认不带源行对齐；须在共享 slab 定尺寸前声明，运行期不做取整。
            alignment = math.lcm(alignment, packed_row_bytes)
        elif (
            packed_row_bytes is not None
            and isinstance(spec, MLAAttentionSpec)
            and spec.cache_role is SparseCacheRole.SPARSE
            and spec.block_size >= PA_BLOCK_ALIGNMENT
            and spec.block_size % PA_BLOCK_ALIGNMENT == 0
        ):
            # Declare 16-row C8 PA_BSND sub-page alignment on sparse MLA specs
            # so Core propagates it when deriving the hot-cache pages.
            # 在稀疏 MLA spec 上声明 16 行 C8 PA_BSND 子页对齐，Core 推导 Hot 页时会继承该约束。
            existing = spec.block_stride_alignment
            if existing is None or isinstance(existing, MultipleOf):
                # 已是 MultipleOf 时只需与 16 再取 lcm；结果未变则不写回。
                target = MultipleOf(math.lcm(existing.base if existing is not None else 1, PA_BLOCK_ALIGNMENT))
                if target != existing:
                    updates["block_stride_alignment"] = target
            else:
                alignment = math.lcm(alignment, PA_BLOCK_ALIGNMENT * packed_row_bytes)
        # 对齐值变化时写回 block_stride_alignment；无任何更新则原样返回同一 spec 对象。
        if alignment != current:
            updates["block_stride_alignment"] = alignment
        aligned[name] = replace(spec, **updates) if updates else spec
    return aligned


def get_hisparse_indexer_specs(
    kv_cache_config: KVCacheConfig,
) -> dict[str, AscendSFAIndexerCacheSpec]:
    """Collect the Ascend indexer specs keyed by layer."""
    # 遍历所有 KV cache group 的层布局，只挑出 Ascend SFA indexer 类型，按层名建索引。
    indexer_specs = {}
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in get_group_layer_layouts(group).items():
            if isinstance(spec, AscendSFAIndexerCacheSpec):
                indexer_specs[name] = spec

    return indexer_specs


def hisparse_indexer_transfer_views(caches: Sequence[torch.Tensor], layer: Any) -> tuple[torch.Tensor, ...]:
    """Recover logical pages from the dense Indexer alias used by attention."""
    # attention 使用扩到整个 slab 的密集别名；这里按该层的 block stride 抽稀出逻辑页。
    stride = getattr(layer, "hisparse_block_stride", 1)
    if stride > 1:
        # 仅稀疏别名（stride>1）需要隔 stride 取样；其它布局原样返回。
        (dense_cache,) = caches
        return (dense_cache[::stride],)
    return tuple(caches)


def _validate_indexer_spec(spec: AscendSFAIndexerCacheSpec) -> None:
    # 校验 indexer 量化格式：C4 不支持；C8 仅接受 K128/block128、单 head 的
    # INT8+FP16 或 E4M3FN+FP32；声明了 scale 却不是 C8 也视为非法。
    if spec.cache_sparse_li_c4:
        raise ValueError("HiSparse indexer C4 is not supported by this adapter.")
    if spec.cache_sparse_li_c8:
        if not (
            (spec.dtype, spec.scale_dtype) in ((torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32))
            and spec.scale_dim == 1
            and spec.num_kv_heads == 1
            and spec.head_size == 128
            and spec.block_size == 128
            and spec.sfa_dcp_replicated_indexer_size == 1
        ):
            raise ValueError("HiSparse indexer C8 requires INT8/FP16 or E4M3FN/FP32 K128, block128.")
    elif spec.scale_dim:
        raise ValueError("HiSparse indexer scales require an explicit supported quantization format.")


def _quantized_indexer_views(cache: torch.Tensor, spec: AscendSFAIndexerCacheSpec):
    """Alias the current Core allocation; retain no additional storage owner."""
    # 从 Core 的分配里切出 K 与 scale 两个视图，不新增存储所有者，避免生命周期分叉。
    pages, heads, block, row_bytes = cache.shape
    stride = cache.stride(0)
    width = spec.head_size
    # 每页内 K 占 block*heads*width 字节，scale 紧随其后，占 block*heads*scale_size 字节。
    key_bytes = block * heads * width
    scale_size = spec.scale_dtype.itemsize
    scale_bytes = block * heads * scale_size
    offset = cache.storage_offset()
    # Core's view covers all bytes reserved for each token. The Indexer
    # kernels use a page with contiguous K followed by contiguous scales.
    # Core 视图覆盖每个 token 预留的全部字节；indexer kernel 期望每页先连续 K、再连续 scale。
    # 因此这里逐项校验 dtype/形状/步长/容量/偏移对齐，任一不满足都会写错相邻页。
    if (
        cache.dtype != spec.dtype
        or (heads, block, row_bytes) != (1, spec.block_size, spec.state_content_size_bytes)
        or cache.stride()[2:] != (row_bytes, 1)
        or pages <= 0
        or stride < key_bytes + scale_bytes
        or stride % width
        or (offset + key_bytes) % scale_size
        or stride % scale_size
        or offset + (pages - 1) * stride + key_bytes + scale_bytes > cache.untyped_storage().nbytes()
    ):
        raise ValueError("Invalid HiSparse C8 indexer K/scale page geometry.")
    # K 视图重排为 (pages, block, heads, width)：行内连续，页间跨 stride。
    key = torch.as_strided(cache, (pages, block, heads, width), (stride, width, width, 1))
    # Reinterpret only a zero-length contiguous alias before constructing the
    # scale view; dtype conversion of a strided tensor would impose unrelated
    # constraints on its last axis. Offsets below are absolute storage offsets.
    # 先用零长度连续别名做 dtype 重解释，避免对带步长张量直接 view 时强加末维约束。
    raw = torch.as_strided(cache, (0,), (1,), storage_offset=0).view(spec.scale_dtype)
    # scale 视图按 scale_size 换算页步长与绝对偏移，每 token 对应一个 scale 元素。
    scale = torch.as_strided(
        raw,
        (pages, block, heads, 1),
        (stride // scale_size, 1, 1, 1),
        storage_offset=(offset + key_bytes) // scale_size,
    )
    return key, scale


def write_hisparse_indexer_c8(key, scale, values, scales, slots) -> None:
    """Write byte-preserving K and scales using this layer's page stride.

    Derive aliases from the current cache tuple, so profiling-cache replacement
    and teardown cannot leave a second set of persistent cache references.
    """
    # 中文说明：K/scale 视图由当前 cache 元组现场推导，故 profiling 缓存替换或销毁时
    # 不会再残留第二份常驻引用。
    from vllm_ascend.ops.triton.sfa_indexer_store import store_indexer_key_scale

    block, width = key.shape[1], key.shape[-1]
    count = slots.numel()
    # 写入前校验 token 数、slot 数与 dtype 组合，避免越界或按错误宽度打包。
    if values.numel() != count * width or scales.numel() != count:
        raise ValueError("HiSparse C8 indexer writes require matching token/slot counts.")
    if (
        values.dtype != key.dtype
        or (key.dtype, scale.dtype) not in ((torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32))
        or scales.dtype not in (scale.dtype, torch.float32)
    ):
        raise ValueError("HiSparse C8 indexer writes require matching K and scale dtypes.")
    # scale 按位宽用 int16/int32 重解释，交给 kernel 按位拷贝而非数值转换。
    scale_bits = torch.int16 if scale.dtype == torch.float16 else torch.int32
    # 把 values/scales 压成按行连续缓冲、slot 展平传入，kernel 依据页 stride 落位。
    store_indexer_key_scale(
        values.contiguous().view(torch.int8).reshape(-1, width),
        scales.to(scale.dtype).contiguous().view(scale_bits).reshape(-1),
        slots.reshape(-1),
        key.view(torch.int8),
        scale.view(scale_bits),
        block_size=block,
        key_block_stride=key.stride(0),
        scale_block_stride=scale.stride(0),
    )


def _bind_indexer_views(
    kv_caches: dict[str, Any], indexer_specs: dict[str, AscendSFAIndexerCacheSpec], forward_context: dict[str, Any]
) -> None:
    # 把每个 indexer 层的 cache 换成供 kernel 直接寻址的视图，并记录 block stride。
    block_strides = []
    for name, spec in indexer_specs.items():
        cache = kv_caches[name]
        # The indexer kernels address dense pages. Expand the view over the
        # shared slab and let the layer scale its block IDs and write slots.
        # indexer kernel 按密集页寻址：视图先扩到整个共享 slab，再由层缩放 block ID 与写入 slot。
        if cache.ndim != 4 or cache.shape[1] != spec.num_kv_heads:
            raise ValueError(f"Unexpected HiSparse indexer cache shape for {name}: {tuple(cache.shape)}")
        if spec.cache_sparse_li_c8:
            # C8 走 K/scale 双子视图，不做块扩增，stride 固定为 1。
            kv_caches[name] = _quantized_indexer_views(cache, spec)
            block_strides.append((forward_context[name], 1))
            continue
        block_size = cache.shape[2]
        page_elements = block_size * spec.num_kv_heads * spec.head_size
        # 共享 slab 的一行必须能整除出整数个 indexer 页，否则无法按页切分。
        if cache.stride(0) % page_elements:
            raise ValueError("HiSparse indexer slab stride must be a whole number of indexer pages.")
        # block_stride 表示一个物理块横跨多少逻辑页；物理块数由容量与 stride 反推。
        block_stride = cache.stride(0) // page_elements
        physical_blocks = (cache.shape[0] - 1) * block_stride + 1
        indexer_cache = torch.as_strided(
            cache,
            size=(physical_blocks, block_size, spec.num_kv_heads, spec.head_size),
            stride=(page_elements, spec.num_kv_heads * spec.head_size, spec.head_size, 1),
        )
        block_strides.append((forward_context[name], block_stride))
        # 非 C8 的 cache 统一存为单元素元组，与 C8 的 (key, scale) 形态区分。
        kv_caches[name] = (indexer_cache,)
    # 最后把 block_stride 写回各层，供后续 transfer view 抽稀逻辑页。
    for layer, block_stride in block_strides:
        layer.hisparse_block_stride = block_stride
