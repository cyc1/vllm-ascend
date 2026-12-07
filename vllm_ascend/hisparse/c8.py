# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""C8 payload packing, shared-slab views and physical index conversion."""

# =============================================================================
# 【源码阅读导读】HiSparse C8 布局工具
#
# 文件职责：
#   处理 C8 打包/解包、物理索引映射与压缩。
#
# 在整体链路中的位置：
#   HiSparse binding/cache_ops 使用。
#
# 阅读顺序 / 关键类：
#   1. pack_c8_components；
#   2. c8_storage_view；
#   3. map_c8_physical_indices；
#   4. compact_c8_indices。
#
# 关键概念：
#   - C8：NoPE/RoPE/scale 的打包布局；
#   - physical index：block/stride 映射。
#
# 注意：
#   - 索引越界会写坏相邻 block，必须做容量校验。
# =============================================================================

import torch

# 单行 C8 各分量字节数：512B NoPE、128B RoPE（64 个 BF16）、16B scale（4 个 FP32）。
_LATENT = 512
_ROPE_BYTES = 128
_SCALE_BYTES = 16
# 每行打包总宽 656B，是 c8_storage_view 等算子判断布局的基准。
C8_ROW_BYTES = _LATENT + _ROPE_BYTES + _SCALE_BYTES
_INT32_MAX = 2**31 - 1


def pack_c8_components(nope: torch.Tensor, rope: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack existing SFA quantizer outputs using byte copies only."""
    # 只做字节级拼接：不量化、不重排，输入须同设备且连续。
    if nope.dtype not in (torch.int8, torch.float8_e4m3fn):
        raise ValueError("HiSparse C8 requires INT8 or FP8 E4M3 NoPE")
    components = (nope, rope, scales)
    if any(t.device != nope.device or not t.is_contiguous() for t in components):
        raise ValueError("HiSparse C8 components must be contiguous on one device")
    # 行数由 NoPE 元素数除以 512 得出，必须整除，否则说明存在不完整的行。
    rows = nope.numel() // _LATENT
    if rows == 0 or nope.numel() != rows * _LATENT:
        raise ValueError("HiSparse C8 requires complete 512-element NoPE rows")
    # 再校验 RoPE（64×2B）与 scale（4×4B）的每行字节数，防止错位数据被拼进同一行。
    if rope.numel() * rope.element_size() != rows * _ROPE_BYTES:
        raise ValueError("HiSparse C8 requires 64 BF16 RoPE elements per row")
    if scales.numel() * scales.element_size() != rows * _SCALE_BYTES:
        raise ValueError("HiSparse C8 requires four FP32 scale values per row")
    # 各分量先按 uint8 视图 reshape 成 (rows, 宽度) 再拼列，全程不触发数值类型转换。
    return torch.cat(
        [
            t.view(torch.uint8).reshape(rows, width)
            for t, width in zip(components, (_LATENT, _ROPE_BYTES, _SCALE_BYTES))
        ],
        dim=-1,
    )


def c8_storage_view(cache: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
    """Alias all addressable pages, retaining HMA gaps and the layer offset.

    The allocator must align the physical block stride to a whole packed row.
    The returned TND view shares storage; no payload is gathered or dequantized.
    """
    # 中文说明：返回的 TND 视图与原 cache 共享存储，保留 HMA 空洞与层偏移，不做 gather
    # 或反量化；分配器必须把物理 block stride 对齐到整行。
    # 只接受 [pages, block_size, 656] 的 int8/FP8 打包缓存。
    if cache.ndim != 3 or cache.dtype not in (torch.int8, torch.float8_e4m3fn) or cache.shape[-1] != C8_ROW_BYTES:
        raise ValueError("HiSparse C8 cache must be INT8 or FP8 [pages, block_size, 656]")
    pages, block, width = cache.shape
    stride = cache.stride(0)
    # 行内必须密集；页 stride 至少要覆盖一整行，且能被行宽整除。
    if min(pages, block) <= 0 or cache.stride(1) != width or cache.stride(2) != 1:
        raise ValueError("HiSparse C8 requires nonempty pages with dense token rows")
    if stride < block * width or stride % width:
        raise ValueError("HiSparse C8 physical block stride must cover whole packed rows")
    # 逻辑容量是全部页内 token 数；地址跨度按最后一个 token 的结束位置计算，
    # 两者之差即页间空洞，可寻址行数由跨度除以行宽得到。
    logical_capacity = pages * block
    span = (pages - 1) * stride + block * width
    addressable_rows = span // width
    # 物理行 ID 以 int32 传递，行数溢出会破坏索引；视图也不得越过底层分配。
    if max(logical_capacity, addressable_rows) > _INT32_MAX:
        raise ValueError("HiSparse C8 physical row IDs must fit int32")
    offset = cache.storage_offset()
    if (offset + span) * cache.element_size() > cache.untyped_storage().nbytes():
        raise ValueError("HiSparse C8 view exceeds its backing allocation")
    # 用 as_strided 摊平成 (addressable_rows, 1, width)：页间空洞仍可寻址，
    # 只是不属于任何逻辑页，由调用方的索引负责跳过。
    view = torch.as_strided(cache, (addressable_rows, 1, width), (width, width, 1), storage_offset=offset)
    return view, block, stride // width, logical_capacity


def map_c8_physical_indices(indices: torch.Tensor, block: int, stride_rows: int, capacity: int) -> torch.Tensor:
    """Map virtual page rows to native contiguous-row addresses on device."""
    # 把 [queries, top_k] 的虚拟页行号映射为物理连续行地址；非法项统一输出 -1。
    if indices.ndim != 2 or indices.dtype != torch.int32 or block <= 0 or stride_rows < block:
        raise ValueError("HiSparse C8 requires int32 [queries, top_k] indices and valid page geometry")
    # capacity 必须是 block 的整数倍，且换算后的最大物理行号仍要能放进 int32。
    if capacity <= 0 or capacity % block or (capacity // block - 1) * stride_rows + block > _INT32_MAX:
        raise ValueError("HiSparse C8 physical row capacity is invalid")
    valid = (indices >= 0) & (indices < capacity)
    # 页内无空洞（stride_rows == block）时无需换算，只做非法项掩码。
    if stride_rows == block:
        return torch.where(valid, indices, -1)
    # 否则按 页号 = idx // block、页内偏移 = idx % block 换算；提升到 int64 防止乘法溢出。
    safe = indices.clamp_min(0).to(torch.int64)
    mapped = safe.div(block, rounding_mode="floor") * stride_rows + safe.remainder(block)
    return torch.where(valid, mapped, -1).to(torch.int32)


def compact_c8_indices(indices: torch.Tensor) -> torch.Tensor:
    """Keep valid IDs in their original order, including every duplicate."""
    # 把非法项（-1）稳定地压到每行末尾，合法项保持原顺序且不去重。
    if indices.ndim != 2 or indices.dtype != torch.int32:
        raise ValueError("C8 compaction requires int32 [queries, top_k] indices")
    width = indices.shape[1]
    # 用 float32 当排序键：列位置加非法标记偏移，键值唯一且能精确表示；
    # 列数超过 2^23 时 float32 无法保证整数精确，直接拒绝。
    if width > 2**23:
        raise ValueError("C8 compaction keys must remain exact FP32 integers")
    positions = torch.arange(width, dtype=torch.float32, device=indices.device)
    keys = positions + (indices < 0).to(torch.float32) * width
    order = torch.argsort(keys, dim=-1)
    # 按排序索引 gather 回原张量，得到“合法项在前、非法项在后”的压缩结果。
    return torch.gather(indices, -1, order)
