# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse NPU cache operations and fixed resolver workspaces.

Decode planning and payload copies stay on the NPU, including during ACL graph
replay. Workspaces are owned by the bound cache operations.
"""

# =============================================================================
# 【源码阅读导读】HiSparse NPU 缓存操作
#
# 文件职责：
#   实现 HiSparse 的 NPU 算子封装：resident gather、attention rows 打包、
#   packed KV scatter、resolver workspace。
#
# 在整体链路中的位置：
#   HiSparse backend/worker 在每层 attention 前后调用。
#
# 阅读顺序 / 关键类：
#   1. HiSparseNPUOps；
#   2. gather_resident_rows；
#   3. pack_attention_rows；
#   4. scatter_packed_kv。
#
# 关键概念：
#   - resident gather：按 top-k 行取常驻 KV；
#   - pack/scatter：把 KV 写入 packed cache。
#
# 注意：
#   - 这些是热路径算子，避免额外同步/临时分配。
# =============================================================================

from __future__ import annotations

import math

import torch
from vllm.triton_utils import triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.host_pool import MappedHostTensor
from vllm_ascend.ops.triton.hisparse import (
    gather_resident_rows_kernel,
    gather_rows_kernel,
    invalidate_kernel,
    invalidate_written_slots_batched,
    invalidate_written_slots_sorted,
    pack_attention_rows_kernel,
    pack_written_slot_keys,
    scatter_packed_kv_kernel,
)

# 失效内核的选择阈值：直接扫描代价超过“2×二分探测 + 该余量”时才改用排序方案。
_SORT_MIN_DIRECT_TILES = 64 * 1024
_SORT_BUFFER_LIMIT_BYTES = 768 * 1024
# Bound sequential writes per tile on the arch22 decode path.
# arch22 decode 路径上每个 tile 允许的连续写次数上限。
_BATCH_INVALIDATE_MAX_WRITES = 64
_BATCH_INVALIDATE_TILE = 2048


def _load_resolver():
    # 确认 AscendC resolver 的两个必需算子都已注册，否则说明扩展未针对当前硬件构建。
    namespace = torch.ops._C_ascend
    if not all(
        hasattr(namespace, name) for name in ("hisparse_resolver_validate_scratch", "hisparse_resolve_residency")
    ):
        raise RuntimeError("HiSparse requires its compiled AscendC resolver. Rebuild vllm-ascend for this target.")
    return namespace


class ResolverWorkspace:
    """Fixed scratch shared by one index group on its ordered copy stream."""

    # 一个 index group 共享的固定 scratch：first_refs 存解析结果，errors 收集错误码。
    # 所有缓冲按 max_rows/max_topk 预分配，forward 期间不再扩容，以满足图捕获的固定地址要求。
    def __init__(
        self, max_rows: int, hot_size: int, max_union_rows: int, device: torch.device, *, max_topk: int | None = None
    ) -> None:
        # 几何约束：请求内 token 并集不超过 Hot 槽数，Hot 槽数上限 32768。
        if not 0 < max_union_rows <= hot_size <= 32768 or max_rows <= 0:
            raise ValueError("HiSparse requires 0 < union <= hot_size <= 32768 and positive max_rows")
        self.max_rows = max_rows
        # hot_size 同时是 region（LRU 槽）宽度；max_topk 缺省时直接取 hot_size。
        self.hot_size = hot_size
        self.max_union_rows = max_union_rows
        self.max_topk = hot_size if max_topk is None else max_topk
        if not 0 < self.max_topk <= hot_size:
            raise ValueError("HiSparse resolver TopK capacity must be positive and fit the Hot cache")
        # 加载原生算子并让其编译期校验 scratch 尺寸，提前暴露不支持的几何组合。
        self.native = _load_resolver()
        self.native.hisparse_resolver_validate_scratch(hot_size, max_union_rows)
        # One resolved Host row per selected token, not per Hot-cache slot.
        # first_refs 按 (max_rows × max_topk) 展开：每个被选中的 token 对应一个 Host 行号。
        self.first_refs = torch.empty(max_rows * self.max_topk, dtype=torch.int32, device=device)
        # errors 固定 8 列，记录每行解析过程中的错误/冲突码，供上层诊断。
        self.errors = torch.zeros((max_rows, 8), dtype=torch.int32, device=device)


def _cache_layout(host_cache: torch.Tensor, hot_cache: torch.Tensor) -> tuple[int, int, int, int]:
    # 校验 Host 池与 Hot 缓存行宽一致，返回 (行字节数, block 大小, Hot 总行数, 页步长字节)。
    if host_cache.ndim != 2 or not host_cache.is_contiguous() or host_cache.device.type != "cpu":
        raise ValueError("HiSparse host cache must be a contiguous CPU [rows, width] view")
    _check_packed_cache(hot_cache)
    row_bytes = hot_cache.size(2) * hot_cache.element_size()
    # Host 行必须是密集 [rows, width] 的 CPU 视图，且字节宽度与 Hot 行完全一致。
    if host_cache.size(1) * host_cache.element_size() != row_bytes:
        raise ValueError("HiSparse cache rows must be dense and have matching byte widths")
    return (
        row_bytes,
        hot_cache.size(1),
        hot_cache.size(0) * hot_cache.size(1),
        hot_cache.stride(0) * hot_cache.element_size(),
    )


def _check_tensor(tensor, name, device, dtypes, *, ndim=None, shape=None, contiguous=True) -> None:
    """Validate metadata without copying values or synchronizing the device."""
    # 只读元数据（device/dtype/ndim/shape/连续性），不取值、不同步设备，热路径可安全调用。
    if tensor.device != device or tensor.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype {dtypes} on {device}")
    if ndim is not None and tensor.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if contiguous and not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _check_packed_cache(cache) -> None:
    # packed cache 必须是 NPU 上三维且非空，行内密集、块间不重叠，行号能放进 int32。
    if cache.device.type != "npu" or cache.ndim != 3 or min(cache.shape) <= 0:
        raise ValueError("HiSparse device cache must be nonempty NPU [blocks, block_size, width]")
    # stride(2)==1 且 stride(1)==行宽，保证 token 行在块内连续。
    if cache.stride(2) != 1 or cache.stride(1) != cache.size(2):
        raise ValueError("HiSparse device cache must have dense token rows")
    # 页步长至少覆盖一个块，避免相邻块相互覆盖。
    if cache.stride(0) < cache.size(1) * cache.size(2):
        raise ValueError("HiSparse cache blocks must not overlap")
    if cache.size(0) * cache.size(1) >= 2**31:
        raise ValueError("HiSparse physical row IDs must fit int32")


def _check_payload_rows(tensor, name, device, dtype, rows) -> None:
    # 校验待写入 payload：dtype 匹配、至少 rows 行，且尾维到首维依次密集、行间不重叠。
    _check_tensor(tensor, name, device, (dtype,), contiguous=False)
    if tensor.ndim < 2 or tensor.size(0) < rows:
        raise ValueError(f"{name} must contain at least {rows} token rows")
    # 从末维向前累乘，除首维外各维都必须密集；stride(0) 不小于尾维元素数即行不重叠。
    stride = 1
    for dim in range(tensor.ndim - 1, 0, -1):
        if tensor.size(dim) > 1 and tensor.stride(dim) != stride:
            raise ValueError(f"{name} must have dense token rows")
        stride *= tensor.size(dim)
    if tensor.stride(0) < stride:
        raise ValueError(f"{name} token rows must not overlap")


class HiSparseNPUOps:
    """Runtime-owned implementations of the upstream HiSparse operator ABI."""

    # 上游 HiSparse 算子 ABI 的 Ascend 实现：resolver 走 AscendC，gather/pack/scatter 走 Triton。
    # 实例由 backend.create_cache_ops 创建并挂到 runtime，生命周期与 binding 绑定。
    def __init__(
        self,
        host_mapping: MappedHostTensor,
        workspace: ResolverWorkspace | None = None,
        *,
        attention_capacity: int = 0,
        attention_block_stride: int | None = None,
        attention_lengths: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        # host_mapping：Host 池的设备地址映射；workspace：resolver 固定 scratch（同 group 共享）。
        self.host_mapping = host_mapping
        self.workspace = workspace
        # C8 路径的 attention 几何：容量、块步长以及可复用的长度表。
        self.attention_capacity = attention_capacity
        self.attention_block_stride = attention_block_stride
        self.attention_lengths = attention_lengths

    def hisparse_resolve_residency(
        self,
        host_cache,
        hot_cache,
        hot_block_table,
        global_indices,
        hot_indices,
        device_global_indices,
        lru_slots,
        request_state_indices,
        region_stride,
        max_union_rows,
        stats,
        attention_indices,
        attention_block_stride,
        request_ids,
        source_block_table,
        source_block_size,
        valid_counts,
        swap_host_physical_rows,
        swap_device_physical_rows,
        swap_counts,
        resident_block_table,
        resident_block_size,
        num_valid_rows=None,
        *,
        miss_mask=None,
        resolved_global_indices=None,
        resident_null_block=0,
    ) -> None:
        """Resolve logical selections and prepare resident/hot-cache refill plans.

        Protect every selected token in a request's query-row union before
        evicting LRU slots. Update residency and output plans in place using the
        persistent workspace; host KV payloads are copied by the gather stage.
        """
        # 中文说明：先保护请求内 query 行并集中的所有已选 token，再驱逐 LRU 槽；
        # 只就地更新常驻状态与输出计划，Host KV 的实际搬运留给 gather 阶段。
        # resolver 必须使用预先分配好的 workspace，才能保证图捕获期地址固定。
        workspace = self.workspace
        if workspace is None:
            raise RuntimeError("HiSparse resolver workspace must be prepared before forward")
        # Host/Hot 布局入口统一校验，后续只按行字节数寻址。
        _cache_layout(host_cache, hot_cache)
        device = hot_cache.device
        # 下列校验覆盖 top-k 索引、LRU 槽、块表、swap 输出等全部输入的 dtype/形状/步长，
        # 任何一项不符都会让原生算子越界，因此在进入 kernel 前全部拦截。
        _check_tensor(global_indices, "global_indices", device, (torch.int32,), ndim=2, contiguous=False)
        if global_indices.stride(1) != 1:
            raise ValueError("HiSparse top-k columns must be contiguous")
        _check_tensor(device_global_indices, "device_global_indices", device, (torch.int32,), ndim=2)
        _check_tensor(lru_slots, "lru_slots", device, (torch.int16,), shape=device_global_indices.shape)
        rows, topk = global_indices.shape
        if num_valid_rows is not None:
            _check_tensor(num_valid_rows, "num_valid_rows", device, (torch.int32,))
            if num_valid_rows.numel() != 1:
                raise ValueError("num_valid_rows must contain one device scalar")
        hot_size = lru_slots.size(1)
        # 没有 query 行时直接返回，避免启动空 kernel。
        if rows == 0:
            return
        # 输入规模不得超过 workspace 预留容量，否则 scratch 会被写穿。
        if (
            rows > workspace.max_rows
            or topk > workspace.max_topk
            or hot_size != workspace.hot_size
            or max_union_rows != workspace.max_union_rows
        ):
            raise ValueError("HiSparse resolver input exceeds its prepared workspace")
        # region（每请求槽区）宽度必须与 LRU 宽度一致，且不小于 top-k。
        if region_stride != device_global_indices.size(1) or region_stride != hot_size or hot_size < topk:
            raise ValueError("HiSparse region and LRU widths must match and cover top-k")
        if topk <= 0:
            raise ValueError("HiSparse top-k must be positive")
        # workspace 必须与缓存同设备；Host 行号需要能放进 int32。
        if workspace.first_refs.device != device:
            raise ValueError("HiSparse resolver workspace must be on the cache device")
        if host_cache.size(0) >= 2**31:
            raise ValueError("HiSparse host row IDs must fit int32")
        for name, tensor in (
            ("hot_indices", hot_indices),
            ("swap_host_physical_rows", swap_host_physical_rows),
            ("swap_device_physical_rows", swap_device_physical_rows),
        ):
            if tensor is not None:
                _check_tensor(tensor, name, device, (torch.int32,), shape=(rows, topk))
        if request_ids is not None:
            _check_tensor(request_ids, "request_ids", device, (torch.int32,), shape=(rows,))
        if request_state_indices is not None:
            _check_tensor(request_state_indices, "request_state_indices", device, (torch.int32,), ndim=1)
        _check_tensor(hot_block_table, "hot_block_table", device, (torch.int32,), ndim=2, contiguous=False)
        # 请求容量：给了 per-request state 表就用它的条目数，否则用区域首维。
        request_capacity = (
            device_global_indices.size(0) if request_state_indices is None else request_state_indices.numel()
        )
        # Hot 块表必须覆盖所有状态槽，且列数足以容纳 hot_size 的槽。
        if (
            hot_block_table.stride(1) != 1
            or hot_block_table.size(0) < request_capacity
            or hot_block_table.size(1) < triton.cdiv(hot_size, hot_cache.size(1))
        ):
            raise ValueError("HiSparse hot block table does not cover all state slots")
        for name, table, block_size in (
            ("source_block_table", source_block_table, source_block_size),
            ("resident_block_table", resident_block_table, resident_block_size),
        ):
            if table is not None:
                _check_tensor(table, name, device, (torch.int32,), ndim=2, contiguous=False)
                if table.stride(1) != 1 or block_size <= 0:
                    raise ValueError(f"{name} requires contiguous columns and a positive block size")
        if attention_indices is not None:
            _check_tensor(
                attention_indices, "attention_indices", device, (torch.int32,), shape=(rows, topk), contiguous=False
            )
            if attention_indices.stride(1) != 1 or attention_block_stride < hot_cache.size(1):
                raise ValueError("HiSparse attention indices require dense columns and a valid block stride")
        if valid_counts is not None:
            _check_tensor(valid_counts, "valid_counts", device, (torch.int32,), contiguous=False)
            if tuple(valid_counts.shape) not in ((rows,), (rows, 1)):
                raise ValueError("valid_counts must have one entry per query row")
        if swap_counts is not None:
            _check_tensor(swap_counts, "swap_counts", device, (torch.int32,), shape=(rows,))
        if stats is not None:
            _check_tensor(stats, "stats", device, (torch.int64,), shape=(2,))
        # 紧凑 swap 的三个输出必须同时提供或同时缺省，避免只写一半计划。
        if (
            len({tensor is not None for tensor in (swap_counts, swap_host_physical_rows, swap_device_physical_rows)})
            != 1
        ):
            raise ValueError("All three compact HiSparse swap outputs are required together")
        self._resolve(workspace, locals())

    def _resolve(self, workspace: ResolverWorkspace, arguments) -> None:
        """Dispatch live tensors to the native request-union resolver.

        During replay, external tensors remain owned by the runtime/workspace.
        Callers must destroy graphs before releasing or rebinding those owners.
        """
        # 中文说明：replay 期间外部张量仍归 runtime/workspace 所有，调用方必须先销毁图，
        # 再释放或重新绑定这些所有者，否则原生算子会持有失效地址。
        # 只截取本次 rows×topk 所需的 first_refs 区域作为解析结果输出缓冲。
        rows, topk = arguments["global_indices"].shape
        resolved = workspace.first_refs[: rows * topk].view(rows, topk)
        # 按原生算子的固定参数顺序传入；attention block stride 优先用实例上已校验过的值。
        workspace.native.hisparse_resolve_residency(
            arguments["global_indices"],
            arguments["hot_block_table"],
            arguments["request_ids"],
            arguments["request_state_indices"],
            arguments["source_block_table"],
            arguments["resident_block_table"],
            arguments["num_valid_rows"],
            arguments["device_global_indices"],
            arguments["lru_slots"],
            arguments["hot_indices"],
            resolved,
            workspace.errors[:rows],
            arguments["attention_indices"],
            arguments["valid_counts"],
            arguments["swap_host_physical_rows"],
            arguments["swap_device_physical_rows"],
            arguments["swap_counts"],
            None,
            arguments["stats"],
            arguments["host_cache"].shape[0],
            arguments["hot_cache"].shape[1],
            arguments["source_block_size"],
            arguments["resident_block_size"],
            0,
            arguments["attention_block_stride"] if self.attention_block_stride is None else self.attention_block_stride,
            arguments["max_union_rows"],
            self.attention_capacity,
        )

    def hisparse_gather_compact(
        self, host_cache, hot_cache, miss_global_indices, miss_hot_indices, miss_counts
    ) -> None:
        # 紧凑模式：按 miss_counts 取每行前 n 个命中项，把 Host 行拷入 Hot 缓存。
        self._gather(host_cache, hot_cache, miss_global_indices, miss_hot_indices, miss_counts, None, None, None, 0)

    def hisparse_gather_plan(
        self,
        host_cache,
        hot_cache,
        global_indices,
        hot_indices,
        miss_mask,
        request_state_indices=None,
        attention_indices=None,
        attention_block_stride=0,
    ) -> None:
        # 掩码模式：用 miss_mask 指定需 gather 的位置，并可按 attention/state 做地址换算。
        self._gather(
            host_cache,
            hot_cache,
            global_indices,
            hot_indices,
            None,
            miss_mask,
            request_state_indices,
            attention_indices,
            attention_block_stride,
        )

    def _gather(
        self, host_cache, hot_cache, source, destination, counts, mask, state, attention, attention_block
    ) -> None:
        # gather 内核的实际调度：统一处理“紧凑计数”与“miss 掩码”两种输入来源。
        row_bytes, block_size, hot_rows, hot_stride = _cache_layout(host_cache, hot_cache)
        device = hot_cache.device
        # Host 注册信息必须属于同一设备，否则映射地址不可用。
        if self.host_mapping.device != device:
            raise ValueError("HiSparse host registration must belong to the cache device")
        _check_tensor(source, "source", device, (torch.int32,), ndim=2)
        _check_tensor(destination, "destination", device, (torch.int32,), shape=source.shape)
        rows, topk = source.shape
        # 紧凑计数与 miss 掩码必须二选一，否则无法确定每行要拷多少项。
        if counts is not None:
            _check_tensor(counts, "counts", device, (torch.int32,), shape=(rows,))
        elif mask is not None:
            _check_tensor(mask, "mask", device, (torch.uint8, torch.bool, torch.int32), shape=source.shape)
        else:
            raise ValueError("HiSparse gather requires compact counts or a miss mask")
        if state is not None:
            _check_tensor(state, "state", device, (torch.int32,), shape=(rows,))
        # attention 索引存在时，块步长必须至少覆盖一个物理块。
        if attention is not None:
            _check_tensor(attention, "attention", device, (torch.int32,), shape=source.shape)
            if attention_block < block_size:
                raise ValueError("HiSparse attention block stride must cover a physical block")
        # 空输入直接返回，避免启动零尺寸 grid。
        if rows == 0 or topk == 0:
            return
        # 紧凑模式按列并行（最多 128 列）；掩码模式按 (行, 列) 二维展开。
        parallel_columns = min(topk, 128) if counts is not None else 0
        gather_rows_kernel[(parallel_columns, rows) if parallel_columns else (rows, topk)](
            self.host_mapping.address_of(host_cache),
            hot_cache.view(torch.uint8),
            source,
            destination,
            counts if counts is not None else source,
            mask if mask is not None else source,
            attention if attention is not None else source,
            state if state is not None else source,
            HOST_ROWS=host_cache.size(0),
            HOT_ROWS=hot_rows,
            ROW_BYTES=row_bytes,
            HOT_BLOCK=block_size,
            HOT_STRIDE_BYTES=hot_stride,
            TOP_K=topk,
            ATTENTION_BLOCK=attention_block,
            HAS_ATTENTION=attention is not None,
            HAS_STATE=state is not None,
            BLOCK=min(1024, triton.next_power_of_2(row_bytes)),
            PARALLEL_COLUMNS=parallel_columns,
            multibuffer=False,
        )

    @staticmethod
    def hisparse_invalidate_written_slots(
        group_table,
        request_state_indices,
        req_id_per_token,
        written_slots,
        num_state_rows,
        region_stride,
    ) -> None:
        # 让刚写入的 slot 在对应 group/state 的 Hot 表中失效，避免后续读到旧 KV。
        device = group_table.device
        if device.type != "npu":
            raise ValueError("HiSparse invalidation requires NPU state")
        if num_state_rows < 0 or region_stride < 0:
            raise ValueError("HiSparse invalidation requires nonnegative state and region sizes")
        _check_tensor(group_table, "group_table", device, (torch.int64,), ndim=1)
        groups = group_table.numel()
        _check_tensor(request_state_indices, "request_state_indices", device, (torch.int32,), ndim=1)
        _check_tensor(written_slots, "written_slots", device, (torch.int32, torch.int64), ndim=1)
        _check_tensor(req_id_per_token, "req_id_per_token", device, (torch.int32,), shape=written_slots.shape)
        num_tokens = written_slots.numel()
        # 没有写入、没有状态行或没有 group 时无事可做。
        if num_tokens == 0:
            return
        if region_stride == 0 or num_state_rows == 0 or groups == 0:
            return
        # 小批量且非 950：用 batched 内核一次处理全部写入，省去排序开销。
        if not is_950() and num_tokens <= _BATCH_INVALIDATE_MAX_WRITES:
            invalidate_written_slots_batched[(triton.cdiv(region_stride, _BATCH_INVALIDATE_TILE), groups)](
                group_table,
                request_state_indices,
                req_id_per_token,
                written_slots,
                num_tokens,
                REQUESTS=request_state_indices.numel(),
                STATE_ROWS=num_state_rows,
                REGION=region_stride,
                BLOCK=_BATCH_INVALIDATE_TILE,
                multibuffer=False,
            )
            return
        tile = 256
        hot_tiles = triton.cdiv(region_stride, tile)
        table_tiles = groups * hot_tiles
        search_steps = num_tokens.bit_length()
        # Direct invalidation scans the Hot tiles for each write. Sorting
        # instead searches once per state and Hot tile. Keep a margin for
        # sorting and cap the three int64 buffers before launching it.
        # 直接扫描代价 ≈ 写入数×tile 数；排序后探测代价 ≈ 状态数×tile 数×log(写入数)。
        direct_tiles = num_tokens * table_tiles
        search_probes = num_state_rows * table_tiles * search_steps
        # 排序方案需三个 int64 临时缓冲（keys/sorted/order），超过上限就不用。
        sort_buffer_bytes = 3 * num_tokens * torch.int64.itemsize
        if direct_tiles >= 2 * search_probes + _SORT_MIN_DIRECT_TILES and sort_buffer_bytes <= _SORT_BUFFER_LIMIT_BYTES:
            # 把 (state, slot) 打包成 int64 键 → 排序 → 在有序结果上二分失效。
            keys = torch.empty((num_tokens,), dtype=torch.int64, device=device)
            sorted_keys = torch.empty_like(keys)
            order = torch.empty_like(keys)
            pack_written_slot_keys[(triton.cdiv(num_tokens, tile),)](
                request_state_indices,
                req_id_per_token,
                written_slots,
                keys,
                ROWS=num_tokens,
                REQUESTS=request_state_indices.numel(),
                STATES=num_state_rows,
                TILE=tile,
                multibuffer=False,
            )
            torch.sort(keys, out=(sorted_keys, order))
            invalidate_written_slots_sorted[(groups, num_state_rows, hot_tiles)](
                group_table,
                sorted_keys,
                ROWS=num_tokens,
                HOT=region_stride,
                TILE=tile,
                STEPS=search_steps,
                UNROLL_SEARCH=is_950(),
                multibuffer=False,
            )
            return
        # 默认路径：逐个写入直接扫描 Hot tile 做失效。
        invalidate_kernel[(num_tokens, hot_tiles, groups)](
            group_table,
            request_state_indices,
            req_id_per_token,
            written_slots,
            REQUESTS=request_state_indices.numel(),
            STATE_ROWS=num_state_rows,
            REGION=region_stride,
            BLOCK=tile,
            multibuffer=False,
        )


def gather_resident_rows(source: torch.Tensor, destination: torch.Tensor, row_ids: torch.Tensor) -> None:
    """Copy packed Resident rows using Core's negative-ID-to-row0 convention.

    Source and destination may use different dtypes with the same byte width.
    """
    # 中文说明：row_ids 为负时按 Core 约定视作第 0 行；源与目的可用不同 dtype，
    # 只要两者行字节宽度一致。
    _check_packed_cache(source)
    # 允许二维扁平 staging：先升成带 block 维的三维，便于统一按块寻址。
    if destination.ndim == 2:
        destination = destination.unsqueeze(1)
    if destination.ndim != 3:
        raise ValueError("HiSparse Resident staging must contain flat or paged token rows")
    rows = destination.size(0) * destination.size(1)
    # 行号数量必须等于 staging 总行数；源与目的不能共用同一存储，否则 gather 会自覆盖。
    _check_tensor(row_ids, "row_ids", source.device, (torch.int32, torch.int64), shape=(rows,))
    row_bytes = source.size(2) * source.element_size()
    if (
        source.device != destination.device
        or row_bytes != destination.size(2) * destination.element_size()
        or source.untyped_storage().data_ptr() == destination.untyped_storage().data_ptr()
    ):
        raise ValueError("HiSparse Resident gather requires matching, separate source and staging rows")
    if rows == 0:
        return
    _check_packed_cache(destination)
    # 8 行一组、字节方向按 2 的幂分块，控制单次内核的访存粒度。
    block_rows = 8
    block_bytes = min(1024, triton.next_power_of_2(row_bytes))
    grid = (triton.cdiv(rows, block_rows), triton.cdiv(row_bytes, block_bytes))
    gather_resident_rows_kernel[grid](
        source.view(torch.uint8),
        destination.view(torch.uint8),
        row_ids,
        ROWS=rows,
        SOURCE_ROWS=source.size(0) * source.size(1),
        SOURCE_BLOCK=source.size(1),
        SOURCE_STRIDE=source.stride(0) * source.element_size(),
        DEST_BLOCK=destination.size(1),
        DEST_STRIDE=destination.stride(0) * destination.element_size(),
        ROW_BYTES=row_bytes,
        BLOCK_ROWS=block_rows,
        BLOCK_BYTES=block_bytes,
        multibuffer=False,
    )


def pack_attention_rows(packed_cache, physical_topk, selected_latent_out, selected_rope_out, latent_dim) -> None:
    """Gather packed physical KV rows into the split, dense SFA input layout."""
    # 把 packed cache 中选中的物理行拆成 latent 与 RoPE 两段密集输出，供 SFA attention 使用。
    _check_packed_cache(packed_cache)
    device = packed_cache.device
    _check_tensor(physical_topk, "physical_topk", device, (torch.int32,), ndim=2, contiguous=False)
    if physical_topk.stride(1) != 1:
        raise ValueError("HiSparse attention top-k columns must be contiguous")
    rows, topk = physical_topk.shape
    width = packed_cache.size(-1)
    # latent 必须非空且小于整行宽度，剩余部分即 RoPE 宽度。
    if not 0 < latent_dim < width:
        raise ValueError("HiSparse attention requires nonempty latent and RoPE rows")
    _check_tensor(selected_latent_out, "selected_latent_out", device, (packed_cache.dtype,))
    _check_tensor(selected_rope_out, "selected_rope_out", device, (packed_cache.dtype,))
    # 两个输出缓冲的元素数必须分别等于 rows*topk*latent 与 rows*topk*(width-latent)。
    if selected_latent_out.numel() != rows * topk * latent_dim or selected_rope_out.numel() != rows * topk * (
        width - latent_dim
    ):
        raise ValueError("HiSparse attention staging shapes do not match the selected rows")
    # rows 为 0 时不启动内核。
    if rows:
        pack_attention_rows_kernel[(rows, topk)](
            packed_cache,
            physical_topk,
            selected_latent_out,
            selected_rope_out,
            K=topk,
            CACHE_ROWS=packed_cache.size(0) * packed_cache.size(1),
            CACHE_BLOCK=packed_cache.size(1),
            CACHE_STRIDE=packed_cache.stride(0),
            WIDTH=width,
            LATENT=latent_dim,
            INDEX_STRIDE=physical_topk.stride(0),
            BLOCK=triton.next_power_of_2(width),
            multibuffer=False,
        )


def scatter_packed_kv(k_nope, k_rope, packed_cache, slot_mapping, num_valid_rows=None) -> None:
    """Write current KV with explicit page strides; ignore padding slots."""
    # 把当前步的 K_nope/K_rope 按 slot_mapping 写入 packed cache；负 slot（padding）由内核跳过。
    _check_packed_cache(packed_cache)
    device = packed_cache.device
    _check_tensor(slot_mapping, "slot_mapping", device, (torch.int32, torch.int64), ndim=1)
    rows = slot_mapping.numel()
    _check_payload_rows(k_nope, "k_nope", device, packed_cache.dtype, rows)
    _check_payload_rows(k_rope, "k_rope", device, packed_cache.dtype, rows)
    if num_valid_rows is not None:
        _check_tensor(num_valid_rows, "num_valid_rows", device, (torch.int32, torch.int64))
        if num_valid_rows.numel() != 1:
            raise ValueError("num_valid_rows must contain one device scalar")
    latent_dim = math.prod(k_nope.shape[1:])
    rope_dim = math.prod(k_rope.shape[1:])
    # 两段宽度之和必须等于 packed 行宽，否则写入会串到相邻行。
    if latent_dim + rope_dim != packed_cache.size(-1):
        raise ValueError("HiSparse packed row width must equal latent + RoPE widths")
    # 有 num_valid_rows 时只处理前 n 行，否则处理全部 slot；空输入不启动内核。
    if rows:
        scatter_packed_kv_kernel[(rows,)](
            k_nope,
            k_rope,
            packed_cache,
            slot_mapping,
            num_valid_rows if num_valid_rows is not None else slot_mapping,
            CACHE_ROWS=packed_cache.size(0) * packed_cache.size(1),
            CACHE_BLOCK=packed_cache.size(1),
            CACHE_STRIDE=packed_cache.stride(0),
            WIDTH=latent_dim + rope_dim,
            LATENT=latent_dim,
            LATENT_STRIDE=k_nope.stride(0),
            ROPE_STRIDE=k_rope.stride(0),
            HAS_VALID=num_valid_rows is not None,
            BLOCK=triton.next_power_of_2(latent_dim + rope_dim),
            multibuffer=False,
        )
