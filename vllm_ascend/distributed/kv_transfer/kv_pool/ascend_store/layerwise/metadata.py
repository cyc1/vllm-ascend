# =============================================================================
# 【源码阅读导读】Layerwise 元数据
#
# 文件职责：
#   定义 LayerTransferTask / LayerRangeReqMeta / LayerPoolKey 等结构。
#
# 在整体链路中的位置：
#   Scheduler 生成请求级 layer 任务，Worker 按任务执行 put/get。
#
# 阅读顺序 / 关键类：
#   1. LayerPoolKey：带 layer_id 的 PoolKey；
#   2. LayerTransferTask：层/组/请求的传输单元；
#   3. LayerRangeReqMeta：range 级请求。
#
# 关键概念：
#   - layer_id：物理层号；
#   - group/layer_idx_in_group：混合注意力下的定位；
#   - range：同一层的连续 token 区间。
#
# 注意：
#   - 结构字段是 scheduler/worker 的契约，改动需同步两端。
# =============================================================================

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import AttentionLoadGate
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    PoolKey,
    ReqMeta,
)


# 以 endpoint（末尾 token）为锚点，算出滑动窗口需要保留的逻辑页区间。
def sliding_window_pages(endpoint: int, retained_tokens: int, page_tokens: int) -> slice:
    """Return the logical page range needed at a sliding-window endpoint."""
    # 向下取整到覆盖窗口起点的页；窗口之前的页不会再被读。
    first = max(0, endpoint - retained_tokens) // page_tokens
    # 向上取整到包含 endpoint 的页，作为半开区间终点。
    stop = (endpoint + page_tokens - 1) // page_tokens
    # 区间方向从旧到新，单位是页，而不是 token。
    return slice(first, stop)


# 在整块 PoolKey 上追加物理层号：同一 hash 的不同层必须是不同对象。
@dataclass(order=True)
class LayerPoolKey(PoolKey):
    """A key for the layer cache engine"""

    # 模型全局物理层号；逐层 put/get 用它区分层内对象。
    layer_id: int

    def __hash__(self):
        # 哈希字段必须与相等语义一致，否则 dict/set 会查不到已写入的 key。
        return hash(
            (
                self.key_metadata.model_name,
                self.key_metadata.head_or_tp_rank,
                self.key_metadata.dcp_rank,
                self.key_metadata.kv_cache_group_id,
                self.key_metadata.cache_role,
                self.key_metadata.cache_family,
                self.chunk_hash,
                self.layer_id,
            )
        )

    def to_string(self):
        # 字符串形式用于后端 key 与日志，字段顺序刻意与 __hash__ 保持一致。
        return (
            f"{self.key_metadata.model_name}"
            f"@dcp:{self.key_metadata.dcp_rank}"
            f"@head_or_tp_rank:{self.key_metadata.head_or_tp_rank}"
            f"@group:{self.key_metadata.kv_cache_group_id}"
            f"@cache_role:{self.key_metadata.cache_role}"
            f"@cache_family:{self.key_metadata.cache_family}"
            f"@layer_id:{self.layer_id}"
            f"@{self.chunk_hash}"
        )


def get_partial_block_index(
    token_count: int,
    block_size: int,
    hash_count: int,
    enabled: bool,
) -> int | None:
    """Index of the trailing partial block to transfer, if any.

    Returns None when disabled, when the request carries no tokens, or when
    the token count aligns exactly with completed hash blocks.
    """
    # 未启用逐层保存或没有 token 时，不存在可传的尾块。
    if not enabled or token_count <= 0:
        return None
    # 拆成完整块数和块内余数，尾块下标按“块”计。
    full_blocks, remainder = divmod(token_count, block_size)
    # 有余数说明最后一块没写满，下标就是它前面的完整块数。
    if remainder:
        return full_blocks
    # 恰好对齐但已超出已提交 hash：最后一个完整块仍需单独补传。
    if full_blocks > hash_count:
        return full_blocks - 1
    # 完全对齐且都在 hash 覆盖内，无需尾块。
    return None


def masked_block_runs(
    mask: Sequence[bool] | None,
    start_block: int,
    end_block: int,
) -> list[tuple[int, int]]:
    """Split [start_block, end_block) into maximal runs of mask-allowed blocks.

    A None mask (or blocks at or beyond the mask length) disables filtering,
    so callers never transfer fewer blocks than the mask actually covers.
    """
    # 空区间直接返回，避免产生无意义的 run。
    if end_block <= start_block:
        return []
    # 没有掩码时整段一次传输。
    if mask is None:
        return [(start_block, end_block)]
    # 掩码长度决定哪些块需要逐个过滤。
    mask_len = len(mask)
    # 起点已在掩码之外：按短掩码语义视为全部允许。
    if start_block >= mask_len:
        return [(start_block, end_block)]
    # 只扫描掩码覆盖的部分，掩码外的块保持放行。
    scan_end = min(end_block, mask_len)
    # True/False map to b"\x01"/b"\x00"; bytes.find scans at C speed and
    # never raises (unlike list.index), so both dense and holey masks skip
    # the per-block Python loop.
    bits = bytes(mask[start_block:scan_end])
    runs: list[tuple[int, int]] = []
    pos = 0
    # 交替寻找“洞”和下一个允许位，把允许块切成最大连续区间。
    while True:
        hole = bits.find(b"\x00", pos)
        # 后面没有洞：剩余区间（含掩码外）整体作为一段。
        if hole == -1:
            runs.append((start_block + pos, end_block))
            return runs
        # 洞之前若还有允许块，先单独成段。
        if hole > pos:
            runs.append((start_block + pos, start_block + hole))
        # 跳到洞之后的第一个允许位，继续下一段。
        pos = bits.find(b"\x01", hole + 1)
        # 掩码内已无允许位：掩码外的块仍然放行。
        if pos == -1:
            # Remaining mask blocks are all disallowed, but blocks at or
            # beyond mask_len stay allowed.
            if end_block > mask_len:
                runs.append((mask_len, end_block))
            return runs


# GVA 数据面的逐层批量元数据：地址/长度/GVA 三个并行数组，供一次 batch_copy。
@dataclass
class LayerBatchReqMeta:
    # 这些数组按请求拼接，顺序与 req_ids 的展开顺序一致。
    req_ids: list[str]
    # 本元数据对应的物理层号。
    layer_id: int
    # 每个请求是否最后一个 chunk，决定会话何时终结。
    is_last_chunks: list[bool | None] = field(default_factory=list)
    # 本地 cache 的字节地址，与 size_array 逐项对应。
    addr_array: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    # 每段要拷贝的字节数。
    size_array: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    # 池对象的全局虚拟地址；0 表示本步该段不传。
    gvas_array: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    # 本步真正要读的池 key，供 worker 记账与失败清理。
    load_keys: list[str] = field(default_factory=list)


# block-key 数据面的逐层元数据：每层一组 key，每个 key 再带多段地址。
@dataclass
class LayerRangeReqMeta:
    # 这些数组按请求拼接，行序固定为 block 下标升序，range 方向不会反向。
    req_ids: list[str]
    # 本元数据对应的物理层号。
    layer_id: int
    # 每个 key 对应的物理 block id，失败时按它失效整块。
    block_ids: list[int]
    # 本层按 block 升序排列的池 key。
    keys: list[str]
    # 每 key 的多段本地地址（该层各 cache 条目）。
    all_buffers: list[list[int]]
    # 与 all_buffers 同形的每段字节数。
    all_sizes: list[list[int]]
    # 每段在池对象内的字节偏移，单位是字节。
    all_offsets: list[list[int]]
    # 读路径下本步仍存活、需要继续读的 key。
    load_keys: list[str] = field(default_factory=list)


# 一个请求在一个层/组内的连续 block 区间，[start_block, end_block) 为半开。
@dataclass
class LayerBlockRange:
    # 区间所属请求；block 表与 key 表都从这里取。
    request: ReqMeta
    # 起始 block 下标（含）。
    start_block: int
    # 结束 block 下标（不含）。
    end_block: int
    # 未写满的尾块下标；只随最后一个区间传输，避免重复。
    partial_block_index: int | None = None


# 同一请求的 block id/gva/key 在层间不变，先算一次再给所有层复用。
@dataclass
class SharedBlockData:
    """Pre-computed block data shared across all layers for the same request."""

    # 本 step 要传的 block id，按 block 下标升序。
    block_ids_arr: np.ndarray
    # 为 None 表示走 block-key（按 key）路径，否则走 GVA 路径。
    block_gvas_arr: np.ndarray | None
    # 每个 block 行所属的请求 id。
    req_ids: list[str]
    # 与 req_ids 同序：该请求是否最后一个 chunk。
    is_last_chunks: list[bool | None]
    # 按 block 升序的池 key；GVA 路径为 None。
    block_keys: list[str] | None = None
    # 保存路径实际使用的 key（可能去重后追加尾块）。
    save_keys: list[str] = field(default_factory=list)
    # 读路径实际使用的 key。
    load_keys: list[str] = field(default_factory=list)


# 一个物理层在本 step 的传输任务；同一物理层可能对应多个 group。
@dataclass
class LayerTransferTask:
    # 物理层号（模型全局）；事件与最终 commit 都按它对齐。
    layer_id: int
    # 本层要传的请求 block 区间，区间按 block 下标升序。
    block_ranges: list[LayerBlockRange]
    # 跨层共享的 block 数据，避免每层重复计算 hash/地址。
    shared_block_data: SharedBlockData | None = None
    # 该层所属的 KV cache group，用于在混合注意力下定位 cache 条目。
    group_id: int = 0
    # 该物理层在本 group 内的序号；取地址用它而不是物理层号。
    layer_idx_in_group: int = 0
    # Publish newly allocated GVA keys after this task completes the final
    # actual layer copy for the batch.
    # 批内最后一个实际拷贝完成后才 publish 的写完成 key。
    write_finish_keys: list[str] = field(default_factory=list)
    # Block-key backends use one remote object per block/rank with per-layer ranges.
    use_key_major_ranges: bool = False
    # Group-local completion differs from the physical model layer boundary.
    # 该组最后一层：commit 在组末层触发，而不是模型末层。
    final_group_layer: bool = False


# 一个物理层在本 step 的读任务；预取窗口内的层会提前提交。
@dataclass
class LayerLoadTask:
    # Non-consuming waits; the step fence clears save completion after all readers.
    # 共享 buffer 复用时，必须等这些源层写完才能安全覆盖读取。
    wait_for_save_layers: tuple[int, ...]
    # 本层（可能跨 group）要执行的传输任务。
    transfer_tasks: list[LayerTransferTask]
    # 本任务对应的物理层号。
    layer_id: int
    # 注意力读栅栏：保证该层从池读回后才进入 attention。
    load_gate: AttentionLoadGate | None = None
    # 计算侧事件，用于让异步加载与 forward 的层边界对齐。
    compute_boundary: torch.npu.Event | None = None
