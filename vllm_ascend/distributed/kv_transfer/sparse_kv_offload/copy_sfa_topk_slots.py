# SPDX-License-Identifier: Apache-2.0
"""Request-owned fused_copy_sfa top-k row slots shared by the PD connector and runner."""

# =============================================================================
# 【源码阅读导读】Copy-SFA 槽位分配
#
# 文件职责：
#   为每个请求分配/绑定/释放固定 top-k 行槽位，并计算尾块几何。
#
# 在整体链路中的位置：
#   SFA scheduler/worker 在准入、decode 准备和完成回收时使用。
#
# 阅读顺序 / 关键类：
#   1. CopySfaTopkSlotAllocator.can_bind/bind/release；
#   2. CopySfaRequestStates；
#   3. copy_sfa_tail_geometry / prefill_dest_geometry。
#
# 关键概念：
#   - 槽位池容量独立于 max_num_seqs；
#   - 异步等待的 receiver 也占用槽位；
#   - 尾块需要特殊几何计算。
#
# 注意：
#   - 槽位不足时返回 None 让请求等待，不要覆盖已有绑定。
# =============================================================================

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

# 池容量比 max_num_seqs 多出的行数：留出 dummy/临时行，避免与真实请求争抢槽位。
COPY_SFA_POOL_PADDING_ROWS = 2


# 池容量 = 每请求一行 + padding，与 runner 侧 fused_copy_sfa 行 arena 的容量保持一致。
def copy_sfa_pool_capacity(max_num_seqs: int) -> int:
    """Match the runner-owned fused_copy_sfa row arena: one row per request plus padding."""
    return max_num_seqs + COPY_SFA_POOL_PADDING_ROWS


# 计算“环形尾块”几何：只保留最后一个不满 block 的尾部，返回 (尾 token 数, 尾块下标)。
def copy_sfa_tail_geometry(kv_tokens: int, block_size: int) -> tuple[int, int]:
    """Return ``(tail_tokens, tail_block_index)`` for a finished prefill prefix.

    The circular tail only stores the incomplete last block. A 128-aligned
    prefix has nothing to prefetch.
    """
    if kv_tokens <= 0 or block_size <= 0:
        # 非法输入（空前缀或非法 block 大小）视为没有尾块。
        return 0, 0
    tail_tokens = kv_tokens % block_size
    if tail_tokens == 0:
        # 前缀刚好按 block 对齐：没有残缺尾块，无需预取。
        return 0, 0
    # 尾块下标就是已满 block 的个数。
    return tail_tokens, kv_tokens // block_size


# 决定 prefill 完成后 KV 如何落到 decode 行：
# - 整段 prompt 放得进 hot 区时走 dense 搬运，块按 b * block_size 落到行偏移；
# - 否则只预取环形尾块，块对齐的前缀交给 decode 侧的 -2 初始化。
def copy_sfa_prefill_dest_geometry(
    kv_tokens: int,
    block_size: int,
    hot_tokens: int,
) -> tuple[bool, int, int]:
    """Return ``(dense, tail_tokens, tail_block_index)`` for a finished prefill.

    ``dense=True`` when the whole prompt fits the decode row's hot region
    (``kv_tokens <= hot_tokens``): blocks ``[0, ceil(kv_tokens / block_size))``
    are D2D'd to row offsets ``b * block_size`` so the request can decode in
    the -3 non-offload state. This also covers 128-aligned prompts that the
    circular-tail path would skip entirely. Otherwise the circular tail only
    prefetches the incomplete last block; a block-aligned ``kv_tokens`` keeps
    ``(False, 0, 0)`` and the hot region arrives via the decode-side -2 init.
    """
    if kv_tokens <= hot_tokens:
        # 放得下 hot 区：走 dense 路径，调用方覆盖全部 block。
        return True, 0, 0
    # 放不下：只搬运不完整的最后一块。
    tail_tokens, tail_block_index = copy_sfa_tail_geometry(kv_tokens, block_size)
    return False, tail_tokens, tail_block_index


# 给补齐出来的 dummy 行分配“池外”私有槽位（从 len(slots) 起）并标记为 inactive，
# 这样真实行的槽位不会被 dummy 覆盖；必须传入完整的 slot 缓冲区。
def prepare_copy_sfa_dummy_slots(slots: np.ndarray, active: np.ndarray, padded_reqs: int) -> None:
    """Fill CPU views with private slots and mark every padded row inactive.

    Pass the full slot buffer: its length is the real-row pool capacity.
    """
    slots[:padded_reqs] = np.arange(padded_reqs, dtype=np.int32) + len(slots)
    # 池外编号 = 行号 + 池容量，保证与真实槽位不相交，并整体置为未激活。
    active[:padded_reqs] = False


@dataclass
class _CopySfaRequestState:
    # 绑定的 top-k 物理行号。
    slot: int
    # 上次准备时记录下来的块对齐 token 前缀；None 表示尚未记录。
    last_prefix: int | None = None


# CopySfaRequestStates：请求维度的绑定与历史；批量缓冲只是这些绑定的视图。
# 物理槽位可以复用，但前缀历史属于请求而非槽位；PD 预留（prebound）优先于本地分配。
# 新绑定时会显式失效 target/MTP 的 LIM bank，避免读到旧 owner 留下的状态。
class CopySfaRequestStates:
    """Request-owned history; batch buffers are views of these bindings.

    PD reservations remain authoritative. New bindings explicitly invalidate
    target/MTP LIM banks before metadata is built. Prefix history belongs
    to the same request incarnation, never to a reusable physical slot.
    """

    def __init__(self) -> None:
        # 活跃请求 -> 状态；_retired_requests 记录已移除但 connector 可能仍在引用的 ID；
        # _slot_generations 是每个槽位当前 owner 的单调世代，_generation_counter 为其发号器。
        self._requests: dict[str, _CopySfaRequestState] = {}
        self._retired_requests: set[str] = set()
        # Monotonic per-slot owner eras. The delayed D2H pipeline matches
        # retirement against the owner generation, never the request id.
        # 中文：每个槽位维护单调递增的 owner 世代；延迟 D2H 流水线按世代而非
        # request id 匹配退役，避免旧请求的延迟写落到新 owner 上。
        self._slot_generations: dict[int, int] = {}
        self._generation_counter = 0

    def remove_request(self, req_id: str) -> None:
        # 先从活跃表移除，再记入 retired：延迟 D2H 流水按 owner 世代匹配退役，防止串写。
        self._requests.pop(req_id, None)
        self._retired_requests.add(req_id)

    # 依据本批请求、存活集合与 PD 预留重算槽位绑定，并发布到批量缓冲区。
    def prepare(
        self,
        *,
        req_ids: Sequence[str],
        live_req_ids: Collection[str],
        slots: np.ndarray,
        active: np.ndarray,
        prebound_slots: dict[str, int],
        computed_tokens: np.ndarray | None,
        padded_reqs: int,
        block_size: int,
        hot_tokens: int,
        dummy: bool,
        lim_cache_histories: Sequence[Tensor],
        generations: np.ndarray | None = None,
    ) -> tuple[bool, dict[int, tuple[int, int]], tuple[int, ...]]:
        """Return tail restoration, dense fills, and slots needing LIM reset."""
        # 形状校验：真实行数 ≤ padded_reqs ≤ 缓冲区容量，active 长度必须等于容量。
        capacity = len(slots)
        if not 0 <= len(req_ids) <= padded_reqs <= capacity or len(active) != capacity:
            raise ValueError("fused_copy_sfa request rows exceed the slot buffer capacity")
        if generations is not None and len(generations) != capacity:
            raise ValueError("fused_copy_sfa generation rows do not match the slot buffer capacity")
        if block_size <= 0:
            raise ValueError("fused_copy_sfa block size must be positive")
        # 先把补齐的 dummy 行写成池外私有槽位并置为未激活，真实行稍后覆盖。
        prepare_copy_sfa_dummy_slots(slots, active, padded_reqs)
        if generations is not None:
            generations[:padded_reqs] = -1
        # dummy/capture 批次没有真实请求，直接返回空结果。
        if dummy:
            return False, {}, ()
        # 同一批次出现重复 req_id 会破坏一一绑定，直接拒绝。
        if len(set(req_ids)) != len(req_ids):
            raise ValueError("fused_copy_sfa batch contains duplicate request IDs")
        # Worker connector cleanup runs after forward. The runner can therefore
        # see an already-finished owner's reservation alongside its replacement.
        # Forget retirement only once the connector drops it, or this ID is
        # explicitly admitted again with fresh request state.
        # connector 在 forward 之后才清理，因此同一 owner 的旧预留可能与新状态并存：
        # 只保留仍被预留的 retired ID，并把本批重新准入的 ID 从 retired 中剔除。
        self._retired_requests.intersection_update(prebound_slots)
        self._retired_requests.difference_update(req_ids)
        prebound_slots = {req: slot for req, slot in prebound_slots.items() if req not in self._retired_requests}
        # live = 调度器认为活跃的请求 ∪ 本批 PD 预留；本批每个请求都必须有活跃 owner。
        live = set(live_req_ids) | set(prebound_slots)
        if not set(req_ids) <= live:
            raise ValueError("fused_copy_sfa batch contains a request without a live owner")
        if computed_tokens is not None and len(computed_tokens) < len(req_ids):
            raise ValueError("fused_copy_sfa computed-token rows do not cover the batch")
        # Keep live batch bindings and PD reservations awaiting their next decode.
        # 保留仍然存活的既有绑定（本批请求，或等待下次 decode 的 PD 预留）。
        retained = {req: state for req, state in self._requests.items() if req in live}
        owners: dict[int, str] = {}
        # 先登记 PD 预留：槽位必须合法且不被两个请求同时预留。
        for req, slot in prebound_slots.items():
            if not 0 <= slot < capacity:
                raise ValueError(f"fused_copy_sfa invalid PD slot {slot} for {req}")
            if slot in owners:
                raise RuntimeError(f"fused_copy_sfa slot {slot} reserved by two requests")
            owners[slot] = req
        # 再核对既有绑定：存活请求的槽位不得被换掉，也不得与别人的预留冲突。
        for req, state in retained.items():
            reserved = prebound_slots.get(req, state.slot)
            if reserved != state.slot:
                raise RuntimeError(f"fused_copy_sfa binding changed for live request {req}: {state.slot} -> {reserved}")
            if state.slot in owners and owners[state.slot] != req:
                raise RuntimeError(f"fused_copy_sfa slot {state.slot} still owned by {req}")
            owners[state.slot] = req
        # 剩余空槽按升序供给新请求；带 PD 预留的请求直接沿用其槽位。
        available = iter(slot for slot in range(capacity) if slot not in owners)
        pending: dict[str, _CopySfaRequestState] = {}
        for req in req_ids:
            if req in retained:
                continue
            new_slot = prebound_slots.get(req)
            if new_slot is None:
                new_slot = next(available, None)
            if new_slot is None:
                raise RuntimeError(f"fused_copy_sfa topk slot pool exhausted (capacity={capacity})")
            # 新绑定发放新的 owner 世代，供延迟 D2H 流水识别槽位归属。
            self._generation_counter += 1
            self._slot_generations[new_slot] = self._generation_counter
            pending[req] = _CopySfaRequestState(new_slot)
        # Publish bindings only after validating the entire ownership transition.
        # 中文：等整个所有权转移校验通过后，才一次性发布新的槽位绑定。
        invalidated_slots = tuple(state.slot for state in pending.values())
        if invalidated_slots:
            # Reset every supplied target/draft bank before publishing new
            # owners. Existing owners and inactive capture rows keep history.
            # 发布绑定前先让所有 target/draft 的 LIM bank 对新槽位写 -1；
            # 既有 owner 与非激活 capture 行保留历史。
            for last_cache in lim_cache_histories:
                last_cache[:, list(invalidated_slots)] = -1
        retained.update(pending)
        self._requests = retained
        restore_tails = False
        dense_fills: dict[int, tuple[int, int]] = {}
        # 逐行发布：写物理槽位、激活标记与该槽位的 owner 世代。
        for row, req in enumerate(req_ids):
            state = retained[req]
            slots[row] = state.slot
            active[row] = True
            if generations is not None:
                generations[row] = self._slot_generations.get(state.slot, -1)
            if computed_tokens is None:
                continue
            prefix = (int(computed_tokens[row]) // block_size) * block_size
            # 前缀比上次更小说明序列回退（重算）：需要恢复环形尾块；
            # 若同时跨越 hot 区边界，还要求 dense 填充整段 prompt。
            if state.last_prefix is not None and prefix < state.last_prefix:
                if prebound_slots:
                    restore_tails = True
                if hot_tokens and state.last_prefix >= hot_tokens > prefix:
                    dense_fills[state.slot] = (row, int(computed_tokens[row]))
            # 记录本次块对齐前缀，供下一次回退检测。
            state.last_prefix = prefix
        return restore_tails, dense_fills, invalidated_slots


# CopySfaTopkSlotAllocator：从 PD 分配到请求结束，为每个请求绑定一个稳定的 top-k 行；
# 槽位池容量独立于 max_num_seqs，异步等待的 receiver 同样占槽。
class CopySfaTopkSlotAllocator:
    """Bind a stable top-k row to a request from PD alloc until it finishes."""

    def __init__(self, capacity: int) -> None:
        # 构造槽位池：capacity 即最大并发行数，_free 是可用行号栈，
        # _req_to_slot 记录请求到行的稳定绑定，绑定在请求结束前不会改变。
        if capacity <= 0:
            raise ValueError(f"fused_copy_sfa topk slot capacity must be positive, got {capacity}")
        # capacity 为总行数；_free 是空闲行栈，_req_to_slot 是当前请求绑定表。
        self.capacity = capacity
        self._free: list[int] = list(range(capacity))
        self._req_to_slot: dict[str, int] = {}

    def bind(self, req_id: str) -> int:
        # 已绑定直接复用；没有空闲行时抛错，由调用方让请求等待而不是覆盖既有绑定。
        slot = self._req_to_slot.get(req_id)
        if slot is not None:
            return slot
        if not self._free:
            raise RuntimeError(f"fused_copy_sfa topk slot pool exhausted (capacity={self.capacity})")
        slot = self._free.pop(0)
        self._req_to_slot[req_id] = slot
        return slot

    def get(self, req_id: str) -> int | None:
        # 只读查询，未绑定返回 None。
        return self._req_to_slot.get(req_id)

    def can_bind(self, req_id: str) -> bool:
        """Check admission without reserving a row before KV allocation succeeds."""
        # 只判断是否可准入，不实际占槽：KV 分配成功后才调用 bind。
        return req_id in self._req_to_slot or bool(self._free)

    def release(self, req_id: str) -> int | None:
        # 释放绑定并把行还回空闲池；请求本就未绑定时返回 None。
        slot = self._req_to_slot.pop(req_id, None)
        if slot is not None:
            self._free.append(slot)
        return slot

    def bound_slots(self) -> dict[str, int]:
        # 返回绑定表的浅拷贝，调用方遍历时不会被并发的绑定/释放影响。
        return dict(self._req_to_slot)
