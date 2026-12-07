# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step-local Mooncake sessions for prefill scratch-buffer reuse.

Full blocks retain the ordinary pool wire format. Private snapshots use immutable
keys scoped to a scheduling batch so the next chunk cannot overwrite an active
read. The worker tracks them by the existing request ID.
"""

# =============================================================================
# 【源码阅读导读】Block-key offload plane
#
# 文件职责：
#   在 block_key plane 基础上增加 offload/Host 相关处理。
#
# 在整体链路中的位置：
#   用于需要把层数据下沉到 Host/二级存储的路径。
#
# 阅读顺序 / 关键类：
#   1. offload 保存/加载；
#   2. 与共享 buffer 的交互。
#
# 关键概念：
#   - offload plane 仍以 layer key 为单位；
#   - Host 注册需要 checked registration。
#
# 注意：
#   - 注意 Host/Device 生命周期与请求完成的顺序。
# =============================================================================

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, NamedTuple

from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs, get_group_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import require_aligned_batch_results
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    get_partial_block_index,
    sliding_window_pages,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.block_key import selected
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ReqMeta,
    block_hash_to_str,
    get_block_hashes,
)

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker


# 后端返回“对象已存在”：其他 writer 已开写，本 rank 让出即可。
_OBJECT_ALREADY_EXISTS = -705


# 私有快照：key 加生成时的 token 终点，恢复时必须精确匹配。
class BlockKeySnapshot(NamedTuple):
    # 池内对象 key。
    key: str
    # 该快照覆盖到的 token 位置。
    endpoint: int


# 用 batch+请求序号+group+块下标生成唯一私有 key，避免跨 chunk 覆盖。
def _make_snapshot(
    worker: LayerwiseKVPoolWorker, group: int, index: int, endpoint: int, snapshot_scope: str
) -> BlockKeySnapshot:
    key = worker._make_layerwise_full_key(group, f"offload_v1:{snapshot_scope}:{endpoint}:{index}")
    return BlockKeySnapshot(key, endpoint)


# 取该 group 的保留窗口长度；非复用层或未配置时返回 None。
def _num_retained_tokens(worker, group: int) -> int | None:
    config = getattr(worker, "kv_cache_config", None)
    # 非复用层不需要窗口。
    if config is None or group not in worker._reused_layers_by_group:
        return None
    cache_group = config.kv_cache_groups[group]
    # 统一取 group 的 cache spec。
    spec = get_group_layout(cache_group)
    # 混合类型取首层 spec 作为窗口来源。
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = spec.kv_cache_specs[cache_group.layer_names[0]]
    return getattr(spec, "num_retained_tokens", None)


# 计算运行中请求仍保留的滑动窗口页区间。
def _continuation_window(worker, group, endpoint, page_tokens, request) -> slice | None:
    retained_tokens = _num_retained_tokens(worker, group)
    if retained_tokens is None:
        return None
    prompt_end = getattr(request, "num_prompt_tokens", None)
    # 是否仍在 prefill 阶段。
    in_prefill = prompt_end is not None and request.target_token_len <= prompt_end
    # Target prefill retains the same window with or without speculation.
    if not in_prefill and getattr(getattr(worker, "vllm_config", None), "speculative_config", None) is not None:
        return None
    # 换算成页区间。
    return sliding_window_pages(endpoint, retained_tokens, page_tokens)


# 生成 offload 读条目：优先精确快照，其次公共 hash key。
def _load_entries(worker, request, group, hashes, mask):
    spec = request.load_spec
    # 没有可加载前缀。
    if spec is None or not spec.can_load:
        return []
    # 是否是从上一步延续的运行中请求。
    running = spec.layerwise_previous_step
    # 只有复用层才允许恢复运行中状态。
    if running and group not in worker._reused_layers_by_group:
        return []
    tokens = spec.kvpool_cached_tokens
    size = worker.grouped_block_size[group]
    # 向上取整：末尾半块也要恢复。
    end = (tokens + size - 1) // size
    ids = request.block_ids_by_group[group]
    # 恢复范围超出已分配 block 表。
    if end > len(ids):
        raise ValueError("Mooncake offload restore exceeds the allocated block table")
    # 仅运行中请求有私有快照。
    snapshots = worker._block_key_snapshots.get(request.req_id, {}).get(group, {}) if running else {}
    # 对齐状态组只能按精确快照恢复。
    if running and worker.group_uses_align_state[group] and end:
        index = end - 1
        snapshot = snapshots.get(index)
        # 端点不精确就无法安全恢复。
        if ids[index] == 0 or snapshot is None or snapshot.endpoint != tokens:
            raise ValueError("Mooncake recurrent restore requires its exact saved snapshot endpoint")
        return [(snapshot.key, index)]

    # 有保留窗口才按窗口裁剪。
    live_window = running and _num_retained_tokens(worker, group) is not None
    window = _continuation_window(worker, group, tokens, size, request) if live_window else None
    entries = []
    # 窗口外或无窗口则从 0 开始。
    for index in range(window.start if window is not None else 0, end):
        # 有窗口时：掩码未选中但存在快照的块仍要恢复。
        if live_window:
            if mask is not None and index < len(mask) and not mask[index] and index not in snapshots:
                continue
        # 无窗口：快照或掩码选中二者其一即可。
        elif index not in snapshots and not selected(mask, index):
            continue
        # null block 无法承载数据。
        if ids[index] == 0:
            # 窗口路径直接跳过。
            if live_window:
                continue
            # 非窗口路径说明元数据不一致。
            raise ValueError("Mooncake offload restore selected a null block")
        snapshot = snapshots.get(index)
        # 无私有快照：回退到公共 hash key。
        if snapshot is None:
            # 公共 key 只覆盖已完整缓存的块。
            if index >= min(tokens // size, len(hashes)):
                raise ValueError("Mooncake offload restore has no exact snapshot identity")
            key = worker._make_layerwise_full_key(group, block_hash_to_str(hashes[index]))
        # 有快照则用私有 key。
        else:
            key = snapshot.key
        entries.append((key, index))
    return entries


# 生成 offload 写条目：公共块用 hash key，私有尾部用快照 key。
def _save_entries(worker, request, view, group, hashes, snapshots, snapshot_scope):
    if not request.can_save:
        return []
    size = worker.grouped_block_size[group]
    # 对齐状态组（如 Mamba）语义不同。
    recurrent = worker.group_uses_align_state[group]
    reuses_buffer = group in worker._reused_layers_by_group
    reused_state = recurrent and reuses_buffer
    # 共享状态只支持投机 prefill，不支持 decode 提交。
    if (
        reused_state
        and worker.vllm_config.speculative_config is not None
        and request.num_prompt_tokens is not None
        and request.target_token_len > request.num_prompt_tokens
    ):
        raise NotImplementedError("Shared recurrent state supports speculative prefill, not decode commits")
    # 以目标 token 数作为本步保存终点。
    tokens = request.target_token_len
    # 计算尾块下标；复用层的非状态组允许半块。
    partial = get_partial_block_index(tokens, size, len(hashes), reuses_buffer and not recurrent)
    # 状态组尾块是包含最后 token 的块。
    if reused_state and tokens > 0:
        partial = (tokens - 1) // size
    # 完整块数量。
    end = tokens // size
    # 只有公共 hash 可覆盖完整块。
    if recurrent or not reuses_buffer:
        end = min(end, len(hashes))
    # 完整块不能越过尾块。
    if not recurrent and partial is not None:
        end = min(end, partial)
    start = request.save_start_token // size
    load_spec = request.load_spec
    # 非延续请求可跳过已命中前缀。
    if load_spec is not None and not load_spec.layerwise_previous_step:
        start = load_spec.clamp_save_start(start, size)
    # 防御性裁剪，避免空区间为负。
    start = min(start, end)
    view.save_key_block_offset = start
    # 先占位，成功开写才填 key。
    view.save_block_keys = [None] * (end - start)
    # 交给上层在尾块地址计算时使用。
    view.partial_block_index = partial

    ids = request.block_ids_by_group[group]
    # 区间或尾块必须有已分配 block。
    if end > len(ids) or (partial is not None and (partial >= len(ids) or ids[partial] == 0)):
        raise ValueError("Mooncake offload save has no allocated checkpoint or block")
    mask = request.store_masks[group] if request.store_masks is not None else None
    snapshot_start = None
    # 后端传输粒度可能大于页大小。
    transfer_size = getattr(worker, "cache_transfer_granularity", size)
    # 一个传输单元可能含多页：超出公共 hash 覆盖的部分转私有快照。
    if not recurrent and size < transfer_size:
        # A transfer unit can contain several complete pages of this group.
        # 向下对齐到传输粒度。
        public_tokens = min(tokens, len(hashes) * size) // transfer_size * transfer_size
        # 从这里开始改为私有快照。
        snapshot_start = public_tokens // size
    # 复用 buffer 的非状态组才按窗口裁剪。
    window = _continuation_window(worker, group, tokens, size, request) if reuses_buffer and not recurrent else None

    entries = []
    for index in range(start, end):
        # null block 不保存。
        if ids[index] == 0:
            continue
        # 超出公共 hash 或落在一页多块尾部：必须私有。
        private = index >= len(hashes) or (snapshot_start is not None and index >= snapshot_start)
        masked = mask is not None and index < len(mask) and not mask[index]
        # 窗口内：私有或掩码外的页必须仍活跃在保存终点。
        if window is not None:
            # Private suffix pages also have to be live at the save endpoint.
            # 窗口起点之前的页不再需要。
            if (private or masked) and index < window.start:
                continue
        # 无窗口：掩码外且非私有则跳过。
        elif masked and not private:
            continue
        # 公共块：用 hash key，并清掉可能残留的同下标快照。
        private = private or masked
        if not private:
            key = worker._make_layerwise_full_key(group, block_hash_to_str(hashes[index]))
            snapshots.pop(index, None)
        # 私有块：生成带 endpoint 的快照 key 并记录。
        else:
            snapshot = snapshots[index] = _make_snapshot(worker, group, index, tokens, snapshot_scope)
            key = snapshot.key
        # 槽位是相对 save_start 的下标。
        entries.append((key, index - start))
    # 尾块永远私有，且用 None 槽位单独传递。
    if partial is not None:
        snapshot = snapshots[partial] = _make_snapshot(worker, group, partial, tokens, snapshot_scope)
        entries.append((snapshot.key, None))
    # 非 owner 不产生写条目。
    return entries if worker._is_layerwise_save_owner(group) else []


# 批量开写：跨请求/跨 group 合并成一次 RPC。
def _open_puts(worker, slots):
    # One metadata RPC per batch across requests and groups, with each group's
    # own object size. Deduplication also prevents duplicate concurrent writers.
    # 按 key 汇总对象大小并去重。
    sizes: dict[str, int] = {}
    # 每个 group 的对象大小不同，先按 key 校验一致。
    for _, key, _, size in slots:
        # 同一 key 两种大小说明元数据错乱。
        if key in sizes and sizes[key] != size:
            raise ValueError("Mooncake offload key has inconsistent object sizes")
        sizes[key] = size
    # 已存在的对象不再开写。
    missing = worker._filter_pool_existing_keys(list(sizes))
    # 全部已存在，直接结束。
    if not missing:
        return
    started = set()
    try:
        # 一次批量 put_start，size 列表与 key 列表同序。
        codes = require_aligned_batch_results(
            "batch_put_start", missing, worker.m_store.batch_put_start(missing, [sizes[key] for key in missing])
        )
        # 只有 0 表示会话真正打开。
        started = {key for key, code in zip(missing, codes, strict=True) if code == 0}
        # 先记账，异常时可精确回滚。
        with worker._put_started_keys_lock:
            worker._put_started_keys.update(started)
        # Like the layerwise path, leave an existing PUT to its owner.
        # The competing writer may still be in flight during an existence probe.
        # 已存在（-705）不算失败，其余非 0 才是真拒绝。
        rejected = [key for key, code in zip(missing, codes, strict=True) if code not in (0, _OBJECT_ALREADY_EXISTS)]
        # 真正失败且池中确实不存在才报错。
        if rejected and worker._filter_pool_existing_keys(rejected):
            raise RuntimeError("Mooncake offload could not open a required PUT session")
    # 异常时回滚已开的会话。
    except Exception:
        worker._queue_layerwise_revoke_keys(list(started))
        raise
    # 把成功开写的 key 填回各请求视图。
    for view, key, slot, _ in slots:
        # started 会被消耗，保证同一 key 只填一个视图。
        if key in started:
            # Use one request's source pages for a deduplicated public write.
            started.remove(key)
            # 尾块槽位。
            if slot is None:
                view.save_last_block_key = key
            else:
                view.save_block_keys[slot] = key


# offload 入口：每 group 准备一次，逐层传输时只选各自地址偏移。
def prepare_offload_sessions(
    worker: LayerwiseKVPoolWorker, requests: list[ReqMeta], snapshot_batch_id: str | None
) -> dict[int, list[ReqMeta]]:
    """Prepare every group once; layers only select their address offsets."""
    # 新一步开始，清除中止标记。
    worker._layer_load_aborted.clear()
    worker._current_layerwise_request_ids = {request.req_id for request in requests}
    worker._current_layerwise_last_chunk_req_ids = {request.req_id for request in requests if request.is_last_chunk}
    # 每 group 一份请求视图。
    groups: dict[int, list[ReqMeta]] = {group: [] for group in worker.cacheable_group_ids}
    # 所有 group 的读槽位，最后统一开读。
    get_slots = []
    # (视图, key, 槽位, 对象大小)。
    put_slots: list[tuple[ReqMeta, str, int | None, int]] = []
    # 本步结束要整体替换的快照表。
    next_snapshots: dict[str, dict[int, dict[int, BlockKeySnapshot]]] = {}
    # 批内序号用于生成唯一快照 key。
    for request_index, request in enumerate(requests):
        assert snapshot_batch_id is not None
        # 批 id + 请求序号保证同一请求的 key 唯一。
        snapshot_scope = f"{snapshot_batch_id}:{request_index}"
        load_spec = request.load_spec
        running = load_spec is not None and load_spec.layerwise_previous_step
        # 只有延续请求继承旧快照。
        previous = worker._block_key_snapshots.get(request.req_id, {}) if running else {}
        snapshots = next_snapshots.setdefault(request.req_id, {})
        cached = load_spec.kvpool_cached_tokens if load_spec is not None and load_spec.can_load else 0
        # A running chunk can end inside a block. Use the aligned reachability
        # window for its full pages and let private snapshots cover the tail.
        # 向下对齐到传输粒度，供可达掩码使用。
        aligned = cached // worker.cache_transfer_granularity * worker.cache_transfer_granularity
        # 计算本步可达块的读掩码。
        masks = worker._compute_reachable_load_masks(request, aligned)
        # 逐可缓存 group 生成视图。
        for group in worker.cacheable_group_ids:
            # 每 group 一份浅拷贝视图。
            view = copy(request)
            # 下面临时字段都是 group 局部的，必须重建。
            view.load_block_keys = []
            view.load_keys = []
            view.save_block_keys = []
            view.partial_block_index = None
            view.save_last_block_key = view.load_last_block_key = None
            view.load_key_block_offset = 0
            # 按本 group 的 block 大小重算 hash。
            hashes = get_block_hashes(request.block_hashes, worker.grouped_block_size[group], worker.hash_block_size)
            # 可达读掩码。
            mask = masks[group] if masks is not None else None
            # 是否有保留窗口。
            has_live_window = _num_retained_tokens(worker, group) is not None
            # 半块且无窗口：掩码无法表达尾部，交给快照逻辑。
            if cached != aligned and running and not has_live_window:
                mask = None
            # 生成本组读条目。
            entries = _load_entries(worker, request, group, hashes, mask)
            # 按下标开槽。
            view.load_block_keys = [None] * (max((index for _, index in entries), default=-1) + 1)
            # 填槽并收集 get_start 参数（block_id 来自本 group）。
            for key, index in entries:
                view.load_block_keys[index] = key
                get_slots.append((view, key, request.block_ids_by_group[group][index], index))
            # 继承旧快照的副本，避免原地修改历史状态。
            group_snapshots = snapshots.setdefault(group, previous.get(group, {}).copy())
            # 生成写条目并更新快照表。
            saves = _save_entries(worker, request, view, group, hashes, group_snapshots, snapshot_scope)
            # 对象大小按 group 求和。
            put_slots.extend((view, key, slot, sum(worker.group_block_len[group])) for key, slot in saves)
            groups[group].append(view)
    # 先开读再开写，任何一步失败都整体回滚。
    try:
        # 先开读，保证读的对象本步不被覆盖。
        worker._open_layerwise_get_sessions(get_slots)
        # 统一检查开读阶段记录的错误。
        worker._check_hybrid_load_errors()
        # 再批量开写。
        _open_puts(worker, put_slots)
        # 清掉全 None 的占位列表，减少后续无效遍历。
        for views in groups.values():
            for view in views:
                # 全为 None 时裁剪成空列表。
                if not any(view.save_block_keys):
                    view.save_block_keys = []
    # 任一步失败：中止本步并释放已开会话。
    except Exception:
        # 中止本步所有读。
        worker._layer_load_aborted.set()
        # 释放已开的读写会话。
        worker._data_plane.finish_sessions()
        raise
    # 全部成功才提交新快照表，保证失败时旧状态不变。
    worker._block_key_snapshots.update(next_snapshots)
    return groups
