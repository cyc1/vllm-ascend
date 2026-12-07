# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Block-key plane: the pool stores one addressable object per block.

Two session protocols live here, both ending in the same worker store I/O:

* Single group (``block_key_hybrid`` unset): one group, one hash-addressed
  object per block plus a request-scoped trailing partial-block key. The
  requests themselves carry the session slots.
* Hybrid (multi-group): per-group request views isolate each group's key
  slots while preserving real request ownership; only complete blocks are
  published, and reachability masks gate both load and save entries.
"""

# =============================================================================
# 【源码阅读导读】Block-key layerwise plane
#
# 文件职责：
#   实现基于 key 的逐层保存/加载：每层一个 key，批量 copy 后 commit。
#
# 在整体链路中的位置：
#   Mooncake backend 的 layerwise 数据面。
#
# 阅读顺序 / 关键类：
#   1. save/load；
#   2. batch_copy_put/get；
#   3. commit/revoke。
#
# 关键概念：
#   - key 包含 layer_id 与分片坐标；
#   - commit 后对象才对读者可见。
#
# 注意：
#   - 失败必须 revoke，避免半写对象污染池。
# =============================================================================

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

from vllm.logger import logger

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, RSWASpec, get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import supports_bounded_replay
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.base import (
    LayerwiseDataPlane,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ReqMeta,
    block_hash_to_str,
    get_block_hashes,
)

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import (
        LayerwiseKVPoolWorker,
    )


# 掩码为 None 视为全选；越界按未选中处理。
def selected(mask, index: int) -> bool:
    return mask is None or (0 <= index < len(mask) and bool(mask[index]))


# block_key 数据面：每个 block 在池中是一个按 hash 寻址的独立对象。
class BlockKeyDataPlane(LayerwiseDataPlane):
    """Session bookkeeping for backends addressing one object per block."""

    # 缓存是否保留运行中请求的 full-attention 前缀，决定 hybrid 下的读语义。
    def __init__(self, worker: LayerwiseKVPoolWorker):
        # 所有 plane 辅助函数都通过 worker 在调用时解析，避免缓存绑定方法。
        self._worker = worker
        # 构造时算一次，避免每步重复检查模型结构。
        self._retain_running_prefix = self._can_retain_running_prefix(worker)
        # 只在该优化生效时打印一次，便于确认走了哪条路径。
        if self._retain_running_prefix:
            logger.info("Mooncake layerwise keeps the full-attention prefix resident across prefill chunks")

    @staticmethod
    # 只有 DSv4.1 全注意力生产端 + mooncake hybrid 才保留运行中前缀。
    def _can_retain_running_prefix(worker: LayerwiseKVPoolWorker) -> bool:
        # Running DSv4.1 requests retain their full-attention source pages,
        # including blocks adopted from local prefix-cache hits. Private
        # SWA/state groups are outside this plane.
        # 多个条件必须同时成立，否则退回普通逐块语义。
        if not (
            worker.block_key_hybrid
            and worker.kv_role == "kv_producer"
            and worker.backend_name == "mooncake"
            and worker.kv_cache_config is not None
            and worker.cacheable_group_ids
            and supports_bounded_replay(worker.vllm_config.model_config)
        ):
            return False
        # 任一可缓存组含非纯全注意力层就不启用。
        for group_id in worker.cacheable_group_ids:
            # 取该 group 各层的布局 spec。
            specs = get_group_layer_layouts(worker.kv_cache_config.kv_cache_groups[group_id]).values()
            # RSWA 也是 FullAttentionSpec 子类，必须显式排除。
            if not all(
                isinstance(layer_spec, FullAttentionSpec) and not isinstance(layer_spec, RSWASpec)
                for layer_spec in specs
            ):
                return False
        return True

    # --- step entry points -----------------------------------------------------

    # 本步开始：offload 走专用路径，hybrid 走多 group，其余单 group。
    def prepare_sessions(self, requests: list[ReqMeta]) -> dict[int, list[ReqMeta]]:
        worker = self._worker
        # offload 需要私有快照语义，单独实现。
        if worker.layerwise_offload:
            # 延迟导入，避免 offload 模块与本地模块循环依赖。
            from .block_key_offload import prepare_offload_sessions

            return prepare_offload_sessions(worker, requests, worker._snapshot_batch_id)
        # 多 group：每 group 一份请求视图。
        if worker.block_key_hybrid:
            return self._prepare_hybrid_sessions(requests)
        self._prepare_single_group_sessions(requests)
        # 空 dict 表示不需要 group 视图，上层沿用原 requests。
        return {}

    # 本步结束：按是否中止/offload 选择重试释放还是正常终结。
    def finish_sessions(self) -> None:
        worker = self._worker
        # 中止或 offload 走 retry 释放：保留对象供下一步重读。
        if worker._layer_load_aborted.is_set() or worker.layerwise_offload:
            # 全部请求都要释放。
            req_ids = worker._current_layerwise_request_ids.copy()
            worker._release_layerwise_requests_for_retry(req_ids)
        # 正常完成：只终结最后 chunk 的请求。
        else:
            req_ids = worker._current_layerwise_last_chunk_req_ids.copy()
            worker._release_layerwise_requests_terminal(req_ids)
        # 从跟踪集合移除，避免下一步重复释放。
        worker._current_layerwise_request_ids.difference_update(req_ids)
        worker._current_layerwise_last_chunk_req_ids.difference_update(req_ids)

    # --- single-group protocol ---------------------------------------------------

    # 单 group：先开读会话再开写会话，保证读到的对象不被本步覆盖。
    def _prepare_single_group_sessions(self, requests: list[ReqMeta]) -> None:
        worker = self._worker
        # 新一步开始，清除上一步的中止标记。
        worker._layer_load_aborted.clear()
        worker._current_layerwise_request_ids = {request.req_id for request in requests}
        worker._current_layerwise_last_chunk_req_ids = {request.req_id for request in requests if request.is_last_chunk}
        # (请求, key, block_id, 槽位) 四元组，供批量 get_start。
        get_key_slots: list[tuple[ReqMeta, str, int, int | None]] = []
        # 收集所有请求的读槽位。
        for request in requests:
            # 单请求最多产出一个尾块槽位。
            get_key_slots.extend(
                (request, key, block_id, slot) for key, block_id, slot in self._prepare_single_get_session(request)
            )
        # 一次批量开读，失败时内部会清空对应 key 槽位。
        worker._open_layerwise_get_sessions(get_key_slots)
        # 读准备完再开写，避免写覆盖正在读的对象。
        for request in requests:
            self._prepare_single_put_session(request)

    # 为单个请求生成每层 block key 并开写会话。
    def _prepare_single_put_session(self, request: ReqMeta) -> None:
        worker = self._worker
        # 每次重建，避免沿用上一步的陈旧 key。
        request.save_block_keys = []
        request.save_last_block_key = None
        # 非保存 owner 或不可保存：本请求不写。
        if not worker._is_layerwise_save_owner() or not request.can_save:
            return

        # 起始 token 换算成 block 下标。
        start_block = request.save_start_token // worker.block_size
        end_block = request.save_end_token // worker.block_size
        # 命中前缀的请求可能只需保存尾部，需要 clamp。
        if request.load_spec is not None:
            start_block = request.load_spec.clamp_save_start(start_block, worker.block_size)
        # 按 hash block 大小重算块哈希，作为对象 key。
        group_block_hashes = get_block_hashes(request.block_hashes, worker.block_size, worker.hash_block_size)
        # 记录 key 表相对 block 表的起点偏移。
        request.save_key_block_offset = start_block
        # 先占位，只有成功开写的槽位才填 key。
        request.save_block_keys = [None] * max(0, end_block - start_block)
        # (key, 槽位, block 下标)，槽位 None 表示尾块。
        key_slots: list[tuple[str, int | None, int]] = []
        # 最多到已有 hash 的数量。
        for block_index in range(start_block, min(end_block, len(group_block_hashes))):
            # 单 group 固定 group 0。
            key = worker._make_layerwise_full_key(0, block_hash_to_str(group_block_hashes[block_index]))
            request.save_block_keys[block_index - start_block] = key
            key_slots.append((key, block_index - start_block, block_index))

        # 尾块 key 带请求 id，是请求级私有对象。
        if request.partial_block_index is not None:
            request.save_last_block_key = worker._make_layerwise_full_key(0, f"{request.req_id}_lastblock")
            key_slots.append((request.save_last_block_key, None, request.partial_block_index))

        # 去重：同一 hash 可能被多个请求共享。
        requested_keys = list(dict.fromkeys(key for key, _, _ in key_slots))
        # 没有要写的 key，提前结束。
        if not requested_keys:
            return
        # 与发送线程共享的集合，读改写必须在锁内。
        with worker._put_started_keys_lock:
            # 已被其他请求开写的 key 直接复用。
            previously_started = set(requested_keys) & worker._put_started_keys
            new_keys = [key for key in requested_keys if key not in worker._put_started_keys]

        # Decode 侧保存：只为缺失的前缀祖先补写。
        if worker.kv_role == "kv_consumer" and worker.save_decode_cache:
            # Fill only Prefill ancestors missing from the pool when Decode
            # first saves a completed block.
            # 池中已存在的不再重复写。
            missing_keys = worker._pool_keys_missing(new_keys)
            new_keys = [key for key in new_keys if key in missing_keys]

        # 汇总可写的 key，后续据此填槽位。
        started = set(previously_started)
        # 有新 key 才需要一次批量 put_start。
        if new_keys:
            try:
                # 对象大小用于后端预分配。
                results = worker._start_layerwise_put_keys(new_keys, worker._layerwise_object_size_bytes())
            # 开写失败：仍把 key 记入 started 并排队撤销，保证回收。
            except Exception as exc:
                logger.error("Layerwise batch_put_start failed keys=%s error=%s", new_keys, exc)
                # 先记账，revoke 时才不会漏。
                with worker._put_started_keys_lock:
                    worker._put_started_keys.update(new_keys)
                # 交给发送线程串行 revoke。
                worker._queue_layerwise_revoke_keys(new_keys)
            else:
                # 只有 0 表示会话真正打开。
                newly_started = {key for key, result in zip(new_keys, results, strict=True) if result == 0}
                with worker._put_started_keys_lock:
                    # 记录成功打开的会话。
                    worker._put_started_keys.update(newly_started)
                started.update(newly_started)

        # 把成功开写的 key 填回请求槽位。
        for key, slot, _ in key_slots:
            if key in started:
                # 尾块槽位用单独字段。
                if slot is None:
                    request.save_last_block_key = key
            # 尾块未开写：清空，避免上层误用。
            elif slot is None:
                request.save_last_block_key = None
            # 普通槽位未开写：显式置 None，表示该块本步不写。
            else:
                request.save_block_keys[slot] = None
        # 登记 put 归属，失败/完成时可精确定位请求。
        worker._layerwise_session_tracker.register_put_keys(
            request.req_id,
            ((key, block_index) for key, _, block_index in key_slots if key in started),
        )

    # 为单个请求解析可命中的读 key，并校验 block 是否已分配。
    def _prepare_single_get_session(self, request: ReqMeta) -> list[tuple[str, int, int | None]]:
        worker = self._worker
        request.load_block_keys = []
        request.load_last_block_key = None
        request.load_keys = []
        # 本步候选 (key, block 下标)。
        current_entries: list[tuple[str, int]] = []
        load_spec = request.load_spec
        # 有可加载前缀才继续。
        if load_spec is not None and load_spec.can_load:
            # 默认用池内可见的缓存 token 数。
            cached_tokens = load_spec.kvpool_cached_tokens
            # 非 eagle 用 pool_hit_tokens，与调度命中口径一致。
            if not worker.use_eagle:
                cached_tokens = load_spec.pool_hit_tokens
            # vLLM 已计入的 token 起点。
            start_block = load_spec.vllm_cached_tokens // worker.block_size
            # 完整可读块数。
            cached_full_blocks = cached_tokens // worker.block_size
            group_block_hashes = get_block_hashes(request.block_hashes, worker.block_size, worker.hash_block_size)
            end_block = min(cached_full_blocks, len(group_block_hashes))
            # 逐完整块生成 hash key。
            for block_index in range(start_block, end_block):
                current_entries.append(
                    (
                        worker._make_layerwise_full_key(0, block_hash_to_str(group_block_hashes[block_index])),
                        block_index,
                    )
                )
            # 有半块，或还有未覆盖的完整块时，需要尾块。
            needs_last_block = cached_tokens % worker.block_size != 0 or (
                cached_tokens > 0 and end_block < cached_full_blocks
            )
            # 半块落在下一个块；整块命中则尾块是最后一个完整块。
            partial_block_index = cached_full_blocks if cached_tokens % worker.block_size else cached_full_blocks - 1
            # 尾块必须落在已分配 block 表内。
            if needs_last_block and 0 <= partial_block_index < len(request.block_ids):
                current_entries.append(
                    (
                        worker._make_layerwise_full_key(0, f"{request.req_id}_lastblock"),
                        partial_block_index,
                    )
                )

        # 与已跟踪会话合并，避免重复开读。
        load_entries = worker._layerwise_session_tracker.prepare_load_entries(request.req_id, current_entries)
        # 再按 block 表长度过滤一次。
        valid_entries = [
            (key, block_index) for key, block_index in load_entries if 0 <= block_index < len(request.block_ids)
        ]
        # 无可读 key。
        if not valid_entries:
            return []
        # key 表与 block 表对齐，偏移为 0。
        request.load_key_block_offset = 0
        # 按下标建槽位，空洞保持 None。
        request.load_block_keys = [None] * (max(block_index for _, block_index in valid_entries) + 1)
        key_slots: list[tuple[str, int, int | None]] = []
        # 填 key 槽并产出待开读的 (key, block_id, 下标)。
        for key, block_index in valid_entries:
            request.load_block_keys[block_index] = key
            key_slots.append((key, request.block_ids[block_index], block_index))
        return key_slots

    # --- hybrid (multi-group) protocol ---------------------------------------------

    # hybrid：先快照已开写集合，失败时只回滚本步新增的 key。
    def _prepare_hybrid_sessions(self, requests: list[ReqMeta]) -> dict[int, list[ReqMeta]]:
        worker = self._worker
        worker._layer_load_aborted.clear()
        # 快照必须在准备前取，才能区分本步新增。
        with worker._put_started_keys_lock:
            previously_started = worker._put_started_keys.copy()
        # 准备阶段还没提交 payload，失败可安全回滚。
        try:
            return self._prepare_group_sessions(requests)
        except Exception:
            # Preparation has not submitted payload transfers yet. Roll back other
            # groups too if a later group's session allocation fails.
            # 通知所有读取停止。
            worker._layer_load_aborted.set()
            # 只撤销本步新增的 key，不误删其他 writer 的对象。
            with worker._put_started_keys_lock:
                keys = list(worker._put_started_keys - previously_started)
            worker._queue_layerwise_revoke_keys(keys)
            # 释放已开的读会话。
            self.finish_sessions()
            raise

    # 多 group：每 group 隔离 key/会话，但保留真实请求归属。
    def _prepare_group_sessions(self, requests: list[ReqMeta]) -> dict[int, list[ReqMeta]]:
        """Views isolate per-group key slots while preserving real request ownership.

        Hybrid pooling publishes only complete blocks. Partial compressor/SWA state
        is not a portable snapshot: the shared coordinator supplies aligned extents
        and masks for the reachable state at each boundary.
        """
        worker = self._worker
        # 每 group 一份请求视图。
        result: dict[int, list[ReqMeta]] = {group: [] for group in range(worker.num_kv_cache_groups)}
        get_slots: list[tuple[ReqMeta, str, int, int | None]] = []
        tracker = worker._layerwise_session_tracker
        # 全部请求 id，供 finish_sessions 判断。
        worker._current_layerwise_request_ids = {request.req_id for request in requests}
        # 只有最后 chunk 才在正常完成后终结。
        worker._current_layerwise_last_chunk_req_ids = {request.req_id for request in requests if request.is_last_chunk}
        # 逐请求生成 group 视图。
        for request in requests:
            # 默认以保存起点作为已覆盖 token。
            cached_tokens = request.save_start_token
            # 有可加载前缀时以池内可见 token 为准。
            if request.load_spec is not None and request.load_spec.can_load:
                cached_tokens = request.load_spec.kvpool_cached_tokens
                # 所有 group 都可缓存时才用 pool_hit_tokens。
                if not worker.use_eagle and len(worker.cacheable_group_ids) == worker.num_kv_cache_groups:
                    cached_tokens = request.load_spec.pool_hit_tokens
            # 运行中请求的前缀仍常驻，可直接复用。
            resident_prefix = (
                self._retain_running_prefix
                and request.load_spec is None
                and 0 < cached_tokens <= request.computed_prefix_tokens
            )
            # 常驻前缀无需掩码；否则算可达块。
            load_masks = None if resident_prefix else worker._compute_reachable_load_masks(request, cached_tokens)
            # 只处理可缓存 group。
            for group in worker.cacheable_group_ids:
                # Skip private rings before deriving token hashes: their physical
                # capacity need not even be divisible by the hash block size.
                # 本 group 的 block 大小可能与其他 group 不同。
                block_size = worker.grouped_block_size[group]
                # 浅拷贝请求：只隔离本 group 的 key/session 字段。
                view = copy(request)
                # Keep the complete group block table: LayerBatchBuilder indexes it
                # using task.group_id. Only key/session metadata is group-local.
                # 下面临时字段都是 group 局部的，必须重建。
                view.save_block_keys = []
                view.load_block_keys = []
                view.load_keys = []
                view.save_last_block_key = view.load_last_block_key = None
                view.partial_block_index = None
                # 把视图挂到本 group 的返回列表。
                result[group].append(view)
                view.load_key_block_offset = 0
                # 本 group 的物理 block 表。
                ids = request.block_ids_by_group[group]
                # 按本 group 的 block 大小重算 hash。
                hashes = get_block_hashes(request.block_hashes, block_size, worker.hash_block_size)
                # 可达读掩码。
                load_mask = load_masks[group] if load_masks is not None else None
                # store 掩码决定哪些块允许写。
                store_mask = request.store_masks[group] if request.store_masks is not None else None

                # 闭包默认参绑定当前 group/hashes，避免循环变量晚绑定。
                def key(index, group=group, hashes=hashes):
                    return worker._make_layerwise_full_key(group, block_hash_to_str(hashes[index]))

                # 非常驻前缀才需要显式开读会话。
                if not resident_prefix:
                    # 从 vLLM 已覆盖位置开始读。
                    start = request.load_spec.vllm_cached_tokens // block_size if request.load_spec is not None else 0
                    # 最多读到已缓存完整块。
                    load_end = min(len(ids), cached_tokens // block_size)
                    # 只读掩码选中的可达块；列表推导一次生成候选 key。
                    entries = (
                        [
                            (key(index), index)
                            for index in range(start, min(load_end, len(hashes)))
                            if selected(load_mask, index)
                        ]
                        if request.load_spec is not None and request.load_spec.can_load
                        else []
                    )
                    # 与已跟踪会话合并，追加 group 维度。
                    entries = tracker.prepare_load_entries(request.req_id, entries, group_id=group)
                    # tracker 可能返回历史条目，需再裁剪到本步范围。
                    entries = [
                        (name, index)
                        for name, index in entries
                        if start <= index < load_end and selected(load_mask, index)
                    ]
                    # 按下标开槽，末尾空洞保持 None。
                    view.load_block_keys = [None] * (max((index for _, index in entries), default=-1) + 1)
                    # 填 key 槽并收集 get_start 参数。
                    for name, index in entries:
                        view.load_block_keys[index] = name
                        get_slots.append((view, name, ids[index], index))

                # 保存起点换算成块下标。
                start = request.save_start_token // block_size
                # 同时受 hash 数与物理 block 数限制。
                end = min(request.save_end_token // block_size, len(hashes), len(ids))
                # 命中前缀可跳过已存在部分。
                if request.load_spec is not None:
                    start = request.load_spec.clamp_save_start(start, block_size)
                # 写回对齐后的结束 token，供上层判断。
                view.save_end_token = end * block_size
                view.save_key_block_offset = start
                # 先占位，成功开写才填 key。
                view.save_block_keys = [None] * max(0, end - start)
                # 不可保存或非 owner：本 group 只读不写。
                if not request.can_save or not worker._is_layerwise_save_owner(group):
                    continue
                # 只写 store 掩码选中的块。
                key_indices = [(key(index), index) for index in range(start, end) if selected(store_mask, index)]
                names = [name for name, _ in key_indices]
                # 已开写的 key 直接复用。
                with worker._put_started_keys_lock:
                    started = set(names) & worker._put_started_keys
                new = [name for name in names if name not in started]
                # A block that is already readable in the pool must never be re-put.
                # Mooncake refuses to write into a committed object
                # (MMC_UNMATCHED_KEY) and the aborted session leaves that object
                # unusable for every reader. `_put_started_keys` only covers writers
                # still in flight, and it is cleared once a session commits, so
                # every later request sharing the prefix — and every concurrent
                # prefill rank, whose keys carry no DP component — would otherwise
                # re-open a session over the same committed blocks forever.
                # The non-layerwise path filters through
                # Backend.requires_exists_before_put; the hybrid path must too.
                if new:
                    # 过滤掉池中已存在的 key。
                    missing = worker._filter_pool_existing_keys(new)
                    # 记录有多少块因已存在被跳过。
                    if len(missing) != len(new):
                        logger.debug(
                            "Mooncake hybrid: req=%s group=%d skipping %d/%d blocks already pooled",
                            request.req_id,
                            group,
                            len(new) - len(missing),
                            len(new),
                        )
                    # 只保留池中缺失、需要新开写的 key。
                    new = missing
                if new:
                    try:
                        # 本 group 对象大小 = 各 cache 段长度之和。
                        codes = worker._start_layerwise_put_keys(new, sum(worker.group_block_len[group]))
                    # 开写异常：先排队撤销再上抛，交给外层统一回滚。
                    except Exception:
                        worker._queue_layerwise_revoke_keys(new)
                        raise
                    # 0 表示会话已打开。
                    started_now = {name for name, code in zip(new, codes, strict=True) if code == 0}
                    # 非 0 表示会话未打开：本 rank 无所有权，不能 revoke。
                    rejected = [name for name, code in zip(new, codes, strict=True) if code != 0]
                    # 只告警不动作，避免撤销其他 rank 已提交的对象。
                    if rejected:
                        # Non-zero means the session was never opened, so this rank
                        # owns nothing to revoke — and revoking a key another rank
                        # committed would discard its object. Report instead of
                        # acting: this used to be dropped in silence, which is how a
                        # permanently unhittable pool went unnoticed.
                        logger.warning(
                            "Mooncake hybrid put_start rejected %d/%d keys for group %d (codes=%s); "
                            "those blocks stay unsaved this step.",
                            len(rejected),
                            len(new),
                            group,
                            [code for code in codes if code != 0][:4],
                        )
                    # 把本批成功开写的 key 并入 started。
                    started.update(started_now)
                    # 有新会话才需要记账。
                    if started_now:
                        with worker._put_started_keys_lock:
                            worker._put_started_keys.update(started_now)
                # 只把真正开写的 key 填回视图槽位。
                for name, index in key_indices:
                    if name in started:
                        view.save_block_keys[index - start] = name
                # 登记 put 归属与 block 下标。
                tracker.register_put_keys(
                    request.req_id, ((name, index) for name, index in key_indices if name in started), group_id=group
                )
        # 所有 group 的读槽位一次批量开读。
        worker._open_layerwise_get_sessions(get_slots)
        return result
