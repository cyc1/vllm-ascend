# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""GVA plane: the pool stores data behind worker-allocated virtual addresses."""

# =============================================================================
# 【源码阅读导读】GVA layerwise plane
#
# 文件职责：
#   实现基于 GVA 的逐层保存/加载：写端 alloc + lease，读端按地址 copy。
#
# 在整体链路中的位置：
#   Memcache backend 的 layerwise 数据面。
#
# 阅读顺序 / 关键类：
#   1. batch_alloc/add_lease；
#   2. batch_copy；
#   3. get_start/copy/get_end。
#
# 关键概念：
#   - GVA：全局虚拟地址；
#   - lease：防止读写期间被驱逐；
#   - write_finish：写完成确认。
#
# 注意：
#   - 地址与 lease 必须成对管理，失败要释放。
# =============================================================================

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import BlockHash

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    get_partial_block_index,
)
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

# Read lease TTL (ms) for the layerwise load path. batch_add_lease acquires a
# read lease before batch_copy(G2L); the lease must cover the asynchronous
# multi-layer load time.
# 读租约 TTL 需覆盖异步多层加载，避免读过程中对象被驱逐。
LAYERWISE_READ_LEASE_TTL_MS = 5 * 60 * 1000
# UINT64_MAX：后端用该值表示“命中 SSD、需要 rewarm”。
MEMCACHE_SSD_HIT_GVA = (1 << 64) - 1
# add_lease 返回：状态未匹配（对象尚不可读）。
MEMCACHE_UNMATCHED_STATE = -3101
# add_lease 返回：key 未匹配。
MEMCACHE_UNMATCHED_KEY = -3102


# 读计划的不可变容器，构造后只改 gvas 内容。
@dataclass
# 单个 group 的读计划：gva 缓冲、块下标、key 与快照回退关系。
class _LoadGroup:
    # 与 block_ids 等长的 gva 表，0 表示本步不读。
    gvas: np.ndarray
    # 本组要读的 block 下标（含尾块）。
    block_indices: list[int]
    # 与 block_indices 一一对应的池 key。
    keys: list[str]
    # 末尾是否是请求级 partial 块。
    has_partial: bool
    # 公共 key 缺失时可回退到的私有快照 key。
    snapshot_fallbacks: dict[int, str]


# 一个请求的完整读计划 + 其涉及的公共 key 集合。
_LoadPlan = tuple[ReqMeta, list[_LoadGroup], dict[str, None]]


# 应用掩码选块；短掩码之外的区域默认可视。
def _select_block_indices(start: int, end: int, mask: Sequence[bool] | None) -> range | list[int]:
    """Select visible blocks, allowing the region beyond a short mask."""
    # 无掩码或整段在掩码外：全部可视。
    if mask is None or start >= min(end, len(mask)):
        return range(start, end)
    mask_end = min(end, len(mask))
    # numpy 掩码一次性取真值下标。
    if isinstance(mask, np.ndarray):
        selected = (np.flatnonzero(mask[start:mask_end]) + start).tolist()
    # 普通序列逐项扫描。
    else:
        selected = [index for index in range(start, mask_end) if mask[index]]
    # 掩码之外的块默认可视（短掩码语义）。
    selected.extend(range(mask_end, end))
    return selected


# GVA 数据面：写端 alloc+lease，读端 lease+copy，对象以虚拟地址寻址。
class GvaDataPlane(LayerwiseDataPlane):
    """GVA-addressed pooling: allocate write targets and lease readable GVAs.

    The save path allocates per-group GVAs plus the request-scoped trailing
    partial block; the load path resolves resident GVAs, rewarm-queries
    SSD-only keys, and acquires read leases before ``batch_copy(G2L)``.
    Shared machinery (store handle, key construction, the save-disable
    circuit breaker, failure recording) stays on the worker and is reached
    through ``self._worker``.
    """

    # 只持 worker 引用，所有 helper 调用时解析，便于替换实现。
    def __init__(self, worker: LayerwiseKVPoolWorker):
        self._worker = worker

    # 先解析读地址再分配写目标，避免分配把 partial key 指向新对象。
    def prepare_sessions(self, requests: list[ReqMeta]) -> dict[int, list[ReqMeta]]:
        """GVA opens no pool sessions; resolve the transfer targets instead.

        Protect the previous partial before allocating the next snapshot:
        load preparation queries the pool-registered GVA of the previous
        step's snapshot, so it must complete before save allocation
        repoints the partial key at a fresh one.
        """
        # 读准备先做：查询上一步 partial 的注册 gva。
        self._prepare_load_gvas(requests)
        # 写分配后做：此时才能把 partial key 指向新对象。
        self._alloc_gvas_for_save(requests)
        # GVA 不用 group 视图。
        return {}

    def finish_sessions(self) -> None:
        """GVA loads read through worker-held addresses, not pool sessions."""

    # --- save path -----------------------------------------------------------

    # 写路径入口：逐请求分配 gva，任一失败即整步降级。
    def _alloc_gvas_for_save(self, requests: list[ReqMeta]) -> None:
        worker = self._worker
        # 未启用层传输则无需分配。
        if not worker.use_layerwise_transfer:
            return
        # 纯消费端且不保存 decode cache：无需分配。
        if worker.kv_role == "kv_consumer" and not worker.save_decode_cache:
            return
        # 跨请求复用 hash 字符串化结果。
        hash_strings: dict[BlockHash | str, str] = {}
        # A request can allocate a public key before the key is published.
        public_allocated: set[str] = set()
        # 逐请求分配；失败后立即熔断。
        for request in requests:
            # 已降级则停止后续请求。
            if worker._save_disabled.is_set():
                break
            # 不可保存的请求跳过。
            if not request.can_save:
                continue
            # 非延续请求：清掉上一步私有快照。
            if worker.layerwise_offload and (
                request.load_spec is None or not request.load_spec.layerwise_previous_step
            ):
                worker._snapshot_keys.pop(request.req_id, None)
            # 单请求分配失败。
            if self._alloc_gvas_for_save_for_request([request], hash_strings, public_allocated) is False:
                logger.error("Memcache save preparation failed for %s", request.req_id)
                # 熔断本步保存。
                worker._save_disabled.set()
        # 熔断后统一收尾，关闭保存标记。
        if worker._save_disabled.is_set():
            # batch_alloc may return a shared allocation. Stop this step's
            # saves without deleting keys that another writer may have published.
            # 所有请求都关闭保存，防止后续层继续尝试。
            for request in requests:
                # offload 需要把请求记为失败以便重试。
                if worker.layerwise_offload and request.can_save:
                    worker._record_failed_request(request)
                    worker._snapshot_keys.pop(request.req_id, None)
                # 关闭保存标记。
                request.can_save = False
                # 清空待写 key。
                request.save_keys = []

    # 在 batch_copy 前为单请求分配各 group 的写目标 gva。
    def _alloc_gvas_for_save_for_request(
        self, requests: list[ReqMeta], hash_strings: dict[BlockHash | str, str], public_allocated: set[str]
    ) -> bool | None:
        """Allocate per-group GVA on the worker side right before batch_copy.

        For multi-group models, iterates all KV cache groups and allocates
        per-group GVAs. Key format: model@group_id@hash@head_or_tp_rank
        (multi-group) or model@hash@head_or_tp_rank (single-group, backward
        compat with PR #11585).

        Public keys are allocated at most once per step. Allocations are not
        cached across steps. Blocks already committed in the pool are filtered
        out with a medium-agnostic exists check to avoid re-transferring them.
        """
        worker = self._worker
        # 未启用层传输：不改变请求。
        if not worker.use_layerwise_transfer:
            return None
        # 本 rank 不承担写：直接返回。
        if not worker.can_put:
            return None
        # 逐请求分配。
        for request in requests:
            # 不可保存请求跳过。
            if request.can_save is None or not request.can_save:
                continue
            # 按 hash block 大小生成块哈希。
            block_hashes = request.block_hashes

            # 按 group 收集 gva/block_id/key。
            all_group_gvas: list[np.ndarray] = []
            all_group_block_ids: list[np.ndarray] = []
            all_group_save_keys: list[str] = []
            # 先清零，未分配的 group 保持 0。
            request.partial_save_gva_per_group = [0] * worker.num_kv_cache_groups
            # 逐 KV cache group 分配。
            for group_id in range(worker.num_kv_cache_groups):
                # 优先 group 化数组，回退单组数组。
                block_ids_by_group = (
                    request.block_ids_by_group_np[group_id]
                    if (request.block_ids_by_group_np is not None and group_id < len(request.block_ids_by_group_np))
                    else request.block_ids_np
                )
                # block 表未初始化说明上游漏了分配。
                if block_ids_by_group is None:
                    raise RuntimeError(f"Block IDs are not initialized for request {request.req_id}")
                # 判断本 rank 是否负责该 group 的保存。
                save_owner = worker._is_layerwise_save_owner(group_id)
                # 不可缓存或非 owner：填全 0 gva，保留 block 表结构。
                if group_id not in worker.cacheable_group_ids or (not save_owner and not worker.layerwise_offload):
                    all_group_gvas.append(np.zeros(len(block_ids_by_group), dtype=np.int64))
                    all_group_block_ids.append(np.asarray(block_ids_by_group, dtype=np.int64))
                    continue
                # 本 group 的 block 大小可能与其他 group 不同。
                effective_block_size = worker.grouped_block_size[group_id]
                # 状态组必须存在包含最后 token 的页。
                if (
                    worker.layerwise_offload
                    and request.target_token_len > 0
                    and worker.group_uses_align_state[group_id]
                    and group_id in worker._reused_layers_by_group
                ):
                    # 最后 token 所在块。
                    endpoint_block = (request.target_token_len - 1) // effective_block_size
                    # 端点页未分配就无法保存状态。
                    if endpoint_block >= len(block_ids_by_group) or block_ids_by_group[endpoint_block] == 0:
                        raise ValueError("Recurrent cache endpoint has no allocated state page")
                # 每 key 分配的字节数（含该 group 所有层）。
                alloc_size = worker._global_group_alloc_size(group_id)
                # 按本 group 的 block 大小重算 hash。
                group_block_hashes = get_block_hashes(block_hashes, effective_block_size, worker.hash_block_size)

                # 保存起点换算成块下标。
                save_start_block = request.save_start_token // effective_block_size
                # 尾块下标，offload 下允许半块。
                partial_block_index = get_partial_block_index(
                    request.target_token_len, effective_block_size, len(group_block_hashes), worker.layerwise_offload
                )
                # 完整块终点（不含尾块）。
                save_end_block = worker._layerwise_save_full_end(request, effective_block_size, partial_block_index)
                # 非延续请求可跳过已命中前缀。
                if request.load_spec is not None and not request.load_spec.layerwise_previous_step:
                    save_start_block = request.load_spec.clamp_save_start(save_start_block, effective_block_size)
                # store 掩码决定哪些块允许写。
                group_store_mask = (
                    request.store_masks[group_id]
                    if request.store_masks is not None and group_id < len(request.store_masks)
                    else None
                )
                # 先按物理 block 表裁剪。
                end_limit = min(save_end_block, len(block_ids_by_group))
                # 非 offload 或状态组：不能超过公共 hash 覆盖范围。
                if not worker.layerwise_offload or worker.group_uses_align_state[group_id]:
                    end_limit = min(end_limit, len(group_block_hashes))
                # 应用 store 掩码得到候选块。
                candidate_blocks = _select_block_indices(save_start_block, end_limit, group_store_mask)
                # key 布局已在 worker 初始化时确定。
                assert worker.layerwise_keys is not None
                # 取全 key 构造函数，避免在循环里做属性查找。
                make_full_key = worker.layerwise_keys.make_full_key
                # 分片坐标参与 key，保证每 rank 对象独立。
                rank = worker.metadata[group_id].head_or_tp_rank
                # 公共 hash 数量，超出即私有块。
                num_hashes = len(group_block_hashes)
                # 候选块对应的池 key。
                candidate_keys = []
                # 逐候选块生成 key。
                for block_idx in candidate_blocks:
                    # 超出公共 hash：属于私有尾块，用请求级 partial key。
                    if block_idx >= num_hashes:
                        key = worker._make_layerwise_partial_key(request, group_id, block_idx, request.target_token_len)
                    # 公共块：用 hash 生成全 key。
                    else:
                        # 取块哈希。
                        block_hash = group_block_hashes[block_idx]
                        # 查缓存，避免重复做字符串化。
                        hash_str = hash_strings.get(block_hash)
                        # 首次遇到该 hash 才转换。
                        if hash_str is None:
                            hash_str = block_hash_to_str(block_hash)
                            hash_strings[block_hash] = hash_str
                        # 拼出带 group/分片坐标的全 key。
                        key = make_full_key(group_id, hash_str, rank, worker.pp_rank, worker.pcp_rank, worker.dcp_rank)
                    candidate_keys.append(key)
                # 默认没有单独的尾块 key。
                partial_key = None
                # offload 的尾块单独分配。
                if (
                    worker.layerwise_offload
                    and partial_block_index is not None
                    and partial_block_index < len(block_ids_by_group)
                ):
                    # 尾块 key 带请求 id，是请求级私有对象。
                    partial_key = worker._make_layerwise_partial_key(
                        request, group_id, partial_block_index, request.target_token_len
                    )
                # 记录本步私有页的 key，供下一步恢复。
                if worker.layerwise_offload:
                    # 取该请求该 group 的快照表。
                    pages = worker._snapshot_keys.setdefault(request.req_id, {}).setdefault(group_id, {})
                    # 公共块清掉旧快照；私有块写入新 key。
                    for block_idx, key in zip(candidate_blocks, candidate_keys):
                        # 公共块不再需要私有快照。
                        if block_idx < len(group_block_hashes):
                            pages.pop(block_idx, None)
                        # 私有块记录本步 key。
                        else:
                            pages[block_idx] = key
                    # 尾块也记入快照表。
                    if partial_key is not None:
                        assert partial_block_index is not None
                        pages[partial_block_index] = partial_key
                # 非 owner：不分配，填 0 占位。
                if not save_owner:
                    all_group_gvas.append(np.zeros(len(block_ids_by_group), dtype=np.int64))
                    all_group_block_ids.append(np.asarray(block_ids_by_group, dtype=np.int64))
                    continue
                # Skip blocks already committed in the pool. The exists check
                # is medium-agnostic on purpose: a committed block (DRAM or
                # SSD) does not need re-saving, and the load path rewarms
                # SSD blocks on read.
                # 跳过池中已提交的块；存在性检查与介质无关。
                missing_keys = worker._pool_keys_missing(candidate_keys)
                # 本步已分配过的公共 key 不再重复。
                missing_keys.difference_update(public_allocated)
                # 只保留真正需要传输的块下标。
                transfer_blocks = [
                    block_idx for block_idx, key in zip(candidate_blocks, candidate_keys) if key in missing_keys
                ]

                # batch_alloc is idempotent: allocating an existing key
                # returns its current, client-registered GVA. Every write
                # target is therefore allocated fresh within this step; no
                # cross-step GVA cache is kept.
                # 本 group 成功分配的 gva（与 transfer_blocks 同序）。
                block_gvas: list[int] = []
                # 有需要传输的块才调用 alloc。
                if transfer_blocks:
                    # 按 candidate_keys 顺序取，保证与 gvas 对齐。
                    transfer_keys = [key for key in candidate_keys if key in missing_keys]
                    # 一次批量分配所有写目标。
                    transfer_gvas = worker.m_store.batch_alloc(
                        transfer_keys, [alloc_size] * len(transfer_keys), LAYERWISE_READ_LEASE_TTL_MS
                    )
                    # 后端返回不完整：整请求失败。
                    if transfer_gvas is None or len(transfer_gvas) != len(transfer_keys):
                        return False
                    # 记录失败样本，便于定位容量/配额问题。
                    if any(gva <= 0 for gva in transfer_gvas):
                        logger.error(
                            "alloc_gvas FAIL: req=%s group=%d alloc_size=%d alloc_keys=%d gvas_sample=%s fail_count=%d",
                            request.req_id,
                            group_id,
                            alloc_size,
                            len(transfer_keys),
                            transfer_gvas[:5],
                            sum(1 for g in transfer_gvas if g <= 0),
                        )
                    # 0 means allocation failed; UINT64_MAX means a readable
                    # SSD hit. Filter both before converting GVAs to np.int64.
                    # 0 表示分配失败；UINT64_MAX 表示 SSD 命中；两者都归零。
                    block_gvas = [gva if 0 < gva < MEMCACHE_SSD_HIT_GVA else 0 for gva in transfer_gvas]
                    # 只把成功分配的公共块记账。
                    for block_idx, key, gva in zip(transfer_blocks, transfer_keys, block_gvas, strict=True):
                        # 有真实地址才算成功。
                        if gva > 0:
                            # 记录本 group 要写入的 key。
                            all_group_save_keys.append(key)
                            # 公共 key 本步不再重复分配。
                            if block_idx < len(group_block_hashes):
                                public_allocated.add(key)
                    # offload 任何失败都不能继续，否则快照断裂。
                    if worker.layerwise_offload and any(gva <= 0 for gva in transfer_gvas):
                        return False

                # 尾块 key 每步都是新的，必须单独 alloc。
                if partial_key is not None:
                    # Partial keys are request-scoped: allocate fresh each step.
                    # 为尾块单独申请一个对象。
                    allocated = worker.m_store.batch_alloc(
                        [partial_key],
                        [alloc_size],
                        LAYERWISE_READ_LEASE_TTL_MS,
                    )
                    # 返回不完整即失败。
                    if not allocated or len(allocated) != 1:
                        return False
                    # 取尾块 gva。
                    partial_gva = allocated[0]
                    # 只有真实地址才算分配成功。
                    if 0 < partial_gva < MEMCACHE_SSD_HIT_GVA:
                        all_group_save_keys.append(partial_key)
                    # 记录尾块分配失败。
                    elif partial_gva <= 0:
                        logger.error(
                            "alloc_gvas: partial allocation failed req=%s group=%d block=%d gva=%d",
                            request.req_id,
                            group_id,
                            partial_block_index,
                            partial_gva,
                        )
                    # offload 尾块分配失败同样不能继续。
                    if worker.layerwise_offload and partial_gva <= 0:
                        return False
                    # 记录尾块 gva，0 表示本步不写。
                    request.partial_save_gva_per_group[group_id] = (
                        partial_gva if 0 < partial_gva < MEMCACHE_SSD_HIT_GVA else 0
                    )

                # 打印本 group 的保存范围与分配统计。
                logger.debug(
                    "alloc_gvas: req=%s group=%d eff_bs=%d save_blocks=[%d,%d) "
                    "transfer_keys=%d committed=%d masked=%s alloc_size=%d",
                    request.req_id,
                    group_id,
                    effective_block_size,
                    save_start_block,
                    save_end_block,
                    len(transfer_blocks),
                    len(candidate_blocks) - len(transfer_blocks),
                    group_store_mask is not None,
                    alloc_size,
                )

                # Pad block_gvas to match block_ids length (fill 0 for non-transferred blocks)
                # 稀疏 gva 填回与 block_ids 等长的数组，否则逐层下标会错位。
                full_gvas = [0] * len(block_ids_by_group)
                # 只填已分配的块。
                for blk_idx, gva in zip(transfer_blocks, block_gvas):
                    # 下标必须落在 block 表内。
                    if blk_idx < len(full_gvas):
                        full_gvas[blk_idx] = gva

                # 记录本 group 的 gva 表。
                all_group_gvas.append(np.asarray(full_gvas, dtype=np.int64))
                # 同步记录 block 表，二者按 group 对齐。
                all_group_block_ids.append(np.asarray(block_ids_by_group, dtype=np.int64))

            # 有 group 数据才回写请求字段。
            if all_group_gvas:
                # 本步要保存的 key 列表。
                request.save_keys = all_group_save_keys
                # 每 group 的 gva 表。
                request.block_gvas_by_group_np = all_group_gvas
                # 每 group 的 block 表。
                request.block_ids_by_group_np = all_group_block_ids
                # 单 group 兼容字段。
                request.block_gvas_np = all_group_gvas[0]
                # gva 表与 block 表同起点，偏移为 0。
                request.gva_block_offset = 0
        return None

    # --- load path -----------------------------------------------------------

    # 读路径：先规划每个请求的 key，再批量租约并回填 gva。
    def _prepare_load_gvas(self, requests: list[ReqMeta]) -> None:
        # 未启用层传输则无需准备。
        if not self._worker.use_layerwise_transfer:
            return

        # 收集所有请求的读计划。
        plans: list[_LoadPlan] = []
        # 逐请求规划。
        for request in requests:
            # 无可用前缀则跳过。
            if request.load_spec is None or not request.load_spec.can_load:
                continue
            # 规划出各 group 的 key 与块下标。
            plan = self._plan_load_gvas_for_request(request)
            # 规划失败：记录请求失败并关闭其 load。
            if plan is None:
                self._fail_load_preparation(request)
                continue
            # 保存计划，稍后统一租约。
            plans.append((request, *plan))

        # 所有请求合并租约，返回逐请求地址。
        for (request, groups, _), addresses in zip(plans, self._lease_step_load_gvas(plans), strict=True):
            # 该请求租约失败。
            if addresses is None:
                self._fail_load_preparation(request)
                continue
            # 逐 group 回填的尾块 gva。
            partial_gvas = []
            # 逐 group 把地址写回 gva 表。
            for group, values in zip(groups, addresses, strict=True):
                # 尾块单独记录，不写入 block_indices 的其余位置。
                if group.has_partial:
                    # 其余地址按下标写入。
                    group.gvas[group.block_indices[:-1]] = values[:-1]
                    partial_gvas.append(values[-1])
                # 无尾块：整体写入。
                else:
                    # 地址与 block_indices 一一对应。
                    group.gvas[group.block_indices] = values
                    partial_gvas.append(0)
            # 有 group 数据才回写请求字段。
            if groups:
                # 按 group 顺序展平所有 key。
                request.load_keys = [key for group in groups for key in group.keys]
                # 每 group 的 gva 表。
                request.load_block_gvas_by_group_np = [group.gvas for group in groups]
                # 第一个 group 作为单组兼容字段。
                request.load_block_gvas_np = groups[0].gvas
                # 每 group 的尾块 gva。
                request.partial_load_gva_per_group = partial_gvas
                # 偏移为 0，load 表与 block 表对齐。
                request.load_gva_block_offset = 0

    # 读准备失败：记录失败请求并阻止本步继续读。
    def _fail_load_preparation(self, request: ReqMeta) -> None:
        # 记录失败请求 id。
        logger.error("Memcache load preparation failed for %s", request.req_id)
        # 上报失败，参与后续 block 失效。
        self._worker._record_failed_request(request)
        assert request.load_spec is not None
        # 置 False，后续层不再尝试读该请求。
        request.load_spec.can_load = False

    # 先批量租约公共 key，再逐请求处理私有 key 与快照回退。
    def _lease_step_load_gvas(self, plans: list[_LoadPlan]) -> Iterable[list[list[int]] | None]:
        # 用 dict 保序去重。
        public_keys: dict[str, None] = {}
        for _, _, request_keys in plans:
            public_keys.update(request_keys)

        # 公共 key -> 已租约地址。
        public_gvas: dict[str, int] = {}
        # 查询发现缺失的 key，用于触发快照回退。
        missing_keys: set[str] = set()
        # 有公共 key 才发一次批量租约。
        if public_keys:
            # 保持与地址返回的顺序一致。
            keys = list(public_keys)
            # 一次批量加租约并查询地址。
            addresses = self._lease_load_gvas(keys, missing_keys=missing_keys)
            # 只记录非 0 地址。
            if addresses is not None:
                public_gvas.update((key, gva) for key, gva in zip(keys, addresses, strict=True) if gva)

        # 逐请求解析私有 key。
        for _, groups, request_public_keys in plans:
            # 本请求需要单独租约的私有 key。
            private_keys: dict[str, None] = {}
            # 标记该请求是否已确定不可读。
            unavailable = False
            # 逐 group 检查每个 key。
            for group in groups:
                # 逐 key 判断是否需要私有租约或回退。
                for index, key in enumerate(group.keys):
                    # 非公共 key 即私有快照 key，需要单独租约。
                    if key not in request_public_keys:
                        private_keys[key] = None
                    # 公共 key 没拿到地址：尝试回退到私有快照。
                    elif key not in public_gvas:
                        # 只有查询确认缺失才回退。
                        fallback = group.snapshot_fallbacks.get(index) if key in missing_keys else None
                        # 无回退则本请求不可读。
                        if fallback is None:
                            unavailable = True
                            break
                        # 用快照 key 替换公共 key。
                        group.keys[index] = fallback
                        # 回退 key 加入私有租约。
                        private_keys[fallback] = None
                if unavailable:
                    break
            # 直接产出 None，交由上层标记失败。
            if unavailable:
                yield None
                continue

            # 本请求私有 key 的地址。
            private_gvas: dict[str, int] = {}
            # 私有 key 批量租约。
            if private_keys:
                keys = list(private_keys)
                # 私有 key 不再查询缺失集合。
                addresses = self._lease_load_gvas(keys)
                if addresses is not None:
                    private_gvas.update((key, gva) for key, gva in zip(keys, addresses, strict=True) if gva)
            # 私有 key 必须全部拿到地址。
            if len(private_gvas) != len(private_keys):
                yield None
                continue
            # 按组输出与 keys 对齐的地址表。
            yield [
                [public_gvas[key] if key in public_gvas else private_gvas[key] for key in group.keys]
                for group in groups
            ]

    # 批量加读租约并查询地址；SSD 命中会同步 rewarm。
    def _lease_load_gvas(self, keys: list[str], *, missing_keys: set[str] | None = None) -> list[int] | None:
        # 空列表直接返回，避免空 RPC。
        if not keys:
            return []
        worker = self._worker
        store = worker.m_store
        # 本步已租约的 key，避免重复 RPC。
        step_load_keys = worker._step_load_keys

        # 只对尚未租约的 key 发送请求。
        new_keys = [key for key in keys if key not in step_load_keys]
        # 本次租约未匹配、但查询可能发现已就绪的 key。
        not_ready: set[str] = set()
        # 有未租约 key 才调用批量接口。
        if new_keys:
            # 一次为所有新 key 加读租约。
            results = store.batch_add_lease(new_keys, LAYERWISE_READ_LEASE_TTL_MS)
            # 返回不完整视为整批失败。
            if results is None or len(results) != len(new_keys):
                return None

            # 0 成功；未匹配留待重查；其余只告警。
            for key, status in zip(new_keys, results, strict=True):
                # 租约成功，记入本步。
                if status == 0:
                    step_load_keys.add(key)
                # 暂时不可读，稍后看查询结果。
                elif status in (MEMCACHE_UNMATCHED_STATE, MEMCACHE_UNMATCHED_KEY):
                    not_ready.add(key)
                # 其他状态码只告警，不阻断。
                else:
                    logger.warning("load_gvas: key=%s lease failed result=%d", key, status)

        # The SDK's default Layerwise query also synchronously rewarms SSD hits.
        # 查询 key 信息，SDK 会同步 rewarm SSD 命中。
        infos = store.batch_get_key_info(keys)
        # 查询失败也要把 key 记为缺失，供回退判断。
        if infos is None or len(infos) != len(keys):
            logger.error("Memcache key-info response length mismatch")
            # 所有 key 都视为缺失。
            if missing_keys is not None:
                missing_keys.update(keys)
            return None

        # 地址缓冲，0 表示该 key 本步不可读。
        gvas = [0] * len(keys)
        # 查询时还不存在、但本轮可能刚就绪的 key。
        pending: list[tuple[int, str]] = []
        # 逐 key 解析地址。
        for index, (key, info) in enumerate(zip(keys, infos, strict=True)):
            # 对象大小，0 或 None 表示不可读。
            size = info.size() if info is not None else 0
            # 无信息或空对象：不可读。
            if info is None or size <= 0:
                # size 0 视为缺失，触发快照回退。
                if size == 0 and missing_keys is not None:
                    missing_keys.add(key)
                continue

            # 忽略 0 与 SSD 哨兵，取首个真实地址。
            gva = next((addr for addr in info.gva_list() if 0 < addr < MEMCACHE_SSD_HIT_GVA), 0)
            # 已有租约：地址可直接使用。
            if key in step_load_keys:
                gvas[index] = gva
            # 本次租约失败但查询已有地址：需要补租约。
            elif gva and key in not_ready:
                pending.append((index, key))

        # 没有待补租约的 key。
        if not pending:
            return gvas

        # A newly readable key needs a lease and a fresh address under that lease.
        # 为新变为可读的 key 补一次租约。
        results = store.batch_add_lease([key for _, key in pending], LAYERWISE_READ_LEASE_TTL_MS)
        # 补租约失败：保留已拿到的地址，部分可读。
        if results is None or len(results) != len(pending):
            return gvas

        # 补租约成功的 (下标, key)。
        acquired: list[tuple[int, str]] = []
        # 逐 pending 应用补租约结果。
        for (index, key), status in zip(pending, results, strict=True):
            # 补租约成功。
            if status == 0:
                step_load_keys.add(key)
                # 记录，稍后重新取址。
                acquired.append((index, key))
            else:
                logger.warning("load_gvas: key=%s lease failed after query result=%d", key, status)

        # 重新查询，确保拿到该租约下的地址。
        if acquired:
            # 只查询补租约成功的 key。
            infos = store.batch_get_key_info([key for _, key in acquired])
            # 返回完整才逐项更新。
            if infos is not None and len(infos) == len(acquired):
                # 逐 key 更新地址。
                for (index, _), info in zip(acquired, infos, strict=True):
                    # 有信息且有大小才更新。
                    if info is not None and info.size() > 0:
                        # 取该租约下的真实地址。
                        gvas[index] = next((addr for addr in info.gva_list() if 0 < addr < MEMCACHE_SSD_HIT_GVA), 0)
        return gvas

    # 为单请求规划各 group 的读 key 与块下标，不接触后端。
    def _plan_load_gvas_for_request(self, request: ReqMeta) -> tuple[list[_LoadGroup], dict[str, None]] | None:
        worker = self._worker
        # 调用方保证已经判断可加载。
        assert request.load_spec is not None
        # 默认使用池内可见的缓存 token 数。
        cached_tokens = request.load_spec.kvpool_cached_tokens
        # 非 eagle 与调度命中口径一致。
        if not getattr(worker, "use_eagle", False):
            cached_tokens = request.load_spec.pool_hit_tokens
        # 全命中但尾块要重算：只记录日志，不跳过尾块。
        if (
            getattr(worker, "use_eagle", False)
            and request.load_spec.kvpool_cached_tokens == request.target_token_len - 1
        ):
            # Full-hit path: the trailing block is recomputed and will be
            # re-stored by the normal save path, so never skip it here.
            logger.debug(
                "Reqid: %s full-hit tail recompute path, tail block will be re-stored",
                request.req_id,
            )
        # 请求的块哈希序列。
        block_hashes = request.block_hashes
        # 可达块掩码，供后续选块。
        request.load_masks = worker._compute_reachable_load_masks(request, cached_tokens)

        # 本请求各 group 的读计划。
        groups: list[_LoadGroup] = []
        # 本请求涉及的公共 key 集合。
        public_keys: dict[str, None] = {}
        # offload 延续请求需要恢复上一步快照。
        restore_previous_step = worker.layerwise_offload and request.load_spec.layerwise_previous_step
        # 逐 group 规划，保持 group 下标对齐。
        for group_id in range(worker.num_kv_cache_groups):
            # 不可缓存组：占位空计划。
            if group_id not in worker.cacheable_group_ids:
                groups.append(_LoadGroup(np.zeros(0, dtype=np.int64), [], [], False, {}))
                continue
            # 本组 block 大小。
            group_block_size = worker.grouped_block_size[group_id]
            effective_block_size = group_block_size

            # 按本组 block 大小重算 hash。
            group_block_hashes = get_block_hashes(block_hashes, effective_block_size, worker.hash_block_size)
            # offload 从 0 开始以便快照覆盖；普通路径从 vLLM 已覆盖处开始。
            load_start_block = (
                0 if worker.layerwise_offload else request.load_spec.vllm_cached_tokens // effective_block_size
            )
            # 已缓存的完整块数。
            cached_full_blocks = cached_tokens // effective_block_size
            # 实际可读的完整块数不超过 hash 数量。
            full_blocks = min(cached_full_blocks, len(group_block_hashes))
            # 延续请求的 key 解析函数。
            get_saved_key = None
            # 尾块下标。
            partial_block_index = None
            # 延续请求：用上一步保存的快照解析 key。
            if restore_previous_step:
                # 取本 group 的快照解析器。
                snapshot = worker._get_layerwise_load_snapshot(request, group_id, cached_tokens, group_block_hashes)
                # 取不到快照：该 group 空计划。
                if snapshot is None:
                    groups.append(_LoadGroup(np.zeros(0, dtype=np.int64), [], [], False, {}))
                    continue
                # 快照给出可读完整块数与 key 解析函数。
                full_blocks, get_saved_key = snapshot
                # 尾块下标由快照恢复决定。
                partial_block_index = worker._resolve_layerwise_load_partial(cached_tokens, effective_block_size)

            # 优先 group 化数组，回退单组。
            block_ids_by_group = (
                request.block_ids_by_group_np[group_id]
                if (request.block_ids_by_group_np is not None and group_id < len(request.block_ids_by_group_np))
                else request.block_ids_np
            )
            # 状态组必须存在包含最后 token 的页。
            if (
                worker.layerwise_offload
                and cached_tokens > 0
                and worker.group_uses_align_state[group_id]
                and group_id in worker._reused_layers_by_group
            ):
                # 最后 token 所在块。
                endpoint_block = (cached_tokens - 1) // effective_block_size
                # 端点页未分配就无法恢复状态。
                if (
                    block_ids_by_group is None
                    or endpoint_block >= len(block_ids_by_group)
                    or block_ids_by_group[endpoint_block] == 0
                ):
                    raise ValueError("Recurrent cache endpoint has no allocated state page")
            # 无物理 block 表：有快照就无法回退，直接失败。
            if block_ids_by_group is None:
                # 延续请求必须能解析 key。
                if get_saved_key is not None:
                    return None
                # 非延续请求：占位空计划。
                groups.append(_LoadGroup(np.zeros(0, dtype=np.int64), [], [], False, {}))
                continue
            # 本 group 分配的 block 数。
            full_len = len(block_ids_by_group)

            # 尾块必须落在可读区间内。
            if partial_block_index is not None and (
                partial_block_index < load_start_block or partial_block_index >= full_len
            ):
                return None

            # 没有可读块：占位空计划。
            if load_start_block >= full_blocks and partial_block_index is None:
                groups.append(_LoadGroup(np.zeros(full_len, dtype=np.int64), [], [], False, {}))
                continue

            # 本 group 的可达读掩码。
            group_load_mask = (
                request.load_masks[group_id]
                if request.load_masks is not None and group_id < len(request.load_masks)
                else None
            )
            # 应用掩码并去掉尾块（尾块单独追加）。
            block_indices = [
                block_idx
                for block_idx in _select_block_indices(load_start_block, full_blocks, group_load_mask)
                if block_idx != partial_block_index
            ]
            # 选块超出已分配范围。
            if any(block_idx >= full_len for block_idx in block_indices):
                logger.error(
                    "Memcache load range exceeds allocated blocks: req=%s group=%d "
                    "load_blocks=[%d,%d) allocated_blocks=%d",
                    request.req_id,
                    group_id,
                    load_start_block,
                    full_blocks,
                    full_len,
                )
                return None

            # 与 block_indices 一一对应的 key。
            keys: list[str] = []
            # 公共 key 下标 -> 私有快照 key。
            snapshot_fallbacks: dict[int, str] = {}
            # 延续请求的私有快照表。
            private_snapshot = (
                worker._snapshot_keys.get(request.req_id, {}).get(group_id, {}) if restore_previous_step else {}
            )
            # 尾块追加到末尾，与 has_partial 对应。
            if partial_block_index is not None:
                block_indices.append(partial_block_index)
            # 逐块解析池 key。
            for block_idx in block_indices:
                # 延续请求：由快照函数给出 key 与是否公共。
                if get_saved_key is not None:
                    # 解析该块的 key。
                    saved_key = get_saved_key(block_idx)
                    # 该块无可用 key，整请求失败。
                    if saved_key is None:
                        return None
                    # 拆出 key 与公共标记。
                    key, is_public = saved_key
                # 普通路径：按 hash 生成公共 key。
                else:
                    # 块哈希转字符串。
                    block_hash = block_hash_to_str(group_block_hashes[block_idx])
                    # 拼出全 key。
                    key = worker._make_layerwise_full_key(group_id, block_hash)
                    # 普通块都是公共对象。
                    is_public = True
                # 公共 key 参与批量租约；若同时存在私有快照则登记回退。
                if is_public:
                    # 加入公共 key 集合。
                    public_keys[key] = None
                    # 该公共块若同时存在私有快照，登记为回退候选。
                    if block_idx in private_snapshot:
                        # 用当前 keys 长度作为回退下标。
                        snapshot_fallbacks[len(keys)] = private_snapshot[block_idx]
                # 记录该块的池 key。
                keys.append(key)
            # 记录本 group 的读计划。
            groups.append(
                _LoadGroup(
                    np.zeros(full_len, dtype=np.int64),
                    block_indices,
                    keys,
                    partial_block_index is not None,
                    snapshot_fallbacks,
                )
            )
        # 返回逐 group 计划与公共 key 集合。
        return groups, public_keys
