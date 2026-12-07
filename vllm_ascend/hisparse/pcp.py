# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Separate PCP query rows from rank-major HiSparse KV writes.

C8 PCP prefill and request-sharded decode, including full graphs.
Core retains residency scheduling, DMA and the Host write completion fence.
"""

# =============================================================================
# 【源码阅读导读】HiSparse PCP 适配
#
# 文件职责：
#   在 PCP（Prefill Context Parallel）下准备查询元数据、写请求和
#   mirror staging，适配 PCPHiSparseConnector。
#
# 在整体链路中的位置：
#   HiSparse + PCP 的 prefill 路径使用。
#
# 阅读顺序 / 关键类：
#   1. prepare_pcp_query_metadata/states；
#   2. get_pcp_write_request_ids；
#   3. PCPHiSparseConnector；
#   4. adapt_pcp_hisparse_connector。
#
# 关键概念：
#   - PCP：按 context 维切分 prefill；
#   - write mask：哪些 rank 负责写；
#   - staging：跨 rank 的 mirror 缓冲。
#
# 注意：
#   - PCP rank 的写完成需要全局同步。
# =============================================================================

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec
else:
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager, HiSparseResidentManager


# 把本 rank 的请求状态写入固定地址缓冲：先整表填 -1，再覆盖本地部分，
# 使 graph capture 与真实 step 共用同一地址，避免因地址变化重新捕获。
def prepare_pcp_query_metadata(metadata, states, local_states, world_size):
    """Keep graph inputs at fixed addresses across capture and real steps."""
    # 用 -1 填满，未被本 batch 覆盖的行天然成为 padding 行。
    states.fill_(-1)
    states[: local_states.numel()].copy_(local_states)
    # 写 token 数按 world_size 放大：gathered 行包含所有 PCP rank 的请求。
    count = metadata.num_input_tokens * world_size
    # Keep the fixed backing address, but expose only this batch's request rows.
    # 只暴露本 batch 的请求行视图，底层仍是捕获时那块固定地址的缓冲。
    metadata.hisparse_request_state_indices = states[: local_states.numel()]
    metadata.hisparse_num_write_tokens = count
    # Gathered slots already mark padding with -1; scatter needs no row counter.
    # 已用 -1 标记 padding，scatter 不再需要额外的有效行计数。
    metadata.hisparse_num_valid_write_rows = None


# 由 gather 索引反推每行属于哪个请求：bucketize 到 query_start_loc 得到请求号，
# 再用 write_mask 把不负责写的行置 -1，供后续 scatter 跳过。
def get_pcp_write_request_ids(global_batch, gather_indices, write_mask):
    rows = torch.bucketize(gather_indices.contiguous(), global_batch.query_start_loc[1:].contiguous(), right=True).to(
        torch.int32
    )
    # 非本 rank 负责的写行请求号置 -1，避免误写到别的请求。
    rows.masked_fill_(~write_mask, -1)
    return rows


# 在 leader 预取 follower 之前，把同一份请求状态表绑定到组内每个 follower runtime。
def prepare_pcp_query_states(cache, metadata):
    """Bind local query states before the leader prefetches its followers."""
    states = getattr(metadata, "hisparse_request_state_indices", None)
    if states is not None:
        # 组内共享同一份 states；是否要 Host 镜像由全局 prefill 或 eager 镜像决定。
        for member in cache.index_group_caches:
            member.runtime.request_state_indices = states
            member.host_mirror_required = metadata.pcp_has_global_prefill or member.runtime.eager_host_mirror


# 计算本次写目标：gathered 行含 padding，不能用 Core 的 decode 行数上限截断。
def hisparse_write_target(cache, metadata, num_input_rows, num_slot_rows):
    """Gathered writes include padding and must not use Core's decode row cap."""
    count = getattr(metadata, "hisparse_num_write_tokens", None)
    # 未设置 gathered 写 token 数时，退回 Core 的默认实现。
    if count is None:
        return cache.write_target(num_input_rows, num_slot_rows)
    assert cache.view is not None and cache.slot_mapping is not None
    # 三个上限取最小：输入行、slot 行与 gathered 写 token 数。
    count = min(num_input_rows, num_slot_rows, count)
    return cache.view.cache, cache.slot_mapping[:count], count


# 在 graph capture 前按“全局 token 数 + lookahead 槽位”扩容 pinned staging，
# 保证 gathered 行镜像所需容量在捕获期就已确定。
def prepare_pcp_mirror_staging(worker):
    """Size pinned Host slot staging for gathered rows before graph capture."""
    config = worker.vllm_config
    # 容量 = 单步最大 token × PCP 并行度，再加 lookahead 的投机槽位。
    capacity = (
        config.scheduler_config.max_num_batched_tokens * config.parallel_config.prefill_context_parallel_size
        + config.scheduler_config.max_num_seqs * (config.num_lookahead_tokens + 1)
    )
    staging = worker._slot_mapping_staging
    # 仅当现有 staging 不够大才重建，避免每步重复分配 pinned 内存。
    if staging is not None and staging.slots.numel() < capacity:
        staging.slots = torch.empty(capacity, dtype=staging.slots.dtype, pin_memory=True)


# PCP 版连接器：调度生命周期仍走 ActiveKVConnector（保持 Core 语义），
# 但把每个 cache 的 slot/block table 重绑到 gathered/本地视图，
# 从而让 query 用规范行、KV 写用 rank-major 行。
class PCPHiSparseConnector(ActiveKVConnector):
    """Use canonical requests for Core and gathered slots for Resident/Host DMA."""

    def __init__(self, connector, manager, block_tables, host_group_id, *, hisparse_worker):
        # 直接继承内层连接器全部状态，再叠加 PCP 专属字段。
        self.__dict__.update(connector.__dict__)
        # worker 与 PCP manager 引用；host_group_id 指向唯一的 host-resident 组。
        self._hisparse_worker = hisparse_worker
        self._pcp_manager = manager
        # 每步收集的 (cache, metadata) 与本次写请求映射，供 load/mirror 阶段复用。
        self._pcp_group_metadata = []
        self._pcp_write_request_ids = None
        self._global_block_tables = block_tables
        groups = hisparse_worker.kv_cache_config.kv_cache_groups
        # 区分 resident 与 hot 组；hot 组按 layer 展开，使下标与 cache_handles 对齐。
        if vllm_version_is("0.34.0"):
            resident_groups = [
                i for i, group in enumerate(groups) if isinstance(group.kv_cache_spec, HiSparseResidentSpec)
            ]
            hot_groups = [
                i
                for i, group in enumerate(groups)
                if isinstance(group.kv_cache_spec, HiSparseHotSpec)
                for _ in group.layer_names
            ]
        else:
            resident_groups = [
                i for i, group in enumerate(groups) if issubclass(group.manager_cls, HiSparseResidentManager)
            ]
            hot_groups = [
                i
                for i, group in enumerate(groups)
                if issubclass(group.manager_cls, HiSparseHotManager)
                for _ in group.layer_names
            ]
        # 为每个 cache 记录 (cache, resident 组 id, hot 组 id) 三元组，供后续重绑。
        self._pcp_bindings = []
        for cache, hot_group in zip(hisparse_worker.cache_handles, hot_groups, strict=True):
            self._pcp_bindings.append((cache, resident_groups[cache.runtime.resident_source_index], hot_group))
        self._pcp_host_group_id = host_group_id
        # Bind before graph capture, which bypasses connector.pre_forward.
        # 必须早于 graph capture 完成绑定，因为 capture 期间不会走 pre_forward。
        slots = manager._gathered_kv_slot_mappings
        # gathered 槽位与本地 block table 由 PCP manager 在 capture 前准备好。
        tables = manager._local_block_tables
        assert slots is not None and tables is not None
        for cache, group_id, hot_group_id in self._pcp_bindings:
            self._bind_cache_layout(cache, group_id, hot_group_id, slots, tables)

    def _bind_cache_layout(self, cache, group_id, hot_group_id, slots, tables):
        # slot 用本组 gathered 槽位，mirror 统一用 host 组的 gathered 槽位。
        cache.slot_mapping = slots[group_id]
        cache.mirror_slot_mapping = slots[self._pcp_host_group_id]
        # Resident keeps its persistent state table; Source/Hot use query rows.
        # Resident 保留持久状态表；Source/Hot 则使用 query 行对应的本地表。
        cache.source_block_table = tables[self._pcp_host_group_id]
        cache.runtime.hot_block_table = tables[hot_group_id]

    def prepare_draft_prefill(self):
        # prefill 阶段为 draft 层重新绑定 gathered 布局，覆盖 capture 后的布局变化。
        slots = self._pcp_manager._gathered_kv_slot_mappings
        tables = self._pcp_manager._local_block_tables
        for cache, group_id, hot_group_id in self._pcp_bindings:
            # 只有 draft 层需要重绑，target 层沿用 __init__ 时的布局。
            if cache.draft_layer:
                self._bind_cache_layout(cache, group_id, hot_group_id, slots, tables)

    def prepare_draft_decode(self):
        """Later draft steps are replicated; use global rows without KV gather."""
        # decode 阶段后续 draft step 是复制的，改用全局行，不做 KV gather。
        states = self._hisparse_worker.request_state_indices
        block_tables = self._global_block_tables
        for cache, group_id, hot_group_id in self._pcp_bindings:
            if cache.draft_layer:
                # 绑定全局 block table 的槽位/表，并把请求状态表切回 worker 版本。
                self._bind_cache_layout(
                    cache, group_id, hot_group_id, block_tables.slot_mappings, block_tables.input_block_tables
                )
                cache.runtime.request_state_indices = states

    def _build_load_kwargs(self, scheduler_output, input_batch, attn_metadata):
        # 构造 Core 的 load kwargs，同时记录本步 PCP 写映射与逐层 metadata。
        self._pcp_group_metadata = []
        self._pcp_write_request_ids = None
        # 无 input_batch（如 no_forward）时没有 PCP 行，直接走 Core。
        if input_batch is None:
            return super()._build_load_kwargs(scheduler_output, input_batch, attn_metadata)
        # capture 期 attn_metadata 可能只存在于 forward context，这里补取。
        if attn_metadata is None and is_forward_context_available():
            attn_metadata = get_forward_context().attn_metadata
        manager = self._pcp_manager
        global_batch = manager.global_batch
        write_request_ids = None
        # decode 分片或存在全局 prefill 时，需要按 gathered 行反推写请求。
        if manager.is_decode_sharded or global_batch.is_prefilling_np.any():
            write_request_ids = get_pcp_write_request_ids(
                global_batch, manager._padded_gather_idx, manager._gathered_kv_write_mask
            )
        # 写 token 数：有映射用映射长度，否则取 padding 后的 token 数。
        count = write_request_ids.numel() if write_request_ids is not None else input_batch.num_tokens_after_padding
        self._pcp_write_request_ids = write_request_ids
        metadata_by_layer = attn_metadata or {}
        # 收集有 attn metadata 的层 leader，后续绑定 query states 与 mirror。
        self._pcp_group_metadata = [
            (cache, metadata)
            for name, cache in self._hisparse_worker._group_leaders
            if (metadata := metadata_by_layer.get(name)) is not None
        ]
        # Keep Core's lifecycle canonical and snapshot all gathered slots.
        # 生命周期仍交给 Core：用 global_batch 保持规范语义，再覆盖 num_tokens。
        load_kwargs = super()._build_load_kwargs(scheduler_output, global_batch, attn_metadata)
        load_kwargs["num_tokens"] = count
        return load_kwargs

    def _start_load_kv(self):
        # Empty kwargs mark a no_forward step without a batch. Run Core's lifecycle and skip PCP query binding.
        # 用 kwargs 是否为空判断本步是否真的 forward；空则只跑 Core 生命周期。
        runs_forward = bool(self._pending_load_kwargs)
        super()._start_load_kv()
        if not runs_forward:
            # 没有 forward 的步骤不需要绑定 query 状态。
            return
        self.prepare_draft_prefill()
        # FULL replay also needs the resolver bound to local query states.
        # 全量重放同样需要把每个组的 query 状态绑到本地视图。
        for cache, metadata in self._pcp_group_metadata:
            prepare_pcp_query_states(cache, metadata)

    def prepare_host_mirror(self):
        # 把 gathered 写 token 数、请求映射与 mirror 需求下发给每个 follower cache。
        for leader, metadata in self._pcp_group_metadata:
            for cache in leader.index_group_caches:
                cache.num_actual_tokens = metadata.hisparse_num_write_tokens
                # 无 PCP 写映射时回退到 metadata 自带的逐 token 请求号。
                cache.req_id_per_token = (
                    metadata.req_id_per_token if self._pcp_write_request_ids is None else self._pcp_write_request_ids
                )
                # mirror 只在全局 prefill 或 runtime 要求 eager 镜像时执行。
                cache.host_mirror_required = metadata.pcp_has_global_prefill or cache.runtime.eager_host_mirror

    def finish_forward(self):
        # 非 disabled 时先准备 mirror 元数据，再把收尾交还 Core。
        if not self._disabled:
            self.prepare_host_mirror()
        return super().finish_forward()


# 把当前 runner 的连接器包装成 PCP 版：要求恰好是 ActiveKVConnector + HiSparse，
# 否则抛错；包装前先扩容 staging，避免 capture 后再分配 pinned 内存。
def adapt_pcp_hisparse_connector(runner):
    connector = runner.kv_connector
    # 没有 PCP manager 说明不是 PCP 路径，原样返回。
    if runner.pcp_manager is None:
        return connector

    from vllm_ascend.hisparse.connector import HiSparseConnector

    # Taking over ActiveKVConnector state must not discard a subclass's lifecycle.
    # 只接受精确的 ActiveKVConnector，子类会丢失自身生命周期，因此直接拒绝。
    if type(connector) is not ActiveKVConnector:
        raise ValueError(f"HiSparse PCP requires ActiveKVConnector, got {type(connector).__name__}.")
    inner = connector.kv_connector
    # 内层可能是 HiSparseConnector 或 AscendMultiConnector，后者需取出 HiSparse 子连接器。
    if type(inner) is HiSparseConnector:
        source = inner
    else:
        from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector

        if type(inner) is not AscendMultiConnector:
            raise ValueError(f"Unsupported HiSparse PCP connector: {type(inner).__name__}.")
        source = inner.get_hisparse_child()
    worker = source.connector_worker
    # 先按全局 batch 容量扩容 staging，再构造适配器。
    prepare_pcp_mirror_staging(worker)
    # Core disables shared Host pools under PCP (vllm/v1/hisparse/runtime.py:300)
    # and selects exactly one host-resident group (vllm/v1/hisparse/layout.py:317).
    # 因此这里可以安全解包出唯一的 host-resident 组 id。
    (host_group_id,) = runner.kv_cache_config.host_group_ids
    adapted = PCPHiSparseConnector(
        connector, runner.pcp_manager, runner.block_tables, host_group_id, hisparse_worker=worker
    )
    # 同步给 speculator，draft 阶段才能复用同一套 PCP 布局。
    if runner.speculator is not None:
        runner.speculator.hisparse_pcp_connector = adapted
    return adapted
