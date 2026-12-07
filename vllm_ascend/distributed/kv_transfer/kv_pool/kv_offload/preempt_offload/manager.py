# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side manager for preempt offloading."""

# =============================================================================
# 【源码阅读导读】抢占式 Offload 的调度器侧管理器（CPU 块池 + 状态机）
#
# 文件职责：
#   在调度器进程内维护一份“CPU 侧的 KV 块池”（用上游 KVCacheCoordinator/BlockPool
#   构造，但块全部位于 host），并围绕 PreemptedRequestState 驱动完整生命周期：
#   抢占时选块 -> 分配 CPU 块 -> 生成 store 事件；恢复时生成 load 事件；
#   收到 worker 的完成上报后置 ready / 回收块。
#
# 在整体链路中的位置：
#   update_state_before_preempt(抢占)
#     -> _create_preempt_state（挑 GPU 块、命中或新分配 CPU 块、ready=False）
#     -> build_connector_meta（打包 store_event / load_event 下发给 worker）
#     -> update_connector_output（累计 world_size 个 worker 的完成计数 -> ready=True）
#     -> request_finished（ready 时立即释放；否则挂 finished 延迟释放）
#   本文档与 worker.py 严格镜像：块编号、group 数、Mamba/滑窗规则必须双方一致。
#
# 阅读顺序 / 关键类：
#   1. __init__ / _derive_cpu_config   —— 从 GPU 配置推导 CPU 块数与块大小
#   2. _create_preempt_state           —— 核心：决定“保存哪些块、写到哪些 CPU 块”
#   3. _prepare_preempt_load_after_alloc —— 恢复时把 token 区间映射成块对
#   4. build_connector_meta            —— 事件编号与下发
#   5. update_connector_output / _process_preempt_store_event —— quorum 与 hash 表插桩
#   6. request_finished / _cleanup_*   —— 释放路径（含延迟释放）
#
# 关键概念：
#   - group：一个 KV cache group（普通 attention / 滑窗 / Mamba / circular），各自独立块号空间；
#   - touch()：引用计数 +1，防止在用块被 LRU 淘汰；
#   - cached_block_hash_to_block：CPU 池的 hash -> 块映射，实现跨请求共享；
#   - _pending_hash_blocks：同一步内多个被抢占请求共用的“尚未落盘”的 hash 块；
#   - circular cache（环形/KDA 式缓存）：整个请求只占一个私有块，恢复只回填 slot 0；
#   - quorum：store 事件必须由全部 world_size 个 worker 报告后才算完成。
#
# 注意：
#   - Mamba 组只保存最后 1+num_spec_tokens 个块；滑窗组需要左侧补 0 对齐；
#   - 块不足时选择“放弃本次 offload”并打 warning，而不是部分写入；
#   - `_align_group_block_ids` 用 0 表示“无块”，后续所有映射都要跳过 0。
# =============================================================================

import contextlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    KVCacheCoordinator,
    get_kv_cache_coordinator,
)
from vllm.v1.core.kv_cache_utils import resolve_dcp_kv_block_size, resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput

from vllm_ascend.core.kv_cache_compat import (
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_interface import is_circular_kv_cache_spec
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.metadata import (
    MambaConvLoadMeta,
    PreemptOffloadMetadata,
    PreemptOffloadWorkerMetadata,
)
from vllm_ascend.utils import get_kv_cache_tensor_layers, vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


# 【类】TransferMeta：一批搬运的块对，两个列表按位置一一对应（GPU 块 -> CPU 块）。
@dataclass
class TransferMeta:
    # gpu_block_ids 与 cpu_block_ids 长度相等，索引相同即为同一个块对。
    gpu_block_ids: list[int]
    cpu_block_ids: list[int]


# 【类】PreemptedRequestState：一个被抢占请求在 CPU 池中的完整生命周期快照。
# 创建时只填块映射与 store 计划（ready=False）；worker 全部上报后 ready=True；
# 恢复时补 load 映射；请求结束或 load 完成后由 cleanup 释放 CPU 块。
@dataclass
class PreemptedRequestState:
    # 请求标识、各 group 的 CPU 块号（0 表示该 group 此位置无块），
    # num_computed_tokens 是抢占瞬间已计算的 token 数（恢复上界）。
    req_id: str
    cpu_block_ids: tuple[list[int], ...]
    num_computed_tokens: int
    # 抢占时的保存计划，以及随后分配到的 store 事件号（None 表示尚未下发）。
    store_transfer_meta: TransferMeta
    store_event: int | None = None
    # 恢复计划：load 事件号、块对、Mamba Conv 修正列表，以及从哪个 token 开始恢复。
    load_event: int | None = None
    load_transfer_meta: TransferMeta | None = None
    load_mamba_conv_meta: list[MambaConvLoadMeta] | None = None
    load_start_tokens: int = 0
    # ready 表示 store 已完成、CPU 数据可读；finished 表示请求已结束但仍在等 store。
    ready: bool = False
    finished: bool = False


# 【类】PreemptOffloadScheduler：调度器侧的 CPU 块池管理者与抢占请求状态机。
# 它用上游 KVCacheCoordinator/BlockPool 在 host 上搭一套同构块池，通过 hash 复用
# 与 touch 引用计数管理块；worker 只按本类下发的事件执行拷贝，不参与决策。
class PreemptOffloadScheduler:
    """Preserve preempted requests' KV blocks in CPU memory.

    When offload prefix caching is enabled, full hashed blocks share CPU
    blocks. Otherwise every offloaded block is private to its request.
    """

    # 由 GPU 的 KV 配置推导出 CPU 池配置并建好块池；块数、group 语义必须与 worker 一致。
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig | None",
        cpu_capacity_bytes: int | None,
        enable_offload_prefix_caching: bool = True,
        offload_host_memory_ratio: float = 1,
    ):
        assert kv_cache_config is not None
        # 基础配置：vllm_config 是上游配置句柄；前缀缓存开关决定块能否跨请求共享，
        # num_spec_tokens 记录投机 token 数，用于 Mamba 尾部块与 Conv 偏移计算。
        self.vllm_config = vllm_config
        self.enable_offload_prefix_caching = enable_offload_prefix_caching
        self.num_spec_tokens = (
            vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        )
        # CPU 池配置与块数：只保留带 layer 的张量，容量公式与 worker.register_kv_caches 相同。
        self.cpu_kv_cache_config = self._derive_cpu_config(
            kv_cache_config,
            cpu_capacity_bytes,
            offload_host_memory_ratio,
        )
        self.num_cpu_blocks = self.cpu_kv_cache_config.num_blocks
        # group 语义缓存：滑窗组需左侧补 0，Mamba 组只存尾部，部分 Mamba 组还要修 Conv。
        self._group_is_sliding_window = self._get_group_is_sliding_window(kv_cache_config)
        self._group_is_mamba = self._get_group_is_mamba(kv_cache_config)
        self._group_has_mamba_conv = self._get_group_has_mamba_conv(kv_cache_config)
        # 是否向外部发出 KV cache 事件；由 kv_events_config 决定，CPU 池事件经 take_events 透传。
        self.enable_kv_cache_events = (
            vllm_config.kv_events_config is not None and vllm_config.kv_events_config.enable_kv_cache_events
        )

        logger.info(
            "PreemptOffloadScheduler: allocating %d CPU blocks (%.2f GB) for preempt offload, prefix caching=%s",
            self.num_cpu_blocks,
            sum(t.size for t in self.cpu_kv_cache_config.kv_cache_tensors) / (1024**3),
            self.enable_offload_prefix_caching,
        )

        # DCP 会切分每个 rank 的 KV 跨度，块大小计算需要它；
        # PCP 只扩展 worker 数、不放大本地 token 跨度，因此固定传 1。
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.dcp_world_size = dcp_world_size
        scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        # 用 CPU 配置建一个同构 coordinator/BlockPool，只借用其块管理与 hash 索引能力。
        self.cpu_coordinator: KVCacheCoordinator = get_kv_cache_coordinator(
            kv_cache_config=self.cpu_kv_cache_config,
            max_model_len=vllm_config.model_config.max_model_len,
            max_in_flight_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            **(
                {"use_eagle": False}
                if vllm_version_is("0.34.0")
                else {"num_hash_lookahead_tokens": vllm_config.num_hash_lookahead_tokens}
            ),
            enable_caching=self.enable_offload_prefix_caching,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            # PCP expands the workers, not each worker's local KV token span.
            # 中文：PCP 扩展的是 worker 数量，而不是单个 worker 的本地 KV token 跨度，
            # 因此这里把 pcp_world_size 固定为 1，由 block 划分承担副本语义。
            pcp_world_size=1,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
        )
        # CPU 侧块池由 coordinator 持有；GPU 侧块池稍后由 scheduler 注入，用于读 hash/引用。
        self.cpu_block_pool: BlockPool = self.cpu_coordinator.block_pool
        self._gpu_block_pool: BlockPool | None = None

        # 四个索引：请求状态、store 事件->请求、store 事件->块对、load 事件->请求。
        self._preempted_req_states: dict[str, PreemptedRequestState] = {}
        self._preempt_store_event_to_reqs: dict[int, list[str]] = {}
        self._preempt_store_event_to_blocks: dict[int, TransferMeta] = {}
        self._preempt_load_event_to_reqs: dict[int, list[str]] = {}

        # build_connector_meta() 之前创建的 hash 块：同一调度步被抢占的请求可共享，
        # 但此时尚未落盘，等到 store 完成才真正插入 hash 表。
        # Hash blocks created before build_connector_meta() are shared by all
        # requests preempted in the same scheduling step.
        self._pending_hash_blocks: dict[BlockHashWithGroupId, KVCacheBlock] = {}

        # 事件号自增计数器（store/load 独立编号），以及 store quorum 的期望 worker 数
        # 与每个未完成 store 事件的已上报计数。
        self._load_event_counter = 0
        self._store_event_counter = 0
        self._expected_worker_count = vllm_config.parallel_config.world_size
        self._store_event_pending_counts: dict[int, int] = {}

    # 逐 group 标记是否含滑窗层：混合类型 group 只要任一 spec 是滑窗就算。
    @staticmethod
    def _get_group_is_sliding_window(kv_cache_config: "KVCacheConfig") -> list[bool]:
        group_is_sliding_window: list[bool] = []
        for group in kv_cache_config.kv_cache_groups:
            # 统一 spec 包装时遍历内部 specs；否则布局本身就是单个 spec。
            if isinstance(get_group_layout(group), UniformTypeKVCacheSpecs):
                group_is_sliding_window.append(
                    any(isinstance(spec, SlidingWindowSpec) for spec in get_group_layout(group).kv_cache_specs.values())
                )
            else:
                group_is_sliding_window.append(isinstance(get_group_layout(group), SlidingWindowSpec))
        return group_is_sliding_window

    # 逐 group 标记是否含 Mamba 层；判断方式与滑窗一致。
    @staticmethod
    def _get_group_is_mamba(kv_cache_config: "KVCacheConfig") -> list[bool]:
        group_is_mamba: list[bool] = []
        for group in kv_cache_config.kv_cache_groups:
            if isinstance(get_group_layout(group), UniformTypeKVCacheSpecs):
                group_is_mamba.append(
                    any(isinstance(spec, MambaSpec) for spec in get_group_layout(group).kv_cache_specs.values())
                )
            else:
                group_is_mamba.append(isinstance(get_group_layout(group), MambaSpec))
        return group_is_mamba

    # 逐 group 标记是否含需要 Conv 修正的 Mamba 后端（Mamba1/2、SHORT_CONV、GDN）。
    @staticmethod
    def _get_group_has_mamba_conv(kv_cache_config: "KVCacheConfig") -> list[bool]:
        conv_backends = {
            MambaAttentionBackendEnum.MAMBA1,
            MambaAttentionBackendEnum.MAMBA2,
            MambaAttentionBackendEnum.SHORT_CONV,
            MambaAttentionBackendEnum.GDN_ATTN,
        }
        group_has_mamba_conv: list[bool] = []
        for group in kv_cache_config.kv_cache_groups:
            # 把 group 布局展开成 spec 序列，统一处理单 spec 与混合 spec 两种形态。
            specs = (
                get_group_layout(group).kv_cache_specs.values()
                if isinstance(get_group_layout(group), UniformTypeKVCacheSpecs)
                else (get_group_layout(group),)
            )
            group_has_mamba_conv.append(
                any(isinstance(spec, MambaSpec) and spec.mamba_type in conv_backends for spec in specs)
            )
        return group_has_mamba_conv

    # 由 GPU 的 KVCacheConfig 派生 CPU 池配置：只保留带 layer 的张量，容量公式与 worker 相同。
    @staticmethod
    def _derive_cpu_config(
        gpu_config: "KVCacheConfig",
        cpu_capacity_bytes: int | None,
        offload_host_memory_ratio: float = 1,
    ) -> "KVCacheConfig":
        from vllm.v1.kv_cache_interface import KVCacheConfig as KVCacheConfigCls
        from vllm.v1.kv_cache_interface import KVCacheTensor

        assert gpu_config.kv_cache_tensors
        gpu_kv_cache_tensors = []
        for t in gpu_config.kv_cache_tensors:
            if get_kv_cache_tensor_layers(t):
                gpu_kv_cache_tensors.append(t)
        gpu_total_bytes = sum(t.size for t in gpu_kv_cache_tensors)
        num_gpu_blocks = gpu_config.num_blocks
        # 两种容量口径：倍率推导，或按总字节数等比换算块数（至少 1 块）。
        if cpu_capacity_bytes is None:
            num_cpu_blocks = max(1, int(offload_host_memory_ratio * num_gpu_blocks))
        else:
            num_cpu_blocks = max(1, num_gpu_blocks * cpu_capacity_bytes // gpu_total_bytes)
        # 张量大小按块数比例缩放，其余布局字段原样继承。
        cpu_tensors = [
            KVCacheTensor(
                size=t.size // num_gpu_blocks * num_cpu_blocks,
                layers=list(t.layers),
                layer_stride=t.layer_stride,
                block_stride=t.block_stride,
                offset=t.offset,
            )
            for t in gpu_kv_cache_tensors
        ]
        # group 定义直接复用 GPU 配置，保证 CPU/GPU 的 group 与块号空间一致。
        return KVCacheConfigCls(
            num_blocks=num_cpu_blocks,
            kv_cache_tensors=cpu_tensors,
            kv_cache_groups=gpu_config.kv_cache_groups,
        )

    # 把某 group 的块号规整到逻辑长度：滑窗组左侧补 0，最后统一截断；0 表示“无块”。
    def _align_group_block_ids(
        self,
        group_idx: int,
        group_block_ids: list[int],
        logical_num_blocks: int,
    ) -> list[int]:
        if logical_num_blocks <= 0:
            return []
        aligned_group_block_ids = list(group_block_ids)
        if self._group_is_sliding_window[group_idx] and len(aligned_group_block_ids) < logical_num_blocks:
            aligned_group_block_ids = [0] * (
                logical_num_blocks - len(aligned_group_block_ids)
            ) + aligned_group_block_ids
        return aligned_group_block_ids[:logical_num_blocks]

    # 注入调度器的 GPU 块池；manager 需要按块号读取 block 的 hash 与引用状态。
    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        self._gpu_block_pool = gpu_block_pool

    # 请求是否仍持有 CPU 副本（即存在于 _preempted_req_states）。
    def has_preempted_request(self, req_id: str) -> bool:
        return req_id in self._preempted_req_states

    # 前缀缓存命中查询：返回可复用 token 数；None 表示 store 未完成、本步需等待。
    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int | None, bool]:
        state = self._preempted_req_states.get(request.request_id)
        if state is None:
            return 0, False
        # 数据还没落盘时返回 None，让调度器跳过该请求，而不是误判为 0 命中。
        if not state.ready:
            return None, False

        # 命中长度 = 可恢复 token 上界减去调度器已计算的部分，负值归零。
        restorable_tokens = min(state.num_computed_tokens, request.num_tokens)
        hit_length = max(0, restorable_tokens - num_computed_tokens)
        # 没有可恢复区间就顺手清理 CPU 状态，避免块泄漏。
        if hit_length <= 0:
            self._cleanup_preempt_cache_request(request.request_id)
            return 0, False

        # 记录恢复起点，update_state_after_alloc 会据此生成 H2D 块对。
        state.load_start_tokens = num_computed_tokens
        logger.debug(
            "Recompute offload cache hit for request %s: load_start=%d, load_tokens=%d, stored_tokens=%d.",
            request.request_id,
            num_computed_tokens,
            hit_length,
            state.num_computed_tokens,
        )
        return hit_length, True

    # 外部 token 的 GPU 块分配完成后生成 H2D 块对映射；失败直接抛错而不是静默降级。
    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        # 没有外部 token 就是普通分配，无需准备恢复计划。
        if num_external_tokens <= 0:
            return
        prepared = self._prepare_preempt_load_after_alloc(
            request,
            blocks.get_block_ids(),
            num_external_tokens,
        )
        if not prepared:
            raise RuntimeError(
                "Failed to prepare recompute H2D load after KV block "
                f"allocation: req_id={request.request_id}, "
                f"num_external_tokens={num_external_tokens}"
            )

    # 抢占入口：同一请求重复上报时幂等返回 True，否则创建新的抢占状态。
    def update_state_before_preempt(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        num_computed_tokens: int,
    ) -> bool:
        if request.request_id in self._preempted_req_states:
            return True
        return self._create_preempt_state(
            request.request_id,
            block_ids,
            num_computed_tokens,
        )

    # 返回是否成功登记：False 表示无 GPU 池、无已计算 token、没有有效块或空闲块不足。
    def _create_preempt_state(
        self,
        req_id: str,
        block_ids_by_group: tuple[list[int], ...],
        num_computed_tokens: int,
    ) -> bool:
        # 【阅读提示】抢占决策的核心，分三段：
        # 1) 逐 group 选出“需要保存”的 GPU 块，并计算它们的有效 hash：
        #    Mamba 只取最后 1+num_spec_tokens 块；滑窗组左侧补 0 对齐；circular 只认唯一块；
        #    未完整计算/未开前缀缓存/环形块一律视为无 hash（私有）。
        # 2) 统计需要的新 CPU 块数 num_needed（无 hash + 本池未命中的 hash + Mamba 块），
        #    空闲不足就整单放弃并告警。
        # 3) 逐个块选择 CPU 块：已缓存则 touch 复用；同 step 的 _pending_hash_blocks 也复用；
        #    否则从 get_new_blocks 分配并写入 store 列表。最后登记 PreemptedRequestState。
        # 只有所有块都命中（waiting_for_store=False）时 ready 才为 True。
        if num_computed_tokens <= 0 or self._gpu_block_pool is None:
            return False

        kv_cache_groups = self.cpu_kv_cache_config.kv_cache_groups
        group_gpu_blocks: list[list[KVCacheBlock | None]] = []
        group_gpu_hashes: list[list[BlockHashWithGroupId | None]] = []
        missing_hashes: set[BlockHashWithGroupId] = set()
        num_unhashed = 0
        num_mamba_blocks = 0

        for g, group_gpu_ids in enumerate(block_ids_by_group):
            gpu_blocks: list[KVCacheBlock | None] = []
            effective_hashes: list[BlockHashWithGroupId | None] = []
            if self._group_is_mamba[g]:
                # Mamba 只保存最后 1 + num_spec_tokens 个块：更早的历史已被状态吸收。
                # For Mamba cache, only the last `1 + num_spec_tokens` blocks need to offload
                offload_start_idx = len(group_gpu_ids) - self.num_spec_tokens - 1
                for block_idx, block_id in enumerate(group_gpu_ids):
                    if block_idx >= offload_start_idx:
                        num_mamba_blocks += 1
                        gpu_block = self._gpu_block_pool.blocks[block_id]
                        gpu_blocks.append(gpu_block)
                        effective_hashes.append(None)
            else:
                group_layout = get_group_layout(kv_cache_groups[g])
                group_block_size = resolve_dcp_kv_block_size(group_layout, self.dcp_world_size)
                is_circular = is_circular_kv_cache_spec(group_layout)
                # 环形缓存整个请求只占一个私有块，与 token 位置无关，必须恰好一块。
                # A ring owns one private block, independent of token position.
                if is_circular and (len(group_gpu_ids) != 1 or group_gpu_ids[0] <= 0):
                    raise RuntimeError(f"Invalid circular cache blocks for {req_id}: {group_gpu_ids}")
                logical_num_blocks = 1 if is_circular else cdiv(num_computed_tokens, group_block_size)
                aligned_group_gpu_ids = self._align_group_block_ids(g, group_gpu_ids, logical_num_blocks)

                for block_idx, block_id in enumerate(aligned_group_gpu_ids):
                    if block_id <= 0:
                        gpu_blocks.append(None)
                        effective_hashes.append(None)
                        continue

                    gpu_block = self._gpu_block_pool.blocks[block_id]
                    block_is_computed = (block_idx + 1) * group_block_size <= num_computed_tokens
                    block_hash = (
                        gpu_block.block_hash
                        if block_is_computed and self.enable_offload_prefix_caching and not is_circular
                        else None
                    )
                    gpu_blocks.append(gpu_block)
                    effective_hashes.append(block_hash)
                    if block_hash is None:
                        num_unhashed += 1
                    elif (
                        self.cpu_block_pool.cached_block_hash_to_block.get_one_block(block_hash) is None
                        and block_hash not in self._pending_hash_blocks
                    ):
                        missing_hashes.add(block_hash)
            group_gpu_blocks.append(gpu_blocks)
            group_gpu_hashes.append(effective_hashes)

        # 需要的新 CPU 块 = 无 hash 块 + 池中未命中的 hash 块 + 所有 Mamba 块。
        num_needed = num_unhashed + len(missing_hashes) + num_mamba_blocks
        if not any(any(gpu_block is not None for gpu_block in group) for group in group_gpu_blocks):
            return False
        # 空闲块不足就整单放弃并告警，避免只写一半导致 CPU 状态不一致。
        if num_needed > self.cpu_block_pool.get_num_free_blocks():
            logger.warning(
                "Skip preempt offload for request %s: CPU cache has %d free blocks, but %d new blocks are required.",
                req_id,
                self.cpu_block_pool.get_num_free_blocks(),
                num_needed,
            )
            return False

        # 预留 num_needed 个新块：计数已扣除命中项，正常情况下迭代器刚好用尽。
        cpu_block_iter = iter(self.cpu_block_pool.get_new_blocks(num_needed))
        cpu_block_ids_by_group: list[list[int]] = []
        store_gpu_block_ids: list[int] = []
        store_cpu_block_ids: list[int] = []
        waiting_for_store = False

        for gpu_blocks, effective_hashes in zip(group_gpu_blocks, group_gpu_hashes):
            group_cpu_ids: list[int] = []
            for gpu_block, block_hash in zip(gpu_blocks, effective_hashes):
                if gpu_block is None:
                    group_cpu_ids.append(0)
                    continue

                cpu_block = None

                if block_hash is not None:
                    # 有 hash 的块优先复用池中已落盘块；同 step 内未落盘块由 pending 共享。
                    cpu_block = self.cpu_block_pool.cached_block_hash_to_block.get_one_block(block_hash)
                    if cpu_block is not None:
                        # 命中已落盘块：touch 增引用后复用，不再产生 store 拷贝。
                        self.cpu_block_pool.touch([cpu_block])
                    else:
                        cpu_block = self._pending_hash_blocks.get(block_hash)
                        if cpu_block is not None:
                            # 同一步已有别的请求为本 hash 分配了块，共享并等待其 store。
                            self.cpu_block_pool.touch([cpu_block])
                            waiting_for_store = True
                        else:
                            # 新 hash：分配新块、登记 hash，并加入本请求的 store 列表。
                            cpu_block = next(cpu_block_iter)
                            cpu_block._block_hash = block_hash
                            self._pending_hash_blocks[block_hash] = cpu_block
                            store_gpu_block_ids.append(gpu_block.block_id)
                            store_cpu_block_ids.append(cpu_block.block_id)
                            waiting_for_store = True
                else:
                    # 无 hash（尾部部分块/未完整计算/未开前缀缓存）：分配私有块，必须真实写回。
                    cpu_block = next(cpu_block_iter)
                    store_gpu_block_ids.append(gpu_block.block_id)
                    store_cpu_block_ids.append(cpu_block.block_id)
                    waiting_for_store = True

                group_cpu_ids.append(cpu_block.block_id)
            cpu_block_ids_by_group.append(group_cpu_ids)

        store_transfer = TransferMeta(store_gpu_block_ids, store_cpu_block_ids)
        self._preempted_req_states[req_id] = PreemptedRequestState(
            req_id=req_id,
            cpu_block_ids=tuple(cpu_block_ids_by_group),
            num_computed_tokens=num_computed_tokens,
            store_transfer_meta=store_transfer,
            ready=not waiting_for_store,
        )
        logger.info(
            "Created preempt offload state for request %s: "
            "computed_tokens=%d, cpu_blocks=%d, store_blocks=%d, "
            "ready=%s.",
            req_id,
            num_computed_tokens,
            sum(len(ids) for ids in cpu_block_ids_by_group),
            len(store_cpu_block_ids),
            not waiting_for_store,
        )
        return True

    # 收集本步尚未提交 store 的请求，把各自的块对与请求 id 拼成三份平行列表。
    def _prepare_preempt_store_specs(
        self,
    ) -> tuple[list[int], list[int], list[str]]:
        gpu_block_ids: list[int] = []
        cpu_block_ids: list[int] = []
        req_ids: list[str] = []

        for req_id, state in self._preempted_req_states.items():
            # 已绑定事件或已 ready 的请求跳过，避免同一批块被重复搬运。
            if state.store_event is not None or state.ready:
                continue
            gpu_block_ids.extend(state.store_transfer_meta.gpu_block_ids)
            cpu_block_ids.extend(state.store_transfer_meta.cpu_block_ids)
            req_ids.append(req_id)
        return gpu_block_ids, cpu_block_ids, req_ids

    # 恢复时把 token 区间映射为 H2D 块对；Mamba/circular/普通 group 分别处理。
    # 返回 False 表示状态不存在或未 ready、区间为空；调用方 update_state_after_alloc 会抛错。
    def _prepare_preempt_load_after_alloc(
        self,
        request: "Request",
        block_ids_by_group: tuple[list[int], ...],
        num_external_tokens: int,
    ) -> bool:
        state = self._preempted_req_states.get(request.request_id)
        # 状态不存在或 store 未完成时不能生成 load 计划。
        if state is None or not state.ready:
            return False

        load_start_tokens = state.load_start_tokens
        load_end_tokens = min(
            load_start_tokens + num_external_tokens,
            state.num_computed_tokens,
        )
        # 区间为空（没有可恢复 token）同样视为失败。
        if load_end_tokens <= load_start_tokens:
            return False

        # CPU 侧 group 数必须与本次 GPU 分配一致，否则块号无法一一对应。
        if len(block_ids_by_group) != len(state.cpu_block_ids):
            raise RuntimeError(
                "Recompute H2D KV group count mismatch: "
                f"req_id={request.request_id}, "
                f"gpu_groups={len(block_ids_by_group)}, "
                f"cpu_groups={len(state.cpu_block_ids)}"
            )

        gpu_block_ids: list[int] = []
        cpu_block_ids: list[int] = []
        mamba_conv_loads: list[MambaConvLoadMeta] = []
        # 逐 group 生成块对：三类 layout 的映射规则不同，块对顺序决定 worker 的拷贝目标。
        for g, group_cpu_ids in enumerate(state.cpu_block_ids):
            group_layout = get_group_layout(self.cpu_kv_cache_config.kv_cache_groups[g])
            # Mamba：按 accepted token 定位 running-state 块；SSM 块照常回填，Conv 另生成修正项。
            if self._group_is_mamba[g]:
                accept_token_idx = self.num_spec_tokens - (state.num_computed_tokens - request.num_tokens + 1)
                group_gpu_ids = block_ids_by_group[g]
                state_block_idx = len(group_gpu_ids) - self.num_spec_tokens - 1
                cpu_block_id = group_cpu_ids[accept_token_idx] if 0 <= accept_token_idx < len(group_cpu_ids) else 0
                gpu_block_id = group_gpu_ids[state_block_idx] if 0 <= state_block_idx < len(group_gpu_ids) else 0
                if cpu_block_id <= 0 or gpu_block_id <= 0:
                    raise RuntimeError(
                        "Invalid recompute H2D Mamba block mapping: "
                        f"req_id={request.request_id}, group={g}, "
                        f"cpu={cpu_block_id}@{accept_token_idx}, "
                        f"gpu={gpu_block_id}@{state_block_idx}"
                    )
                cpu_block_ids.append(cpu_block_id)
                gpu_block_ids.append(gpu_block_id)

                if not self._group_has_mamba_conv[g]:
                    continue

                # 上面的 temporal/SSM 块恢复保持不变；Conv 候选位于 running-state 块内，
                # 需要按 accepted token 单独偏移。若 postprocess_mamba 已跨过 cache 边界，
                # 则恢复时只需补块内剩余偏移。
                # Keep the proven temporal/SSM restore above unchanged. Conv
                # candidates live in the running-state block and require a
                # separate accepted-token shift. If postprocess_mamba already
                # crossed a cache boundary, only the residual in-block shift
                # remains to be applied during resume.
                mamba_block_size = group_layout.block_size
                num_tokens_running_state = request.num_tokens - 1 - accept_token_idx
                accepted_state_position = request.num_tokens - 1
                aligned_accepted_state_position = (accepted_state_position // mamba_block_size) * mamba_block_size
                conv_source_offset = accept_token_idx
                if aligned_accepted_state_position >= num_tokens_running_state:
                    conv_source_offset = accepted_state_position - aligned_accepted_state_position

                conv_cpu_block_id = group_cpu_ids[0] if group_cpu_ids else 0
                if conv_cpu_block_id <= 0:
                    raise RuntimeError(
                        "Invalid recompute H2D Mamba Conv mapping: "
                        f"req_id={request.request_id}, group={g}, "
                        f"cpu={conv_cpu_block_id}@0"
                    )
                mamba_conv_loads.append(
                    MambaConvLoadMeta(
                        gpu_block_id=gpu_block_id,
                        cpu_block_id=conv_cpu_block_id,
                        source_offset=conv_source_offset,
                    )
                )
            elif is_circular_kv_cache_spec(group_layout):
                # circular 缓存复用普通块对搬运，但恢复目标固定为 slot 0。
                # Reuse the ordinary block transfer, but always restore slot 0.
                group_gpu_ids = block_ids_by_group[g]
                if len(group_cpu_ids) != 1 or len(group_gpu_ids) != 1 or group_cpu_ids[0] <= 0 or group_gpu_ids[0] <= 0:
                    raise RuntimeError(
                        f"Invalid circular cache restore for {request.request_id}: "
                        f"cpu={group_cpu_ids}, gpu={group_gpu_ids}"
                    )
                cpu_block_ids.append(group_cpu_ids[0])
                gpu_block_ids.append(group_gpu_ids[0])
            else:
                # 普通 group：把 [load_start, load_end) 折算成块下标；滑窗组需先补 0 再截断。
                group_block_size = resolve_dcp_kv_block_size(group_layout, self.dcp_world_size)
                start_block = load_start_tokens // group_block_size
                end_block = min(
                    len(group_cpu_ids),
                    len(
                        self._align_group_block_ids(
                            g,
                            block_ids_by_group[g],
                            max(
                                cdiv(load_end_tokens, group_block_size),
                                len(block_ids_by_group[g]),
                            ),
                        )
                    ),
                    cdiv(load_end_tokens, group_block_size),
                )
                # 整个区间落在已计算部分时不产生新块对，直接跳过该 group。
                if end_block == start_block:
                    continue
                if end_block < start_block:
                    raise RuntimeError(
                        "Recompute H2D produced an empty block range: "
                        f"req_id={request.request_id}, group={g}, "
                        f"start_block={start_block}, end_block={end_block}, "
                        f"gpu_blocks={len(block_ids_by_group[g])}, "
                        f"cpu_blocks={len(group_cpu_ids)}"
                    )

                aligned_group_gpu_ids = self._align_group_block_ids(
                    g,
                    block_ids_by_group[g],
                    end_block,
                )
                for block_idx in range(start_block, end_block):
                    cpu_block_id = group_cpu_ids[block_idx]
                    gpu_block_id = aligned_group_gpu_ids[block_idx]
                    if cpu_block_id <= 0 or gpu_block_id <= 0:
                        continue
                    cpu_block_ids.append(cpu_block_id)
                    gpu_block_ids.append(gpu_block_id)

        # 最终块对必须非空且两侧等长，否则说明映射不完整，不能下发。
        if not cpu_block_ids or len(cpu_block_ids) != len(gpu_block_ids):
            raise RuntimeError(
                "Recompute H2D block mapping is incomplete: "
                f"req_id={request.request_id}, "
                f"gpu_blocks={len(gpu_block_ids)}, "
                f"cpu_blocks={len(cpu_block_ids)}"
            )

        assert self._gpu_block_pool is not None
        # 临时 touch 恢复目标块，防止 load 完成前被回收；cleanup 时统一 free。
        self._gpu_block_pool.touch([self._gpu_block_pool.blocks[block_id] for block_id in gpu_block_ids])
        # 记录 load 计划；build_connector_meta 会把它打包成 load 事件下发。
        state.load_transfer_meta = TransferMeta(gpu_block_ids, cpu_block_ids)
        state.load_mamba_conv_meta = mamba_conv_loads
        logger.info(
            "Prepared preempt offload H2D load for request %s: tokens=[%d, %d), blocks=%d.",
            request.request_id,
            load_start_tokens,
            load_end_tokens,
            len(gpu_block_ids),
        )
        return True

    # 返回本步 metadata：store/load 各最多一个事件；无任务时对应事件号为 -1。
    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> PreemptOffloadMetadata:
        # 【阅读提示】把“本步尚未提交 store 的抢占请求”与“已备好 load 计划的请求”
        # 各自合并成一个 event id 下发：
        #   - store：收集 _prepare_preempt_store_specs 的结果，绑定到各 req 的 store_event；
        #   - load：收集 load_transfer_meta 已就绪的请求，绑定 load_event；
        # need_flush 由 scheduler_output.preempted_req_ids 决定，用于让 worker 先同步在途拷贝。
        store_event = -1
        store_gpu, store_cpu, store_req_ids = self._prepare_preempt_store_specs()
        if store_gpu:
            store_event = self._store_event_counter
            self._store_event_counter += 1
            self._preempt_store_event_to_blocks[store_event] = TransferMeta(store_gpu, store_cpu)
            self._preempt_store_event_to_reqs[store_event] = store_req_ids
            for req_id in store_req_ids:
                self._preempted_req_states[req_id].store_event = store_event
            self._pending_hash_blocks.clear()

        load_event = -1
        load_gpu: list[int] = []
        load_cpu: list[int] = []
        load_mamba_conv: list[MambaConvLoadMeta] = []
        load_req_ids: list[str] = []
        for req_id, state in self._preempted_req_states.items():
            if state.load_transfer_meta is None or state.load_event is not None:
                continue
            load_gpu.extend(state.load_transfer_meta.gpu_block_ids)
            load_cpu.extend(state.load_transfer_meta.cpu_block_ids)
            load_mamba_conv.extend(state.load_mamba_conv_meta or [])
            load_req_ids.append(req_id)

        if load_req_ids:
            load_event = self._load_event_counter
            self._load_event_counter += 1
            for req_id in load_req_ids:
                self._preempted_req_states[req_id].load_event = load_event
            self._preempt_load_event_to_reqs[load_event] = load_req_ids

        return PreemptOffloadMetadata(
            need_flush=bool(scheduler_output.preempted_req_ids),
            preempt_store_event=store_event,
            preempt_store_gpu_blocks=store_gpu,
            preempt_store_cpu_blocks=store_cpu,
            preempt_load_event=load_event,
            preempt_load_gpu_blocks=load_gpu,
            preempt_load_cpu_blocks=load_cpu,
            preempt_load_mamba_conv=load_mamba_conv,
            preempt_load_event_to_reqs=self._preempt_load_event_to_reqs,
        )

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        # 【阅读提示】两条回传信息分别处理：
        #   1) finished_recving：这些请求的 H2D 已完成，回收临时 touch 的 GPU 块与 CPU 状态；
        #   2) kv_connector_worker_meta：对每个 store event 累加计数，达到 world_size
        #      才调用 _process_preempt_store_event（插 hash 表 + 置 ready）。
        for req_id in list(connector_output.finished_recving or []):
            if req_id in self._preempted_req_states:
                self._cleanup_preempt_load_request(req_id)

        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, PreemptOffloadWorkerMetadata):
            return
        for event_idx, count in meta.completed_store_events.items():
            total = self._store_event_pending_counts.get(event_idx, 0) + count
            if total >= self._expected_worker_count:
                self._store_event_pending_counts.pop(event_idx, None)
                self._process_preempt_store_event(event_idx)
            else:
                self._store_event_pending_counts[event_idx] = total

    # store quorum 达成后的收尾：把已落盘块插入 hash 表，并把对应请求置 ready。
    def _process_preempt_store_event(self, event_idx: int) -> None:
        transfer = self._preempt_store_event_to_blocks.pop(event_idx)
        req_ids = self._preempt_store_event_to_reqs.pop(event_idx, [])

        # 逐块尝试把 hash 插入 CPU 池索引；冲突时本块失去 hash，避免重复索引。
        for cpu_block_id in transfer.cpu_block_ids:
            cpu_block = self.cpu_block_pool.blocks[cpu_block_id]
            block_hash = cpu_block.block_hash
            if block_hash is None:
                continue
            cached_block = self.cpu_block_pool.cached_block_hash_to_block.get_one_block(block_hash)
            # 索引为空则插入；同 hash 已被别的块占用时重置本块 hash，避免重复索引。
            if cached_block is None:
                self.cpu_block_pool.cached_block_hash_to_block.insert(block_hash, cpu_block)
            elif cached_block.block_id != cpu_block.block_id:
                cpu_block.reset_hash()

        # store 完成即数据可读：请求置 ready；若等待期间已结束，立即释放 CPU 块。
        for req_id in req_ids:
            state = self._preempted_req_states.get(req_id)
            if state is not None:
                state.ready = True
                if state.finished:
                    self._cleanup_preempt_cache_request(req_id)

    # 仍存在在途 store/load、或任一请求未 ready/未收尾，即表示不能安全重置。
    def has_pending_transfers(self) -> bool:
        return bool(
            self._store_event_pending_counts
            or self._preempt_store_event_to_blocks
            or any(
                not state.ready or state.load_transfer_meta is not None for state in self._preempted_req_states.values()
            )
        )

    # 清空 CPU 池：先确认无在途搬运，再释放全部请求状态与事件索引，最后重置前缀缓存。
    def reset_cache(self) -> bool:
        if self.has_pending_transfers():
            logger.warning(
                "Failed to reset preempt offload cache because transfers or request states are still pending."
            )
            return False
        # 逐个释放请求持有的 CPU 块，再清空事件与 pending hash 映射。
        for req_id in list(self._preempted_req_states):
            self._cleanup_preempt_cache_request(req_id)
        self._preempt_store_event_to_reqs.clear()
        self._preempt_store_event_to_blocks.clear()
        self._preempt_load_event_to_reqs.clear()
        self._pending_hash_blocks.clear()
        return self.cpu_block_pool.reset_prefix_cache()

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        # 【阅读提示】三种情况：
        #   - 已有 load_event：说明块在恢复途中，跳过（由 _cleanup_preempt_load_request 处理）；
        #   - ready：CPU 块已可复用/可共享，立即归还；
        #   - 未 ready：store 仍在飞行，打 finished 标记，等 _process_preempt_store_event 收尾。
        # 这里始终返回 (False, None)，即不阻止 vLLM 释放 GPU 块。
        state = self._preempted_req_states.get(request.request_id)
        if state is not None and state.load_event is None:
            if state.ready:
                self._cleanup_preempt_cache_request(request.request_id)
            else:
                state.finished = True
        return False, None

    # 多 group 版本的请求结束回调：忽略块号，复用单 group 的释放/延迟释放逻辑。
    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished(request, block_ids=[])

    # load 完成后收尾：从事件映射摘除请求、释放临时 touch 的 GPU 块，再释放 CPU 状态。
    def _cleanup_preempt_load_request(self, req_id: str) -> None:
        state = self._preempted_req_states.get(req_id)
        if state is None:
            return

        if state.load_event is not None:
            # 从 load 事件的请求列表移除该请求；列表为空说明事件已无人引用，可删除。
            reqs = self._preempt_load_event_to_reqs.get(state.load_event)
            if reqs is not None:
                with contextlib.suppress(ValueError):
                    reqs.remove(req_id)
                if not reqs:
                    self._preempt_load_event_to_reqs.pop(state.load_event, None)

        if state.load_transfer_meta is not None:
            # 释放恢复期间临时占用的 GPU 块（对应 _prepare_preempt_load_after_alloc 里的 touch）。
            assert self._gpu_block_pool is not None
            self._gpu_block_pool.free_blocks(
                self._gpu_block_pool.blocks[block_id] for block_id in state.load_transfer_meta.gpu_block_ids
            )
        self._cleanup_preempt_cache_request(req_id)

    # 释放请求持有的 CPU 块（跳过 0 号无效块）并把状态移出索引。
    def _cleanup_preempt_cache_request(self, req_id: str) -> None:
        state = self._preempted_req_states.pop(req_id, None)
        if state is None:
            return
        self.cpu_block_pool.free_blocks(
            self.cpu_block_pool.blocks[block_id]
            for group_cpu_ids in state.cpu_block_ids
            for block_id in group_cpu_ids
            if block_id > 0
        )

    # 透传 CPU 块池的 KV cache 事件（前缀缓存插入/淘汰等）。
    def take_events(self) -> Iterable[KVCacheEvent]:
        return self.cpu_block_pool.take_events()
