# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PreemptOffloadConnector: minimal CPU KV cache offloading."""

# =============================================================================
# 【源码阅读导读】PreemptOffload 连接器：只服务“被抢占后重算”的请求
#
# 文件职责：
#   实现 KVConnectorBase_V1 的薄壳连接器：按 role 分派到
#   PreemptOffloadScheduler（调度器侧，manager.py）或
#   PreemptOffloadWorker（worker 侧，worker.py），其余方法基本是逐一透传。
#   它不做前缀缓存查询，只处理“请求被抢占 -> 把已算 KV 存到 CPU -> 恢复时回填”。
#
# 在整体链路中的位置：
#   调度器：scheduler.update_state_before_preempt -> update_state_after_alloc ->
#           build_connector_meta（产出 store/load 事件）-> update_connector_output（收 quorum）
#   Worker： bind_connector_metadata -> handle_preemptions（阻塞 D2H）-> start_load_kv ->
#           wait_for_layer_load（forward 流等待 load 流）-> build_connector_worker_meta
#   因此本文件是“vLLM 调度器/模型执行器”与“自研 manager/worker 实现”之间的适配层。
#
# 阅读顺序 / 关键类：
#   1. __init__                        —— 解析 extra_config、建 scheduler 或 worker
#   2. update_state_before_preempt     —— 抢占时刻的保存决策（调度器侧入口）
#   3. handle_preemptions / start_load_kv / wait_for_layer_load —— worker 侧三段式搬运
#   4. build_connector_meta            —— 把决策打包成一次事件
#   5. update_connector_output         —— 聚合各 worker 的完成上报
#
# 关键概念：
#   - offload_host_memory_ratio / cpu_bytes_to_use_per_rank：CPU 池容量两种配置口径；
#   - enable_offload_prefix_caching：是否允许不同请求共享已 hash 的 CPU 块；
#   - SupportsHMA：支持混合内存分配（多 KV group 各自 block 数不同）；
#   - save_kv_layer / wait_for_save 是空实现——保存发生在 handle_preemptions 的整批 D2H。
#
# 注意：
#   - 容量参数在任何分支都必须为正且有限，非法值直接报错而非静默降级；
#   - scheduler 与 worker 必须用同一套容量公式推导 num_cpu_blocks，否则块 id 会对不上。
# =============================================================================

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput

from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.manager import (
    PreemptOffloadScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.metadata import (
    PreemptOffloadMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker import (
    PreemptOffloadWorker,
)

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


# 【类】PreemptOffloadConnectorV1：KVConnectorBase_V1 的薄适配层，按 role 分派实现。
# SCHEDULER 侧持有 PreemptOffloadScheduler（CPU 块池与请求状态），
# WORKER 侧持有 PreemptOffloadWorker（执行 NPU<->CPU 拷贝），其余方法基本透传。
# 关键约束：两侧必须用同一容量公式推导 num_cpu_blocks，否则块号会错位。
class PreemptOffloadConnectorV1(KVConnectorBase_V1, SupportsHMA):
    """CPU KV cache preservation for recompute-preempted requests."""

    # 解析 CPU offload 容量：返回 (每 rank 字节数或 None, host 内存倍率)。
    # per_rank 优先于总量 cpu_bytes_to_use（后者按 world_size 均分）；都缺省时由倍率推导。
    @staticmethod
    def _resolve_offload_capacity(extra_config: dict[str, Any], world_size: int) -> tuple[int | None, float]:
        offload_host_memory_ratio = float(extra_config.get("offload_host_memory_ratio", 1))
        # 倍率必须为正有限值：非法配置直接报错，避免静默退化成 0 块。
        if not math.isfinite(offload_host_memory_ratio) or offload_host_memory_ratio <= 0:
            raise ValueError(
                f"offload_host_memory_ratio must be a positive finite number, got {offload_host_memory_ratio!r}"
            )

        # 两种容量口径：per-rank 直接取；总量则按世界大小均分。
        if "cpu_bytes_to_use_per_rank" in extra_config:
            cpu_capacity_per_rank = int(extra_config["cpu_bytes_to_use_per_rank"])
        elif "cpu_bytes_to_use" in extra_config:
            cpu_capacity_per_rank = int(extra_config["cpu_bytes_to_use"]) // world_size
        else:
            cpu_capacity_per_rank = None

        # 均分后可能为 0（配置过小），同样视为非法而不是回退到默认值。
        if cpu_capacity_per_rank is not None and cpu_capacity_per_rank <= 0:
            raise ValueError(
                f"The effective per-rank CPU offload memory must be positive, got {cpu_capacity_per_rank} bytes"
            )
        return cpu_capacity_per_rank, offload_host_memory_ratio

    # SupportsHMA 扩展点：允许不同 KV group 各自决定本地命中，无需全组一致。
    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig | None" = None,
    ):
        # 【阅读提示】按 role 只创建一侧对象：SCHEDULER 建 manager，WORKER 建 handler，
        # 两边都用同一套 per-rank 容量推导，保证 CPU 块编号一致。
        super().__init__(vllm_config, role, kv_cache_config)

        # 解析 connector 私有配置；extra_config 缺省时全部走默认值。
        extra_config = self._kv_transfer_config.kv_connector_extra_config or {}
        enable_offload_prefix_caching = extra_config.get("enable_offload_prefix_caching", False)
        # 前缀缓存开关必须是显式 bool，避免字符串 "true" 之类被当成真值。
        if not isinstance(enable_offload_prefix_caching, bool):
            raise ValueError(f"enable_offload_prefix_caching must be a boolean, got {enable_offload_prefix_caching!r}")
        world_size = vllm_config.parallel_config.world_size
        cpu_capacity_per_rank, offload_host_memory_ratio = self._resolve_offload_capacity(extra_config, world_size)

        # 两个 handler 二选一：未使用的一侧保持 None，各透传方法据此判空。
        self.scheduler_manager: PreemptOffloadScheduler | None = None
        self.worker_handler: PreemptOffloadWorker | None = None

        logger.info(
            "PreemptOffloadConnector: role=%s, per_rank_bytes=%s, "
            "host_memory_ratio=%s, world_size=%d, offload_prefix_caching=%s",
            role.name,
            cpu_capacity_per_rank,
            offload_host_memory_ratio,
            world_size,
            enable_offload_prefix_caching,
        )

        # 按角色装配：scheduler 进程建 manager，worker 进程建 handler。
        if role == KVConnectorRole.SCHEDULER:
            self.scheduler_manager = PreemptOffloadScheduler(
                vllm_config,
                kv_cache_config,
                cpu_capacity_per_rank,
                enable_offload_prefix_caching,
                offload_host_memory_ratio,
            )
        elif role == KVConnectorRole.WORKER:
            self.worker_handler = PreemptOffloadWorker(
                vllm_config,
                kv_cache_config,
                cpu_capacity_per_rank,
                offload_host_memory_ratio,
            )

    # --- Worker-side methods ---
    # 以下为 worker 侧接口：全部透传给 worker_handler，未持有 handler 时静默跳过。

    # 注册各层 KV 张量视图；worker 据此去重、推导块比例并分配 pinned CPU 副本。
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self.worker_handler is not None:
            self.worker_handler.register_kv_caches(kv_caches)

    # 把本步调度器下发的 metadata 交给 worker：登记待执行 load 事件。
    def bind_connector_metadata(
        self,
        connector_metadata: KVConnectorMetadata,
    ) -> None:
        super().bind_connector_metadata(connector_metadata)
        if self.worker_handler is not None:
            # 基类只保存引用；worker 侧还要把 load 事件号加入 pending 集合。
            assert isinstance(connector_metadata, PreemptOffloadMetadata)
            self.worker_handler.bind_connector_metadata(connector_metadata)

    # 一步结束后清空 metadata，并撤掉本步尚未真正提交的 store 事件登记。
    def clear_connector_metadata(self) -> None:
        super().clear_connector_metadata()
        if self.worker_handler is not None:
            self.worker_handler.clear_connector_metadata()

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        # 【阅读提示】worker 侧保存入口：必须在 _update_states 之前执行阻塞 D2H，
        # 否则同一调度步内被复用的 GPU 块会被新写入覆盖（详见 worker.handle_preemptions）。
        if self.worker_handler is not None:
            assert isinstance(kv_connector_metadata, PreemptOffloadMetadata)
            self.worker_handler.handle_preemptions(kv_connector_metadata)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        # 【阅读提示】在 forward 之前提交 H2D 恢复拷贝；真正的同步点放在
        # wait_for_layer_load，让 attention 层按需等待，避免全模型阻塞。
        if self.worker_handler is not None:
            self.worker_handler.start_load_kv()

    # 按层同步：让当前 forward 流等待 load 流，避免 attention 读到未完成的 H2D。
    def wait_for_layer_load(self, layer_name: str) -> None:
        if self.worker_handler is not None:
            self.worker_handler.wait_for_layer_load()

    # 两层均为空实现：KV 保存不发生在逐层钩子，而由 handle_preemptions 整批完成。
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        pass

    # 无逐层保存，因此也无需等待保存完成。
    def wait_for_save(self) -> None:
        pass

    # 轮询 worker 的拷贝状态：返回 (已完成的 store 请求, 已完成恢复的请求)。
    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        if self.worker_handler is not None:
            return self.worker_handler.get_finished(finished_req_ids)
        return None, None

    # 汇总 worker 自上次调用以来完成的 store 事件，随 KVConnectorOutput 回传调度器。
    def build_connector_worker_meta(self):
        if self.worker_handler is not None:
            return self.worker_handler.build_connector_worker_meta()
        return None

    # --- Scheduler-side methods ---
    # 以下为调度器侧接口：全部透传给 scheduler_manager，未持有 manager 时返回安全默认值。

    # 注入调度器真实的 GPU 块池，manager 需要读取块的 hash 与引用状态。
    # NOTE: New API only for PreemptOffloadConnector.
    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.bind_gpu_block_pool(gpu_block_pool)

    # 前缀缓存查询：命中已 offload 的请求时返回可复用 token 数；尚未 ready 返回 None 让调度器等待。
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.get_num_new_matched_tokens(request, num_computed_tokens)
        return 0, False

    # 外部 token 的 GPU 块分配完成后调用，manager 据此生成 H2D 块对映射。
    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.update_state_after_alloc(request, blocks, num_external_tokens)

    def update_state_before_preempt(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        num_computed_tokens: int,
    ) -> bool:
        # 【阅读提示】抢占发生时由调度器调用：决定哪些块需要写回 CPU。
        # 返回 True 表示已登记 PreemptedRequestState（可能仍在等 store 完成）。
        if self.scheduler_manager is not None:
            return self.scheduler_manager.update_state_before_preempt(
                request,
                block_ids,
                num_computed_tokens,
            )
        return False

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        # 【阅读提示】本步所有 store/load 意图在此被打包为一个 PreemptOffloadMetadata，
        # worker 侧只按 event id 执行，不再关心请求级别的细节。
        if self.scheduler_manager is not None:
            return self.scheduler_manager.build_connector_meta(scheduler_output)
        return PreemptOffloadMetadata()

    def update_connector_output(
        self,
        connector_output: KVConnectorOutput,
    ) -> None:
        # 【阅读提示】回传通道：worker 上报的 completed_store_events 与 finished_recving
        # 在这里交给 manager 累计 quorum / 释放块。
        if self.scheduler_manager is not None:
            self.scheduler_manager.update_connector_output(connector_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        # 【阅读提示】请求正常结束：若 CPU 块已就绪则立即归还；若仍在 store 途中，
        # 先打 finished 标记，等 store 完成后再释放（见 manager._process_preempt_store_event）。
        if self.scheduler_manager is not None:
            return self.scheduler_manager.request_finished(request, block_ids)
        return False, None

    # 多 group 版本的结束回调：忽略块号，直接复用单 group 的释放/延迟释放逻辑。
    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.request_finished_all_groups(request, block_ids)
        return False, None

    # 是否存在在途搬运或未收尾的请求状态；调度器据此决定能否安全重置。
    # NOTE: New API only for PreemptOffloadConnector.
    def has_pending_transfers(self) -> bool:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.has_pending_transfers()
        return False

    # 该请求是否处于“已抢占、仍持有 CPU 副本”的状态。
    def has_preempted_request(self, req_id: str) -> bool:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.has_preempted_request(req_id)
        return False

    # 透传 CPU 块池的 KV cache 事件流（前缀缓存插入/淘汰等）。
    def take_events(self) -> Iterable[KVCacheEvent]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.take_events()
        return []

    # 清空 CPU 池：有在途搬运时拒绝重置并返回 False，成功后透传底层 reset 结果。
    def reset_cache(self) -> bool | None:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.reset_cache()
        return None
