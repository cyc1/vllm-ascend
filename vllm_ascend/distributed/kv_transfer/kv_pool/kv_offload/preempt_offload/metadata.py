# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata for PreemptOffloadConnector."""

# =============================================================================
# 【源码阅读导读】抢占式 Offload 的调度器 <-> Worker 元数据
#
# 文件职责：
#   定义 PreemptOffload 链路里两类消息体：
#     - PreemptOffloadMetadata（scheduler -> worker）：本步要执行的
#       store（被抢占块 D2H 保存）与 load（请求恢复时 H2D 回填）指令；
#     - PreemptOffloadWorkerMetadata（worker -> scheduler）：上报已完成的 store 事件。
#   另含 Mamba Conv 状态的单独修正描述 MambaConvLoadMeta。
#
# 在整体链路中的位置：
#   manager.build_connector_meta() 产出 PreemptOffloadMetadata ->
#   worker.bind_connector_metadata / handle_preemptions / start_load_kv 消费 ->
#   worker.build_connector_worker_meta() 产出 PreemptOffloadWorkerMetadata ->
#   manager.update_connector_output() 按 world_size 聚合 quorum 后置 ready。
#
# 阅读顺序 / 关键类：
#   1. MambaConvLoadMeta          —— Mamba Conv 状态的“额外一次偏移拷贝”
#   2. PreemptOffloadMetadata     —— 一次调度步的全部搬运意图
#   3. PreemptOffloadWorkerMetadata.aggregate —— 多 rank 计数合并
#
# 关键概念：
#   - event id：自增整数标识一批搬运（非逐请求）；INVALID_JOB_ID=-1 表示本步无任务；
#   - need_flush：本步有抢占发生，worker 需先把在途转移全部同步掉；
#   - quorum：store 完成必须等所有 worker 都报告后，scheduler 才敢把块挂进 hash 表。
#
# 注意：
#   - store 列表允许包含“没有 hash 的最后一个部分块”，这是为恢复时的尾部 token 服务；
#   - load_mamba_conv 与正常 Mamba 块拷贝是两件事：前者只修正 running-state 里的 Conv 滑窗。
# =============================================================================

from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)

# 事件号哨兵：-1 表示“本调度步没有对应的 store/load 任务”，worker 遇到负值直接跳过。
INVALID_JOB_ID = -1


# 【类】MambaConvLoadMeta：描述恢复后“额外一次 Conv 滑窗偏移拷贝”的坐标。
# 普通 Mamba 块拷贝负责 temporal/SSM 状态；Conv 状态在 running-state 块内，
# 需按 accepted 投机 token 的偏移再拷一次，本结构只承载这次修正的参数。
@dataclass
class MambaConvLoadMeta:
    """Conv-only correction applied after the normal Mamba H2D restore.

    The normal block copy remains authoritative for temporal/SSM state. Conv
    state instead lives in the running-state block and must be shifted by the
    accepted speculative-token offset before the resumed forward.
    """

    # gpu_block_id / cpu_block_id 分别是本次修正的 NPU 目标块与 CPU 源块。
    # source_offset 是 CPU Conv 状态的起始行，等于 accepted token 在滑窗内的偏移。
    gpu_block_id: int
    cpu_block_id: int
    source_offset: int


# 【类】PreemptOffloadMetadata：一个调度步内 scheduler 下发给 worker 的全部搬运意图。
# 只携带事件 id 与块对列表，worker 不感知请求语义；store 与 load 使用独立事件号段。
@dataclass
class PreemptOffloadMetadata(KVConnectorMetadata):
    """Recompute offload transfers passed from scheduler to worker."""

    # 本步是否发生过抢占：True 时 worker 必须先把在途搬运全部同步，避免新旧拷贝交叉。
    # Whether any requests were preempted this step and need flush pending transfers.
    need_flush: bool = False

    # store 侧：event 为 -1 表示本步无保存任务；两个块列表按位置一一对应，
    # 尾部可能含一个无 hash 的部分块，用于恢复最后一段 token。
    # Store blocks of newly preempted requests before their GPU blocks can
    # be reused. The list may include a final partial block without a hash.
    preempt_store_event: int = INVALID_JOB_ID
    preempt_store_gpu_blocks: list[int] = field(default_factory=list)
    preempt_store_cpu_blocks: list[int] = field(default_factory=list)

    # load 侧：preempt_load_event=-1 表示无恢复；gpu/cpu 块列表按位置对应，
    # mamba_conv 列出需要额外修正的 Conv 状态；event_to_reqs 供 worker 上报完成请求。
    # Preemption load event. Used when a previously preempted request resumes.
    preempt_load_event: int = INVALID_JOB_ID
    preempt_load_gpu_blocks: list[int] = field(default_factory=list)
    preempt_load_cpu_blocks: list[int] = field(default_factory=list)
    preempt_load_mamba_conv: list[MambaConvLoadMeta] = field(default_factory=list)
    preempt_load_event_to_reqs: dict[int, list[str]] = field(default_factory=dict)


# 【类】PreemptOffloadWorkerMetadata：worker -> scheduler 的 store 完成上报。
# 每个 worker 对刚完成的 store 事件记 {event_idx: 1}，scheduler 侧跨步累计，
# 计数达到 world_size（quorum）后才认为该批块真正落盘并可被 hash 表引用。
@dataclass
class PreemptOffloadWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker -> Scheduler metadata for completed store events.

    Each worker reports {event_idx: 1} for newly completed stores.
    ``aggregate()`` sums counts across workers within a step.
    The scheduler-side manager accumulates across steps and processes
    a store completion only when count reaches ``world_size``.
    """

    # 事件号 -> 已上报的 worker 计数；worker 侧保证同一事件只上报一次。
    completed_store_events: dict[int, int]

    # 合并同一调度步内其它 rank 的上报：逐事件号相加计数，event 级 quorum 由此形成。
    def aggregate(self, other: "KVConnectorWorkerMetadata") -> "KVConnectorWorkerMetadata":
        assert isinstance(other, PreemptOffloadWorkerMetadata)
        # 先拷贝自身字典，避免合并过程修改原 metadata（它可能仍被调用方持有）。
        merged = dict(self.completed_store_events)
        for k, v in other.completed_store_events.items():
            merged[k] = merged.get(k, 0) + v
        return PreemptOffloadWorkerMetadata(completed_store_events=merged)
