# mypy: ignore-errors
# SPDX-License-Identifier: Apache-2.0
"""PD-disaggregated SFA Remote D2H KV-transfer connector.

This connector is dedicated to decode offload. On the Decode node
(``kv_consumer``), remote Prefill exposes its KV and Decode pulls the bulk MLA
KV directly into a CPU pinned offload pool; the indexer KV lands in HBM. The
CPU pool and sparse resident-cache load path are owned by
:class:`SparseKVOffloadManager`.
"""

# =============================================================================
# 【源码阅读导读】SfaRemoteD2HConnector：独立 MemFabric 协议的 SFA Decode-offload
#
# 文件职责：
#   面向“Decode 侧 KV offload”的 PD 分离连接器门面。Decode(D) 把远端 Prefill(P)
#   的主 MLA KV 直接拉进 SparseKVOffloadManager 管理的 CPU pinned 池，indexer KV
#   落在本 rank 的 HBM；P 只暴露源 KV 并发送 READ_READY，不主动 push。
#
# 在整体链路中的位置：
#   属于 D2RH/SFA 扩展，但与 mooncake_sfa/*（复用 V2 Pull 生命周期）不同，本链路
#   使用独立协议栈：sfa_pd_rd2h/protocol.py 定义元数据与消息，read_thread.py /
#   send_thread.py 实现 MemFabric READ/DONE，不经过 Mooncake TransferEngine，
#   也不继承 kv_p2p/mooncake/ 的 connector。
#
# 阅读顺序 / 关键类：
#   1. 本文件 SfaRemoteD2HConnector：按 role × kv_role 分成四种组合
#   2. sfa_pd_rd2h/scheduler.py：D 侧 SFA 组件分组与 Copy-SFA 槽位/CPU block 跟踪；
#      P 侧 producer scheduler 生成逐 step 发送元数据
#   3. sfa_pd_rd2h/worker.py：D consumer 注册 CPU 池/HBM 并驱动 MemFabric 拉取；
#      P producer 注册源 KV 并发送 READ_READY
#   4. sfa_pd_rd2h/read_thread.py / send_thread.py：真正的 READ/DONE 协议循环
#
# 关键概念：
#   - 非对称布局：P 是普通分页 KV；D 才拥有 SparseKVOffloadManager CPU 池，
#     因此 P 必须关闭 sparse_kv_offload_config，D 必须开启（构造时断言）。
#   - main/indexer 分组：infer_sfa_component_group_ids 把 KV group 分成主 MLA 与
#     indexer 两类，分别对应 CPU 池与 HBM 的目标。
#   - READ_READY / READ_DONE：P 逐层通知“该层可读”，D 发起 READ 并回报完成；
#     P 用 per-layer send-done event 控制源 buffer 复用。
#   - Copy-SFA：D 侧把 top-k 行复制到固定 slot，slot 在 PD 传输前预留并随 metadata
#     下发给 worker。
#   - DSpark：可选的 draft/resident context 传输，走额外 descriptor 通道。
#
# 注意：
#   - 该连接器只支持 transfer_backend=memfabric，其它后端会在 worker 构造时报错。
#   - D 侧 start_load_kv 只登记目的地与 Copy-SFA 槽位，真正 READ 在 read_thread；
#     P 侧准备在 bind_connector_metadata 提前完成，不能依赖 start_load_kv 时机。
#   - 控制面端口 = kv_port + global data_parallel_rank * tp_size，必须用全局 DP
#     rank，否则单机多 DP 会端口冲突。
# =============================================================================

from typing import TYPE_CHECKING, Any

import regex as re
import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import (
    DSparkContextReceiver,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler import (
    SFAPDRD2HProducerScheduler,
    SFAPDRD2HScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker import (
    SFAPDRD2HConsumerWorker,
    SFAPDRD2HProducerWorker,
)

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

_LAYER_IDX_RE = re.compile(r"layers\.(\d+)")


# 【阅读提示】门面本身不存状态，职责是按 role（SCHEDULER/WORKER）与 kv_role
# （producer/consumer）选择四种实现组合，并把 DSpark/Copy-SFA 等扩展接口透传给
# 对应 worker/scheduler。阅读时先在这里定位当前部署走哪条分支。
class SfaRemoteD2HConnector(KVConnectorBase_V1, SupportsHMA):
    """Decode-offload Remote D2H connector branching on role and KV role.

    * SCHEDULER + producer : P-side metadata for memfabric pull notifications.
    * SCHEDULER + consumer : D-side vLLM block-id / advertisement tracking.
    * WORKER + producer    : P-side layer-wise READ_READY notifications.
    * WORKER + consumer    : D-side manager CPU-pool + memfabric pull read +
      indexer/main split registration.
    """

    supports_layerwise_buffer_reuse = True

    # 【阅读提示】构造时先做非对称校验：P 必须关闭 sparse offload，D 必须开启。
    # 随后按 role 创建对应 scheduler/worker；P 侧 requires_full_blocks 为 True，
    # 因为 P 要在 update_after_alloc 阶段就拿到完整 block 以生成 READ_READY。
    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        assert vllm_config.kv_transfer_config is not None
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        self.is_producer = vllm_config.kv_transfer_config.is_kv_producer
        self.is_consumer = vllm_config.kv_transfer_config.is_kv_consumer
        self.requires_full_blocks_on_update_after_alloc = role == KVConnectorRole.SCHEDULER and self.is_producer
        # SFA path is layer-wise on both sides.
        self.use_layerwise = vllm_config.kv_transfer_config.kv_connector_extra_config.get("use_layerwise", True)
        self.engine_id = vllm_config.kv_transfer_config.engine_id
        # Decode offload is asymmetric: P exposes regular paged KV while D owns
        # the SparseKVOffloadManager CPU pool.
        from vllm_ascend.ascend_config import get_ascend_config, init_ascend_config

        # AscendConfig may not be initialized yet at connector construction
        # time; init_ascend_config is idempotent (no-op if already done).
        init_ascend_config(vllm_config)
        decode_offload_enabled = get_ascend_config().sparse_kv_offload_config.enabled
        if self.is_producer:
            assert not decode_offload_enabled, (
                "SfaRemoteD2HConnector producer (P) must run with sparse_kv_offload_config.enabled=false."
            )
        if self.is_consumer:
            assert decode_offload_enabled, (
                "SfaRemoteD2HConnector consumer (D) must run with sparse_kv_offload_config.enabled=true."
            )

        if role == KVConnectorRole.SCHEDULER:
            # Producer scheduler prepares P-side metadata; consumer scheduler
            # allocates and advertises D-side CPU blocks.
            if self.is_producer:
                self.connector_scheduler = SFAPDRD2HProducerScheduler(
                    vllm_config,
                    kv_cache_config,
                    str(self.engine_id),
                )
            else:
                self.connector_scheduler = SFAPDRD2HScheduler(
                    vllm_config,
                    self.use_layerwise,
                    kv_cache_config,
                )
            self.connector_worker = None
        else:
            self.connector_scheduler = None
            if self.is_producer:
                self.connector_worker = SFAPDRD2HProducerWorker(vllm_config, kv_cache_config, str(self.engine_id))
            else:
                self.connector_worker = SFAPDRD2HConsumerWorker(
                    vllm_config,
                    self.use_layerwise,
                    kv_cache_config,
                )

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        # vLLM main's scheduler uses this for skip_zeroing_group_ids: only
        # the decode side pulls the request's own blocks.
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_loaded_kv_cache_group_ids(request)

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(self, request: "Request", block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished_all_groups(request, block_ids)

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        if self.is_consumer:
            assert self.connector_scheduler is not None
            self.connector_scheduler.update_connector_output(connector_output)

    # ------------------------------------------------------------------
    # Worker side
    # ------------------------------------------------------------------
    # 【阅读提示】P 侧必须在 bind 阶段就准备好本 step 的发送状态（目的 rank 映射、
    # reset 后的 dispatch 状态），因为新版 runner 可能在本层 forward 之后才调用
    # start_load_kv；那时再 reset 会破坏 MTP 状态。D 侧不需要这个提前动作。
    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        if self.is_producer:
            assert self.connector_worker is not None
            # Producer layer hooks need the reset dispatch state and TP-mapped
            # destination before forward. vLLM may call start_load_kv only
            # after target forward, when resetting would also rewind MTP state.
            self.connector_worker.bind_connector_metadata(connector_metadata)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def bind_dspark_context_receiver(
        self,
        receiver: DSparkContextReceiver,
    ) -> None:
        if not self.is_consumer or self.connector_worker is None:
            raise RuntimeError("DSpark prompt-context receiver can only bind on the Decode worker")
        self.connector_worker.bind_dspark_context_receiver(receiver)

    def configure_dspark_draft_layers(self, layer_names: tuple[str, ...]) -> None:
        if self.connector_worker is None:
            raise RuntimeError("DSpark draft caches can only be configured on a worker connector")
        self.connector_worker.configure_dspark_draft_layers(layer_names)

    def get_dspark_draft_block_ids(self, request_id: str) -> dict[int, tuple[int, ...]]:
        if not self.is_consumer or self.connector_worker is None:
            raise RuntimeError("Resident DSpark block tables exist only on the Decode worker")
        return self.connector_worker.get_dspark_draft_block_ids(request_id)

    def send_dspark_draft_kv(
        self,
        request_id: str,
        descriptor: Any,
        source_blocks_by_group: dict[int, tuple[int, ...]],
    ) -> None:
        if not self.is_producer or self.connector_worker is None:
            raise RuntimeError("DSpark draft KV can only be sent by the Prefill worker")
        self.connector_worker.send_dspark_draft_kv(request_id, descriptor, source_blocks_by_group)

    def get_dspark_context_descriptor(self, request_id: str, prompt_tokens: int):
        if not self.is_producer or self.connector_worker is None:
            raise RuntimeError("DSpark context descriptors can only be created by the Prefill worker")
        return self.connector_worker.get_dspark_context_descriptor(request_id, prompt_tokens)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        if self.is_consumer:
            return self.connector_worker.get_finished(finished_req_ids)
        return self.connector_worker.get_finished(finished_req_ids)

    def get_block_ids_with_load_errors(self) -> set[int]:
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        # Keep consumer loads at the runner's ordered load hook. Producer
        # preparation already ran at bind time, including its port adjustment.
        if not self.is_producer:
            self.connector_worker.start_load_kv(self._get_connector_metadata())

    # 【阅读提示】P 侧的逐层门禁：本层写 HBM 之前，必须等 D 完成上一轮对这些
    # 物理 main/indexer slot 的所有 READ，否则会覆盖尚未被读走的数据。事件在
    # READ_READY_BATCH 发送时清除、READ_DONE 到达时置位，初始为 set 所以首层不阻塞。
    # D 侧此回调是 no-op（它通过 SparseKVOffloadManager 直接加载）。
    def wait_for_layer_load(self, layer_name: str) -> None:
        """Per-layer gate called before each layer's attention computation.

        D-side: no-op (SFA loads through ``SparseKVOffloadManager`` directly).
        P-side: before this layer writes HBM, wait for D to finish every pending
        read from the physical main/indexer storage slots touched by this layer.

        The per-layer send-done events are cleared when a READ_READY_BATCH is
        sent and set again by the pipelined MembPull send thread when READ_DONE
        arrives. Events are initially set, so the first occupant does not block.
        """
        if not self.is_producer:
            return
        match = _LAYER_IDX_RE.search(layer_name)
        if match is None:
            return
        layer_idx = int(match.group(1))
        self.wait_for_layer_send(layer_idx)

    # 【阅读提示】逐层保存入口：SFA attention 在 profiling / graph capture 时也会
    # 调用，但那时没有绑定的 connector metadata，直接返回，避免触发断言；正常
    # step 则把本层 KV 交给 worker 的发送线程处理。
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        assert self.connector_worker is not None
        # SFA attention calls this every forward, including profiling / graph
        # capture where no per-step connector metadata is bound. Nothing to save
        # then; skip rather than trip _get_connector_metadata's assert.
        if not self.has_connector_metadata():
            return
        self.connector_worker.save_kv_layer(layer_name, kv_layer, attn_metadata, self._get_connector_metadata())

    # 【阅读提示】P 侧在 scatter 完成时提前派发 PD 拉取通知（READ_READY），让 D 的
    # READ 与本层后续计算重叠；D 侧不走这里，因为它的加载由 SparseKVOffloadManager
    # 管理。若当前没有 metadata（profiling），直接跳过。
    def on_kv_cache_written(self, layer_name: str = "") -> None:
        # Producer-only early dispatch of the PD pull notification at scatter
        # time. Consumer pulls through SparseKVOffloadManager; skip there.
        if not self.is_producer or self.connector_worker is None:
            return
        if not self.has_connector_metadata():
            return
        hook = getattr(self.connector_worker, "on_kv_cache_written", None)
        if callable(hook):
            hook(layer_name, self._get_connector_metadata())

    def wait_for_save(self):
        # Decode KV writes are synchronized by SparseKVOffloadManager. P-side
        # completion is tracked by READ_DONE/storage_send_done_events.
        if self.is_consumer and self.connector_worker is not None:
            self.connector_worker.wait_for_save()

    def get_copy_sfa_slot_bindings(self) -> dict[str, int]:
        """Return the early-bound fused_copy_sfa top-k rows for in-flight PD requests."""
        worker = self.connector_worker
        if worker is None:
            return {}
        return dict(getattr(worker, "copy_sfa_slots_by_req", {}))

    # Phase 3: real per-req CPU-block count for the solution-1 threshold.
    # 【阅读提示】给上层（scheduler/runner）查询每个请求实际占用的 CPU block 数，
    # 用于 solution-1 的阈值判断；worker 未就绪或非 consumer 时返回 None。
    def get_num_cpu_blocks(self, req_ids: list[str]) -> dict[str, int] | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_num_cpu_blocks(req_ids)

    def shutdown(self) -> None:
        for component in (self.connector_worker, self.connector_scheduler):
            shutdown = getattr(component, "shutdown", None)
            if callable(shutdown):
                shutdown()

    def close(self) -> None:
        self.shutdown()

    # P-side buffer-reuse gate: block until D has read a layer's source KV buffer,
    # so the buffer may be reused by a later layer.
    def wait_for_layer_send(self, layer_idx: int) -> None:
        worker = self.connector_worker
        if worker is None or not hasattr(worker, "wait_for_layer_send"):
            return
        worker.wait_for_layer_send(layer_idx)

    def wait_for_layer_reuse(self, layer_idx: int) -> None:
        worker = self.connector_worker
        if worker is not None:
            worker.wait_for_layer_reuse(layer_idx)
