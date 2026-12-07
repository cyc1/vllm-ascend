# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Layerwise Push: proxy-provided destinations, P WRITE pool and D DONE listener."""

# =============================================================================
# 【源码阅读导读】Mooncake Push Worker 与层推执行
#
# 文件职责：
#   P 侧 worker 在 prefill 过程中按层把 KV WRITE 到 D：
#   - start_load_kv 安装请求状态并异步查询 D 的 cache layout；
#   - save_kv_layer 记录 NPU event、按层提交 WRITE；
#   - wait_for_save 排空本 step 的传输并发送 DONE；
#   - D 侧通过 MooncakeDecodeListenerThread 接收完成消息。
#
# 在整体链路中的位置：
#   P save_kv_layer(layer) -> _process_sending_requests
#     -> _execute_layer_transfer -> batch_transfer_sync_write
#     -> _send_done -> D listener -> D get_transfer_results。
#
# 阅读顺序 / 关键类：
#   1. MooncakePushConnectorWorker.register_kv_caches：层/复合缓存别名；
#   2. start_load_kv：P 请求状态与 D 元数据查询；
#   3. _execute_layer_transfer：地址展开与同步 WRITE；
#   4. save_kv_layer：event 记录、共享层提交、最后一层收尾；
#   5. wait_for_save：drain、DONE、completion 等待；
#   6. MooncakeDecodeListenerThread：D 侧完成消息。
#
# 关键概念：
#   - layer event：保证 attention 写完该层后再 READ/WRITE；
#   - destination：每个 D worker rank 的独立传输目标；
#   - shared layer：AscendStore 与 Push 共享底层 buffer 时的槽位复用。
#
# 注意：
#   - 正常完成可立即释放 P block，取消请求必须等 WRITE drain；
#   - DONE 必须覆盖所有 D rank，包括没有数据的 rank；
#   - 传输失败通过 DONE 的 status 传给 D，不做隐式重试。
# =============================================================================

# 标准库：DONE 消息队列、监听线程、超时基准与线程池/Future 并发原语。
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field
from typing import Any

# 第三方：msgspec 负责 ZMQ 控制帧的 msgpack 编解码；torch 提供 NPU device/Event。
import msgspec
import numpy as np
import numpy.typing as npt
import torch
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.network_utils import make_zmq_path, make_zmq_socket
from vllm.v1.kv_cache_interface import (
    MambaSpec,
    MLAAttentionSpec,
)
from zmq.constants import SocketOption, SocketType
from zmq.error import Again, ZMQError
from zmq.sugar.context import Context

# 项目内：cache spec 判定、层复用布局、Mooncake 元数据/地址工具与传输引擎封装。
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
)
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec, is_circular_kv_cache_spec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakeTransferMetadataGroups,
    PushSendReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    SizedDict,
    ensure_zmq_recv,
    ensure_zmq_send,
    worker_rank_to_dcp_rank,
    zmq_ctx,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_layout,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
    batch_transfer_sync_write,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    as_uint64_transfer_array,
    concat_uint64_chunks,
)

# Rank tuples are (PP, PCP, TP), matching scheduler handshake keys.
WorkerRank = tuple[int, int, int]


# D 侧单请求完成账本：记录该等哪些 P rank、已到哪些、是否已见到失败。
@dataclass
class _ReceiveState:
    request_id: str
    # 接收开始时间，仅用于超时兜底（P 失联时 D 不能无限等待）。
    start_time: float
    # 由首个 DONE 的 producer_sizes 推导；只有集齐它们才算接收完成。
    expected_ranks: set[WorkerRank] = field(default_factory=set)
    # 已上报的 P rank；用集合去重，重传的 DONE 不会重复计数。
    finished_ranks: set[WorkerRank] = field(default_factory=set)
    # 任一来源 status=error 即为真；但仍要等其余来源，保证失败隔离。
    failed: bool = False


# D 侧常驻线程：ROUTER 收 P 的 DONE，校验归属与拓扑后回 ack，并把结果投入 result_queue。
class MooncakeDecodeListenerThread(threading.Thread):
    """Listen for P worker DONE messages on D; acknowledge and queue results."""

    def __init__(self, worker: "MooncakePushConnectorWorker") -> None:
        super().__init__(daemon=True, name="MooncakeDecodeListenerThread")
        # 复用 worker 的停止信号：shutdown 只置一次位，线程与 worker 一起退出。
        self.stop_event = worker._stop_event
        self.ready_event = threading.Event()
        self.error: Exception | None = None
        self.engine_id = worker.engine_id
        self.rank = [worker.pp_rank, worker.pcp_rank, worker.tp_rank]
        # DONE 的落地地址就是本 D worker 的 handshake 端口，P 侧从 scheduler 拿到它。
        self.address = make_zmq_path("tcp", worker.side_channel_host, worker.handshake_port)
        # 解析成功的 DONE 交给主线程 get_transfer_results 消费，避免线程内直接改状态。
        self.result_queue = worker._result_queue

    def start(self) -> None:
        # run() 只有 bind 成功才置 ready_event；10s 超时即视为起不来，立即清理资源。
        super().start()
        if not self.ready_event.wait(timeout=10):
            self.shutdown()
            raise TimeoutError(f"Timed out starting {self.name}")
        # bind/ZMQ 初始化异常被 run() 存进 error，这里转成调用方能感知的启动错误。
        if self.error is not None:
            self.shutdown()
            raise RuntimeError(f"{self.name} failed to start") from self.error

    def shutdown(self) -> None:
        # 先置停止位再 join：run() 靠 100ms 的 recv 超时周期性检查该标志。
        self.stop_event.set()
        if self.ident is not None:
            self.join()

    def run(self) -> None:
        try:
            # ROUTER 不预知对端身份，按 identity 帧回 ack；短超时让循环能响应 stop_event。
            with zmq_ctx(SocketType.ROUTER, self.address) as sock:
                sock.setsockopt(SocketOption.RCVTIMEO, 100)  # 100ms 轮询粒度，避免阻塞在 recv
                sock.setsockopt(SocketOption.SNDTIMEO, 1000)  # ack 发送上限，D 端失联时不卡死线程
                # 端口为 0 时由内核分配，回读实际 endpoint 供日志/诊断使用。
                self.address = sock.getsockopt(SocketOption.LAST_ENDPOINT).decode()
                # bind 完成，放行 start() 中的就绪等待。
                self.ready_event.set()
                # 主循环：Again 仅表示本轮无消息，继续等待而不是退出。
                while not self.stop_event.is_set():
                    try:
                        frames = sock.recv_multipart()
                    except Again:
                        # 超时只是空轮询，让循环回到 stop_event 检查。
                        continue
                    # 收到消息后仍要再查停止位，避免 shutdown 期间处理新消息。
                    if self.stop_event.is_set():
                        return
                    # 单条消息的解析/回包异常在方法内吸收，不能终止共享监听线程。
                    self._handle_done_message(sock, frames)
        except Exception as exc:
            # 记录首个致命错误（如 bind 失败），由 start()/maybe_raise_thread_error 上抛。
            self.error = exc
            logger.exception("%s failed", self.name)
        finally:
            # 无论成功失败都置位，防止 start() 在异常路径上永久等待。
            self.ready_event.set()

    def _handle_done_message(self, sock: Any, frames: list[bytes]) -> None:
        # ROUTER 首帧是发送方 identity，回 ack 时必须原样带回。
        identity, *payload = frames
        # Support REQ (empty delimiter) and DEALER callbacks.
        delimiter = [b""] if payload and payload[0] == b"" else []
        # REQ 会插入空分隔帧，DEALER 不会；先剥掉分隔帧再解业务 payload。
        if delimiter:
            payload = payload[1:]
        # 只有全部校验通过才赋值，失败路径不会把半成品写进结果队列。
        completion = None
        # 逐字段校验：畸形或跨 engine 的消息只回 error ack，绝不进入完成路径。
        try:
            if len(payload) != 1:
                raise ValueError("Expected one completion payload")
            # msgpack 解码本身也可能抛异常（如超深嵌套），由本 try 统一兜底。
            message = msgspec.msgpack.decode(payload[0])
            # 只认 kind=done，其他控制消息不能触发完成。
            if not isinstance(message, dict) or message.get("kind") != "done":
                raise ValueError("Expected DONE")
            # DONE 必须发给本 engine/rank，拒绝地址复用导致的错投。
            if message.get("consumer_engine_id") != self.engine_id or message.get("consumer_rank") != self.rank:
                raise ValueError("DONE belongs to another consumer")
            # producer_rank 是 (PP,PCP,TP) 三元组，后续用作集合键，必须是非负整数。
            rank = message.get("producer_rank")
            if not isinstance(rank, list) or len(rank) != 3 or any(type(v) is not int or v < 0 for v in rank):
                raise ValueError("Invalid producer rank")
            # producer_sizes 定义 P 拓扑；rank 必须严格小于对应维度，否则无法建期望集合。
            sizes = message.get("producer_sizes")
            if (
                not isinstance(sizes, list)
                or len(sizes) != 3
                or any(type(size) is not int or size <= 0 for size in sizes)
                or any(value >= size for value, size in zip(rank, sizes))
            ):
                raise ValueError("Invalid producer topology")
            # request_id/producer_engine_id 是去重与归属键，必须是非空字符串。
            for key in ("request_id", "producer_engine_id"):
                if not isinstance(message.get(key), str) or not message[key]:
                    raise ValueError(f"Missing completion identity: {key}")
            # status 只有 ok/error，D 侧据此把请求归入 finished 或 failed。
            if message.get("status") not in ("ok", "error"):
                raise ValueError("DONE requires a transfer status")
            # 校验通过才持久化，并准备按协议回显 request_id 的 ack。
            completion = message
            reply = {"kind": "done_ack", "request_id": message["request_id"]}
        except Exception as exc:
            # Isolate malformed network messages, including decoder errors
            # such as RecursionError, from the shared listener's lifetime.
            logger.warning("Failed to parse Mooncake DONE message: %s", exc)
            # 解析失败只回 error，让 P 感知；不把畸形消息投进队列。
            reply = {"kind": "error", "error": str(exc)}
        # 回包沿用 identity 与分隔帧，保证 REQ/DEALER 对端都能正确收包。
        try:
            sock.send_multipart([identity, *delimiter, msgspec.msgpack.encode(reply)])
        except ZMQError:
            logger.exception("Failed to acknowledge Push completion")
            if completion is not None:
                # Preserve request failure while waiting for the other sources.
                # ack 未送达说明 D 侧可能没记账；降级为失败，避免 D 误判成功。
                completion["status"] = "error"
        # 仅合法 DONE 入队；ack 失败时 status 已被改写为 error。
        if completion is not None:
            self.result_queue.put(("done", completion["request_id"], completion))


# 单个请求在“一层 + 一个 D rank”上的 WRITE 片段：两端物理 block 列表与 token 区间。
@dataclass(frozen=True)
class LayerTransferRequest:
    request_id: str
    # P 源物理 block（已按 kernel block/DCP scale 展开成页号）。
    local_block_ids: tuple[int, ...]
    # D 目标物理 block，与 local_block_ids 一一对应，同一下标即一次拷贝。
    remote_block_ids: tuple[int, ...]
    # 本次 WRITE 覆盖的 token 半开区间 [start_token, end_token)。
    start_token: int
    end_token: int


# 一次提交给线程池的 WRITE 单元：同一 layer + 同一 D rank 的多个请求合并。
# 快照只持有元数据与 event，不引用 step 内可复用的状态，因此可跨 step 存活。
@dataclass(frozen=True)
class LayerTransferBatch:
    """One layer/destination WRITE batch; snapshots outlive the model step."""

    layer_name: str
    remote_rank: WorkerRank
    # D engine 的完整 layout；随 batch 持有，避免缓存被淘汰后拿不到地址表。
    remote_metadata: MooncakeTransferMetadataGroups
    requests: tuple[LayerTransferRequest, ...]
    # 本批数据 ready 的 NPU fence；执行 WRITE 前必须 synchronize。
    event: Any


# P 侧对单个 D rank 的传输状态：元数据 future、已发送进度、待完成层与 DONE future。
@dataclass
class RemoteReqInfo:
    transfer_params: dict[str, Any]
    # None 表示请求在派发前就被取消，只需要 DONE 路由，不再查询 layout。
    metadata_future: Future | None  # Aborts before dispatch need only DONE routing.
    # 首次拿到 metadata 后算出的“本 rank 真正需要的层”，后续每 step 只遍历它。
    required_layers: set[str] | None = None
    # layer -> 已 WRITE 到的 token 位置，防止层 hook 重复发送同一区间。
    sent_tokens: dict[str, int] = field(default_factory=dict)
    # 已提交但未回收到结果的层；在飞期间禁止同层重复入队。
    pending_layers: set[str] = field(default_factory=set)
    # DONE 任务（含其依赖 WRITE）的 future；done 表示通知与 ack 都已结束。
    completion: Future | None = None


# P 侧单请求发送账本：metadata 快照、各 D rank 目标、可用层、失败原因与终态标志。
@dataclass
class SendReqInfo:
    # 调度器侧 P request id；回传 finished_sending 时用它，与远端 id 不同。
    local_request_id: str
    # 本 step 的请求快照；下一 step 会被新对象覆盖，历史进度保存在本账本其他字段。
    metadata: PushSendReqMeta | None = None
    # 超时基线；metadata 查询与 WRITE 的阻塞时间都在此累计。
    start_time: float = field(default_factory=time.monotonic)
    # Available end token and device fence for each persistent cache layer.
    # 由 save_kv_layer 单调推进；只有 ready 的层才允许被 _build_layer_transfer_request 取用。
    available_layers: dict[str, tuple[int, Any]] = field(default_factory=dict)
    # rank -> 目标状态；每个 D worker 独立记账，单个目标失败不阻塞其他目标。
    destinations: dict[WorkerRank, RemoteReqInfo] = field(default_factory=dict)
    # 由 D 拓扑推导出的 P 期望 rank 全集，用来校验 worker 地址列表是否完整。
    expected_ranks: set[WorkerRank] | None = None
    # D engine id；同时作为发送线程池的并发闸门分组键。
    consumer_engine_id: str | None = None
    # 调度器已确认本请求推理结束：全部目标完成后即可上报 finished_sending。
    inference_finished: bool = False
    # 首个错误即粘滞；置位后只做 drain 与 DONE，不再发起新 WRITE。
    error: str | None = None


class MooncakePushConnectorWorker(MooncakeBaseConnectorWorker):
    """Coordinate P layer batches and D completion accounting."""

    def __init__(self, vllm_config, engine_id, kv_cache_config) -> None:
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # 线程停止信号与 D 侧 DONE 队列，由监听线程和主线程共享。
        self._stop_event = threading.Event()
        self._result_queue: queue.SimpleQueue = queue.SimpleQueue()
        # D 侧：进行中请求账本 + 已完成请求去重表（容量有界，防止长跑泄漏）。
        self._reqs_recv_state: dict[str, _ReceiveState] = {}
        self._finished_requests: SizedDict = SizedDict(max_size=16000)
        self._decode_listener_thread: MooncakeDecodeListenerThread | None = None
        # 早于 start_load_kv 到达的 DONE 先缓存，等拿到 D 分配信息后再回放。
        self._pending_completions: SizedDict = SizedDict(max_size=16000)
        # P 侧：进行中请求账本 + 本 step 活跃请求 + 在飞 WRITE/线程池账本。
        self._reqs_send_state: dict[str, SendReqInfo] = {}
        self._prefilling_request_ids: tuple[str, ...] = ()
        # 已提交线程池但尚未回收的 (batch, future)；drain 与 DONE 排序都依赖它。
        self._pending_sends: list[tuple[LayerTransferBatch, Future]] = []
        # engine_id -> 在飞 future；同一 D engine 串行提交，避免会话争用。
        self._sending_futures: dict[str, list[Future]] = {}
        # Rotating cache entry name -> stage-local layer index.
        # 非空表示 AscendStore 与 Push 共享底层 buffer，槽位会被轮转复用。
        self._shared_layer_indices: dict[str, int] = {}
        # 只有 KV producer 且有层复用布局时才需要别名映射；D 侧不进入此分支。
        layout = get_layerwise_reuse_layout(kv_cache_config) if self.kv_transfer_config.is_kv_producer else None
        if layout is not None:
            # layout.layers 的顺序就是 stage 内层号，共享名映射到它对应的层下标。
            stage_indices = {layer: index for index, layer in enumerate(layout.layers)}
            self._shared_layer_indices = {
                name: stage_indices[layout.cache_layer_indices[name]] for name in layout.reused_cache_names
            }
        # (engine, scheduler 地址) -> 元数据查询 future，多个请求共享一次握手。
        self._remote_metadata: SizedDict = SizedDict(max_size=128)
        # 发送线程池与 ZMQ context 延迟到 register_kv_caches 创建，仅 producer 需要。
        self._sender_executor: ThreadPoolExecutor | None = None
        self._zmq_context: Context | None = None

    @property
    def supports_layerwise_buffer_reuse(self) -> bool:
        # 只有在共享槽位映射非空时才允许 AscendStore 复用 Push 的传输 buffer。
        return bool(self._shared_layer_indices)

    def register_kv_caches(self, kv_caches: dict[str, "torch.Tensor | list[torch.Tensor]"]) -> None:
        # 基类完成实际内存注册并生成 transfer_metadata（每层 base_addr/stride/lens 表）。
        super().register_kv_caches(kv_caches)
        if self.kv_transfer_config.is_kv_producer:
            # 线程池 initializer 需要显式 device：NPU 的当前 device 不会跨线程继承。
            self._device = torch.npu.current_device()
            # 注册顺序下标；后面所有 transfer_metadata 数组都用它索引，必须与基类一致。
            self._layer_indices = {name: i for i, name in enumerate(self.transfer_metadata.layer_names)}
            model_type = self.vllm_config.model_config.hf_text_config.model_type
            # longcat 系列每层含 2 个 attention 模块，extract_layer_index 需要该步长取物理层号。
            num_attn_module = 2 if model_type in ("longcat_flash", "longcat_flash_ngram") else 1
            self._layer_index_by_name: dict[str, tuple[str, int]] = {}
            # 把 "model.layers.3.self_attn" 拆成 (namespace, layer)：namespace 区分 target/draft 模型。
            for name in self._layer_indices:
                layer_index = extract_layer_index(name, num_attn_module)
                parts = name.split(".")
                # 第一个纯数字段之前的前缀即 namespace，例如 "model.layers"。
                namespace = ".".join(parts[: next(i for i, part in enumerate(parts) if part.isdecimal())])
                # Target and draft layers can reuse layer numbers, but not KV readiness.
                self._layer_index_by_name[name] = (namespace, layer_index)
            # (namespace, layer) -> 该物理层的所有 cache 名（K/V/indexer 等多组件）。
            self._layer_names_by_index: dict[tuple[str, int], list[str]] = {}
            for name, layer_index in self._layer_index_by_name.items():
                self._layer_names_by_index.setdefault(layer_index, []).append(name)
            # 把 forward_context 的复合模块名映射到它实际拥有的 cache 名。
            self._register_composite_layer_aliases()
            # Layer numbers do not establish execution order across models.
            # Multiple namespaces finalize at wait_for_save after draft execution.
            # 存在多个 namespace（target+draft）时，层号无法确定执行顺序。
            namespaces = {namespace for namespace, _ in self._layer_names_by_index}
            # 单 namespace 才能用最大层号判定最后层；否则置 None，交给 wait_for_save 收尾。
            self._last_layer_index = max(self._layer_names_by_index) if len(namespaces) == 1 else None
            # Shared Mamba address calculation uses the same registered descriptors as Pull.
            # 复用基类描述符，使 Mamba 地址计算与 Pull 使用同一份数据。
            for name in ("layer_names", "kv_caches_base_addr", "block_shapes", "block_strides", "block_lens"):
                setattr(self, name, getattr(self.transfer_metadata, name))
            # REQ 元数据查询与 DONE 通知共用该 context，shutdown 时统一销毁。
            self._zmq_context = Context()
            # 固定 device 的发送线程池：并发度由传输配置决定，避免逐层创建线程。
            self._sender_executor = ThreadPoolExecutor(
                max_workers=self._get_transfer_max_workers(self.vllm_config),
                initializer=torch.npu.set_device,
                initargs=(self._device,),
                thread_name_prefix="MooncakePushSending",
            )
            # producer 不需要 DONE 监听线程，初始化到此结束。
            return
        # D 侧只需要一个常驻的 DONE 监听线程。
        self._decode_listener_thread = MooncakeDecodeListenerThread(self)
        try:
            self._decode_listener_thread.start()
        except Exception:
            # 监听线程起不来时回滚已创建资源，避免残留 socket/线程。
            self.shutdown()
            raise

    def _register_composite_layer_aliases(self) -> None:
        """Map model-ready boundaries to this worker's registered cache owners."""
        # static_forward_context 是编译期模块表；alias 就是 forward 时传给 save_kv_layer 的名字。
        context = self.vllm_config.compilation_config.static_forward_context
        for alias, layer in context.items():
            # 模块通过 kv_transfer_cache_names 声明自己实际持有的 cache 名。
            cache_names = getattr(layer, "kv_transfer_cache_names", None)
            if cache_names is not None:
                # 别名复用 owner 的 (namespace, layer)，与物理层共享 event 和发送进度。
                self._layer_index_by_name[alias] = self._layer_index_by_name[cache_names[0]]

    # 【阅读提示】P 侧安装请求状态：
    # - 保存 chunk 的 block/num_computed_tokens；
    # - 首次处理时准备 destination 并异步查询 D 元数据；
    # - 如果已有外部命中且无待发送层，可直接记录 available_layers。
    def start_load_kv(self, metadata: MooncakeConnectorMetadata) -> None:
        if self.kv_transfer_config.is_kv_producer:
            # 调度器为本 step 下发的 P 请求；同一请求会跨多个 step 反复出现。
            for local_request_id, request in metadata.push_send_requests.items():
                # 幂等安装：重复 step 只更新快照，不清空已发送进度与 destinations。
                state = self._reqs_send_state.setdefault(request.request_id, SendReqInfo(local_request_id))
                # 用本 step 快照覆盖 block ids 与 token 范围，历史进度仍在账本其他字段。
                state.metadata = request
                # 仅首次见到该请求时发现 D 拓扑；后续 step 复用同一批目标。
                if not state.destinations:
                    # 建立每个 D worker rank 的传输参数，并异步发起 metadata 查询（不阻塞 forward）。
                    self._prepare_destinations(state, request)
                # External hits and offloaded prefixes become ready during forward.
                # 无共享槽位、无外部前缀、尚未记录任何层、且存在已计算前缀时，前缀可立即发送。
                if (
                    not self._shared_layer_indices
                    and not request.num_external_tokens
                    and not state.available_layers
                    and request.num_computed_tokens
                ):
                    event = torch.npu.Event()
                    # 在当前位置 record：已驻留前缀都在此点之前完成，后续 WRITE 前 synchronize 即可。
                    event.record()
                    # 一次性把所有层标到 num_computed_tokens，后续 hook 只需推进新增 token。
                    state.available_layers = {
                        name: (request.num_computed_tokens, event) for name in self._layer_indices
                    }
            # 调度器宣告本 step 结束推理的请求：全部目标完成后即可回传 finished_sending。
            for state in self._reqs_send_state.values():
                if state.local_request_id in metadata.requests_to_send:
                    state.inference_finished = True
            # 取消的请求也必须走 DONE 路由：D 可能已在等这批 KV，静默丢弃会挂到超时。
            for local_request_id, params in metadata.push_aborted_requests.items():
                # aborted 表按 P 本地 req 索引，DONE 需要的是远端 request id。
                request_id = params["remote_request_id"]
                # 未派发过的请求也要建账本，保证后续 DONE 有归属。
                state = self._reqs_send_state.setdefault(request_id, SendReqInfo(local_request_id))
                state.inference_finished = True
                # 置错误后只做 drain 与 DONE，_process_sending_requests 不再发起新 WRITE。
                state.error = "P request aborted"
                if not state.destinations:
                    # No WRITE was dispatched: notify D without querying cache
                    # metadata. Existing states retain their WRITE dependencies.
                    # 地址列表来自调度器，覆盖全部 D rank，包括没有数据可收的 rank。
                    for pp, pcp, tp, address in params["remote_worker_addresses"]:
                        # 统一成 (PP,PCP,TP) 键，与握手元数据使用的 rank 顺序一致。
                        rank = (pp, pcp, tp)
                        # 用最小参数合成目标：没有 WRITE 依赖，metadata_future 显式置 None。
                        state.destinations[rank] = RemoteReqInfo(
                            dict(
                                request_id=request_id,
                                producer_engine_id=self.engine_id,
                                producer_rank=[self.pp_rank, self.pcp_rank, self.tp_rank],
                                consumer_engine_id=params["remote_engine_id"],
                                consumer_rank=list(rank),
                                completion_address=address,
                                # DONE 只表达失败，传输范围置 0，也无需查询 metadata。
                                num_computed_tokens=0,
                                num_external_tokens=0,
                            ),
                            metadata_future=None,
                        )
            # 本 step 活跃请求集合；save_kv_layer/wait_for_save 只遍历这些。
            self._prefilling_request_ids = tuple(req.request_id for req in metadata.push_send_requests.values())
            # 立即尝试提交：外部命中/已驻留前缀可能无需等任何 layer hook 就能发。
            self._process_sending_requests()

        else:
            # D 侧：先为每个待接收请求安装账本，再消费队列里可能早到的 DONE。
            for request_id, recv_request in metadata.push_requests.items():
                # 重试的 step 会重复下发同一请求，去重避免重复计数。
                if (
                    recv_request.request_id in self._finished_requests
                    or recv_request.request_id in self._reqs_recv_state
                ):
                    continue
                # 记录接收起始时间，P 失联时用于超时兜底。
                self._reqs_recv_state[recv_request.request_id] = _ReceiveState(request_id, time.monotonic())
                # 虚拟请求只跑控制流，不产生实际 READ；清掉可能早到的 DONE 防止误判。
                if recv_request.do_virtual:
                    self._pending_completions.pop(recv_request.request_id, None)
                    self._result_queue.put(("virtual", recv_request.request_id, None))
                    continue
                # 回放早到的 DONE：D 分配信息晚于 P 完成消息时才会缓存。
                for completion in self._pending_completions.pop(recv_request.request_id, {}).values():
                    self._result_queue.put(("done", recv_request.request_id, completion))
            # 调度器判定失败：not_dispatched 表示根本不会有 P 发 DONE。
            for request_id, not_dispatched in metadata.push_failed_requests.items():
                recv_state = self._reqs_recv_state.get(request_id)
                if recv_state is None:
                    # Already finished, or no external KV was needed.
                    continue
                # 先置失败位再消费队列中已到的 DONE，保证最终状态一定是 failed。
                recv_state.failed = True
                if not_dispatched:
                    # 无人派发时直接终结，不必等接收超时。
                    self._result_queue.put(("failed", request_id, None))
                # Otherwise wait for all P ranks or the receive timeout.
                # Mark failure before consuming queued DONEs.

    def _get_remote_metadata(self, params: dict[str, Any]) -> MooncakeTransferMetadataGroups:
        # REQ 到 D scheduler：一次查询拿到整个 D engine 的 PP/PCP/TP layout 与地址表。
        path = params["scheduler_address"]
        # REQ 是同步请求-应答，scheduler 端按请求回复一份完整元数据。
        sock = make_zmq_socket(self._zmq_context, path, SocketType.REQ, bind=False)
        try:
            # 查询同样受连接器超时约束，避免发送线程池被慢 scheduler 长期占满。
            timeout = max(1, int(envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT * 1000))
            sock.setsockopt(SocketOption.SNDTIMEO, timeout)
            sock.setsockopt(SocketOption.RCVTIMEO, timeout)
            # 控制面协议帧：(命令, consumer engine id)；D 侧据此返回自己的 layout。
            ensure_zmq_send(sock, msgspec.msgpack.encode((b"get_meta_msg", params["consumer_engine_id"])), path)
            # 指定结构体类型解码，字段缺失/类型错误会在此直接暴露而不是带毒继续。
            metadata: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
                ensure_zmq_recv(sock, path), type=MooncakeTransferMetadataGroups
            )
        finally:
            # 无论成败都立即关闭 REQ socket；linger=0 不等待未发送缓冲。
            sock.close(linger=0)
        # 防止连到错误的 D engine（地址复用或端口冲突时可能拿到别家元数据）。
        if metadata.engine_id != params["consumer_engine_id"]:
            raise ValueError("Push requires matching D engine metadata")
        # Push 假定每层在 D 上只有一个持久 owner；KVPP 开启后该布局不成立。
        if metadata.use_kv_pp:
            raise ValueError("Push requires KVPP to be disabled on the decode node")
        return metadata

    def _send_done(self, params: dict[str, Any], error: str | None) -> bool:
        """A failed callback never retries the request or retains P source blocks."""
        # 每个 D worker 有独立 completion_address，逐 rank 单独通知。
        path = params["completion_address"]
        sock = None
        try:
            sock = make_zmq_socket(self._zmq_context, path, SocketType.REQ, bind=False)
            # 与 metadata 查询同源超时：D 失联时不能永久阻塞发送线程池。
            timeout = max(1, int(envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT * 1000))
            sock.setsockopt(SocketOption.SNDTIMEO, timeout)
            sock.setsockopt(SocketOption.RCVTIMEO, timeout)
            # 只回传身份字段，D 用它匹配请求并校验来源归属。
            message = {
                key: params[key]
                for key in (
                    "request_id",
                    "producer_engine_id",
                    "producer_rank",
                    "consumer_engine_id",
                    "consumer_rank",
                )
            }
            message.update(
                kind="done",
                # status 由 error 决定；producer_sizes 让 D 推导期望的 P rank 全集。
                status="error" if error else "ok",
                producer_sizes=[self.pp_size, self.pcp_size, self.tp_size],
            )
            if error:
                # 仅失败时附带原因，供 D 侧日志/指标定位。
                message["error"] = error
            # 同步等待 ack：确认 D 已记账后才允许 P 释放源 block。
            ensure_zmq_send(sock, msgspec.msgpack.encode(message), path)
            reply = msgspec.msgpack.decode(ensure_zmq_recv(sock, path))
            # ack 必须回显 request_id，防止并发通知时串包。
            if reply != {"kind": "done_ack", "request_id": params["request_id"]}:
                raise ValueError("Invalid DONE ACK")
            return True
        except Exception:
            # D may have died. Its receive timeout handles a missing DONE.
            # 不重试：D 端接收超时会自行失败，重试反而可能重复记账。
            logger.exception("Failed to notify Push completion for %s at %s", params["request_id"], path)
            return False
        finally:
            # DONE 已同步完成，linger=0 无需等待发送缓冲排空。
            if sock is not None:
                sock.close(linger=0)

    def _prepare_destinations(self, state: SendReqInfo, request: PushSendReqMeta) -> None:
        # params 是所有 rank 共享的请求级参数；每个 rank 只追加 consumer_rank 与完成地址。
        path = make_zmq_path("tcp", request.remote_host, request.remote_port)
        params = dict(
            request_id=request.request_id,
            producer_engine_id=self.engine_id,
            producer_rank=[self.pp_rank, self.pcp_rank, self.tp_rank],
            consumer_engine_id=request.remote_engine_id,
            scheduler_address=path,
            block_ids=request.remote_block_ids,
            num_computed_tokens=request.remote_num_computed_tokens,
            num_external_tokens=request.remote_num_external_tokens,
        )
        # 同一 (D engine, scheduler 地址) 的查询被多个请求复用，减少握手次数。
        key = (request.remote_engine_id, path)
        future = self._remote_metadata.get(key)
        if future is not None and future.done() and (future.cancelled() or future.exception() is not None):
            # Retry discovery for new requests after a transient D failure.
            # 上次查询失败/被取消时丢弃缓存，新请求重新发现；成功结果继续复用。
            future = None
        if future is None:
            assert self._sender_executor is not None
            # 异步查询：start_load_kv 不能阻塞在 D 的元数据 RPC 上。
            future = self._sender_executor.submit(self._get_remote_metadata, params)
            # 缓存 future 而非结果，使并发请求共享同一次在飞查询。
            self._remote_metadata[key] = future
        # 记录 D engine，作为发送线程池串行化与 DONE 归属的键。
        state.consumer_engine_id = request.remote_engine_id
        # 为每个 D worker rank 建独立目标；completion_address 是该 rank 的 DONE 端口。
        for pp, pcp, tp, address in request.remote_worker_addresses:
            rank = (pp, pcp, tp)
            target = dict(params, consumer_rank=list(rank), completion_address=address)
            # metadata_future 由所有 rank 共享，后面只在真正发送时 result() 一次。
            state.destinations[rank] = RemoteReqInfo(target, future)
        # 调度器必须给出至少一个 D worker 地址，否则无法通知完成。
        if not state.destinations:
            raise ValueError("Missing D worker completion endpoints")

    def _get_layer_dcp_sizes(
        self, layer_name: str, remote: MooncakeTransferMetadataGroups, rank: WorkerRank
    ) -> tuple[int, int]:
        """Resolve each peer's sequence sharding independently for this cache."""
        # 常见路径 dcp=1 直接短路，避免为每个请求查 spec 表。
        if self.dcp_size == remote.dcp_size == 1:
            return 1, 1
        # 用 layer_name 在两端各自的 layer_names 中定位下标：两侧 layout 顺序不保证一致。
        spec = self.kv_cache_specs[self.layer_name_to_spec_index[layer_name]]
        pp = remote.metadata_by_pp_rank[rank[0]]
        index = pp.layer_names.index(layer_name)
        # 每侧独立判断该 cache 是否按 DCP 切分，P/D 配置可以不同。
        local_size = self.dcp_size if spec.dcp_sharded else 1
        remote_size = remote.dcp_size if pp.dcp_sharded[index] else 1
        # 环形 cache 的 state page 不按序列切分，视为单副本。
        if is_circular_kv_cache_spec(spec):
            return 1, 1
        if isinstance(spec, AscendSFAIndexerCacheSpec):
            # Packed indexer pages already contain all DCP sequence pieces.
            # packed indexer page 已包含全部 DCP 片，复制尺寸>1 的一侧不再切分。
            if spec.sfa_dcp_replicated_indexer_size > 1:
                local_size = 1
            if pp.indexer_replication_sizes[index] > 1:
                remote_size = 1
        return local_size, remote_size

    def _get_transfer_partition(
        self, layer_name: str, remote: MooncakeTransferMetadataGroups, rank: WorkerRank
    ) -> tuple[int, int, int] | None:
        """Return source/destination head offsets and count, or None for a non-owner."""
        # 返回 (源 head 偏移, 目的 head 偏移, head 数)；None 表示本 P rank 不负责该层/目标。
        local_index = self._layer_indices[layer_name]
        pp = remote.metadata_by_pp_rank[rank[0]]
        # 先确认该层在 D 上存在，否则本 rank 无事可做。
        if layer_name not in pp.layer_names:
            return None
        remote_index = pp.layer_names.index(layer_name)
        # PP -> PCP -> TP 三级索引拿到该 D rank 的元数据；layer_indices 决定它是否持有该层。
        worker = pp.metadata_by_pcp_rank[rank[1]].metadata_by_tp_rank[rank[2]]
        if remote_index not in worker.layer_indices:
            return None
        # 分片尺寸按层判定，不同 cache 类型的 DCP 语义不同。
        local_dcp_size, remote_dcp_size = self._get_layer_dcp_sizes(layer_name, remote, rank)
        spec = self.kv_cache_specs[self.layer_name_to_spec_index[layer_name]]
        # 先以 TP 维度起算；Mamba 分支会再把 PCP 展平进来。
        local_rank = self.tp_rank
        remote_rank = rank[2]
        local_size, remote_size = self.tp_size, remote.tp_size
        if isinstance(spec, MambaSpec):
            # Mamba state 要么整块复制（tp_replicated），要么按 PCP*TP 展开成 head 分片。
            if getattr(spec, "tp_replicated", False):
                # 复制场景只让一个 (PCP,TP) 组合发送，避免多个 rank 重复写同一 state。
                owner = (rank[2] * remote.pcp_size + rank[1]) % (self.tp_size * self.pcp_size)
                return (0, 0, 1) if self.tp_rank * self.pcp_size + self.pcp_rank == owner else None
            # 非复制场景把 TP 与 PCP 展平成同一坐标系，再按整数比配对分片。
            local_rank = self.tp_rank * self.pcp_size + self.pcp_rank
            remote_rank = rank[2] * remote.pcp_size + rank[1]
            local_size *= self.pcp_size
            remote_size *= remote.pcp_size
            larger, smaller = max(local_size, remote_size), min(local_size, remote_size)
            if larger % smaller:
                raise ValueError("Mamba P/D PCP*TP sizes must have an integer ratio")
            ratio = larger // smaller
            # 小的一侧一个分片由大的一侧连续 ratio 个 rank 中的第几个提供。
            matched = (
                local_rank // ratio == remote_rank if local_size >= remote_size else remote_rank // ratio == local_rank
            )
            return (0, 0, 1) if matched else None
        # MLA/环形 cache 以整页为单位：不切 head，只决定由哪个 P 副本提供整页。
        whole = isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)) or is_circular_kv_cache_spec(spec)
        if whole:
            # Registration exposes each KVPP target layer only on its persistent owner.
            # That owner supplies the full page to every destination holding the layer.
            # KVPP 只把该层注册在持久 owner 上，owner 负责给所有持有该层的目的 rank 发整页。
            if layer_name in self.kvpp_layer_owners:
                return (0, 0, 1)
            # Choose one complete P DCP group per D worker. Every source shard
            # in that group may contribute; other groups are redundant copies.
            # 每个 D worker 选一个完整 P DCP 组；同组内任一 source shard 都可提供数据。
            replicas = self.tp_size * self.pcp_size // local_dcp_size
            owner = (rank[2] * remote.pcp_size + rank[1]) % replicas
            local_group = (self.tp_rank * self.pcp_size + self.pcp_rank) // local_dcp_size
            return (0, 0, 1) if local_group == owner else None
        # 其他 spec 未定义 Push 语义，显式失败而不是猜布局。
        if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
            raise ValueError(f"Unsupported Push cache spec: {type(spec).__name__}")
        # 普通 attention 的 DCP 切分尚未实现，避免静默写错地址。
        if local_dcp_size > 1 or remote_dcp_size > 1:
            raise ValueError(f"Push DCP does not support cache spec {type(spec).__name__}")
        # 非 whole 布局要求 PCP rank 对齐，否则两端逻辑页不对应。
        if self.pcp_rank != rank[1] % self.pcp_size:
            return None
        # 第一维就是该 cache 的 head 数；两端各自取，后面用它算覆盖区间。
        local_heads = self.transfer_metadata.block_shapes[local_index][0][0]
        remote_heads = pp.block_shapes[remote_index][0][0]
        # 用两端 (head 数 * 副本数) 校验总 head 一致，兼容 P/D TP 不等的场景。
        totals = {heads * size for heads, size in ((local_heads, local_size), (remote_heads, remote_size)) if heads > 1}
        if len(totals) > 1:
            raise ValueError("Inconsistent P/D attention head counts")
        total_heads = next(iter(totals), min(local_size, remote_size))
        # 要求 TP/head 能整除对齐，否则无法把 head 区间精确映射到对端 rank。
        if max(total_heads, local_size) % min(total_heads, local_size) or max(total_heads, remote_size) % min(
            total_heads, remote_size
        ):
            raise ValueError("Unsupported attention head partition")
        # Where TP exceeds KV heads, choose only one P replica for each head.
        # TP 超过 KV head 时，一个 head 对应多个 P 副本，只取一份避免重复写。
        replicas = max(1, local_size // total_heads)
        if local_rank % replicas != remote_rank % replicas:
            return None
        # 把 rank/副本映射成 head 起点，再对两个区间求交。
        local_start = local_rank // replicas * local_heads
        remote_start = remote_rank // max(1, remote_size // total_heads) * remote_heads
        start, end = max(local_start, remote_start), min(local_start + local_heads, remote_start + remote_heads)
        # 返回两端 head 区间交集；空交集表示本 rank 无需传输。
        return (start - local_start, start - remote_start, end - start) if start < end else None

    # 把一个 (请求, D rank, 层) 转成具体 block 列表；None 表示当前进度下无需发送。
    def _build_layer_transfer_request(
        self, request_id: str, state: SendReqInfo, destination: RemoteReqInfo, layer_name: str
    ) -> tuple[LayerTransferRequest, Any] | None:
        # 本 step 快照提供本地 block 表与 prompt 总长。
        meta = state.metadata
        assert meta is not None
        params = destination.transfer_params
        # available 是本层已 ready 的 token 上界；end 取它与 D 侧期望范围的较小值。
        available, event = state.available_layers[layer_name]
        end = min(available, params["num_computed_tokens"] + params["num_external_tokens"])
        # 从上次已发送位置续传；默认从 D 已计算位置开始。
        start = destination.sent_tokens.get(layer_name, params["num_computed_tokens"])
        # 没有新增数据可发，返回 None 让调用方跳过。
        if start >= end:
            return None
        # builder 只会在 metadata 已就绪的目标上调用。
        assert destination.metadata_future is not None
        # 调用方通常已确认 done()；共享层路径允许在此同步等待 layout 返回。
        remote = destination.metadata_future.result()
        # 远端 layout 的 PP 分组；consumer_rank[0] 是目标 PP rank。
        pp = remote.metadata_by_pp_rank[params["consumer_rank"][0]]
        # 两端各自的下标用于索引 block 表与 scale 表，顺序不保证一致。
        local_index = self._layer_indices[layer_name]
        remote_index = pp.layer_names.index(layer_name)
        # spec 决定 block 展开方式：Mamba/环形 state/普通 kernel block。
        spec = self.kv_cache_specs[self.layer_name_to_spec_index[layer_name]]
        # 只有 ready 到 prompt 末尾才允许发送 final-only 类型。
        final = available >= meta.num_prompt_tokens
        # Mamba state、环形 cache、滑窗只需要最终态，中间态发送没有意义。
        final_only = (
            isinstance(spec, MambaSpec)
            or is_circular_kv_cache_spec(spec)
            or getattr(spec, "sliding_window", None) is not None
        )
        # 非最终态直接跳过，等该层推进到 prompt 末尾再发。
        if final_only and not final:
            return None
        # 取该层所属 group 的 block 表；两端 group 顺序可能不同。
        local_blocks = meta.local_block_ids[self.transfer_metadata.group_indices[local_index]]
        remote_blocks = params["block_ids"][pp.group_indices[remote_index]]
        local_ids: list[int]
        remote_ids: list[int]
        if isinstance(spec, MambaSpec):
            # Mamba 只传最后一块 state（含 conv/ssm），不能按 token 区间切。
            local_ids = [local_blocks[-1]]
            remote_ids = [remote_blocks[-1]]
            if not local_ids[0] or not remote_ids[0]:
                # state 可能尚未分配（0），继续写会破坏另一端内存。
                raise ValueError("Required Mamba state block is not resident")
        elif is_circular_kv_cache_spec(spec):
            # 环形 cache 每请求只有 1 个逻辑块，按 scale 展开成物理块。
            if len(local_blocks) != 1 or len(remote_blocks) != 1:
                raise ValueError("Circular Push requires one state block per request")
            local_scale = self.transfer_metadata.block_size_scales[local_index][0]
            remote_scale = pp.block_size_scales[remote_index][0]
            # 两端物理页数必须相等，否则环形推进节奏会错位。
            if local_scale != remote_scale:
                raise ValueError("Circular Push requires equal P/D physical block counts")
            local_ids = [local_blocks[0] * local_scale + i for i in range(local_scale)]
            remote_ids = [remote_blocks[0] * remote_scale + i for i in range(remote_scale)]
        else:
            # 普通 attention：按 kernel block 对齐展开 token 区间。
            local_scale = self.transfer_metadata.block_size_scales[local_index][0]
            remote_scale = pp.block_size_scales[remote_index][0]
            # scale 是逻辑页到物理 kernel block 的倍率，相除得到 kernel 粒度。
            block_size = self.transfer_metadata.layer_block_sizes[local_index] // local_scale
            # 两端 kernel block 必须同大小，否则 token->block 映射不一致。
            if block_size != pp.layer_block_sizes[remote_index] // remote_scale:
                raise ValueError("Push requires equal P/D kernel block sizes")
            # 该层各自的 DCP 切分尺寸，决定哪些 stripe 归本 rank 负责。
            local_dcp_size, remote_dcp_size = self._get_layer_dcp_sizes(
                layer_name, remote, tuple(params["consumer_rank"])
            )
            # 只有 dcp>1 才需要区分 stripe，否则本地恒为 0 号。
            local_dcp_rank = self.dcp_rank if local_dcp_size > 1 else 0
            _, remote_pcp_rank, remote_tp_rank = params["consumer_rank"]
            # 远端把 TP/PCP 展平后映射到 DCP rank，与本地 stripe 对齐。
            remote_worker_rank = remote_tp_rank * remote.pcp_size + remote_pcp_rank
            remote_dcp_rank = worker_rank_to_dcp_rank(remote_worker_rank, remote.pcp_size, remote_dcp_size)
            # interleave 是 DCP 在页内的切分粒度。
            local_interleave = self.transfer_metadata.cp_kv_cache_interleave_size
            remote_interleave = pp.cp_kv_cache_interleave_size
            # DCP 交错必须能被 kernel block 整除且能划分页大小，否则地址计算无意义。
            for side, size, interleave, page_size in (
                ("P", local_dcp_size, local_interleave, self.transfer_metadata.layer_block_sizes[local_index]),
                ("D", remote_dcp_size, remote_interleave, pp.layer_block_sizes[remote_index]),
            ):
                if size > 1 and (interleave <= 0 or interleave % block_size or page_size % interleave):
                    raise ValueError(f"Push DCP interleave must align to kernel blocks and divide the {side} page size")
            # 非最终层只发完整 kernel block，避免跨 step 写半块。
            if not final:
                end = end // block_size * block_size
            # 对齐后没有完整块可发。
            if end <= start:
                return None
            if final_only:
                # Window tables retain logical positions, including null slots.
                # 滑窗只保留最近窗口，按 num_retained_tokens 收缩起点。
                start = max(start, end - getattr(spec, "num_retained_tokens", spec.sliding_window - 1) - 1)
            # 按 block 粒度确定索引范围；end 向上取整覆盖尾部残块。
            first, last = start // block_size, (end + block_size - 1) // block_size
            local_ids, remote_ids = [], []
            # 逐 kernel block 求交：两端 DCP 归属与页大小可能不同，不能简单 zip。
            for index in range(first, last):
                local_kernel_index = remote_kernel_index = index
                # Intersect both peers' ownership within this layer's ready
                # range. Their interleaves and logical page sizes may differ.
                if local_dcp_size > 1:
                    # 不属于本 DCP rank 的 stripe 直接跳过，stripe 内重排回本地 kernel 下标。
                    stripe, offset = divmod(index * block_size, local_interleave)
                    if stripe % local_dcp_size != local_dcp_rank:
                        continue
                    local_kernel_index = (stripe // local_dcp_size * local_interleave + offset) // block_size
                if remote_dcp_size > 1:
                    # 远端按自己的 interleave/DCP 尺寸独立过滤与重排。
                    stripe, offset = divmod(index * block_size, remote_interleave)
                    if stripe % remote_dcp_size != remote_dcp_rank:
                        continue
                    remote_kernel_index = (stripe // remote_dcp_size * remote_interleave + offset) // block_size
                # 越界说明 block 表未覆盖 ready token 区间，属于状态不一致。
                if local_kernel_index // local_scale >= len(local_blocks) or remote_kernel_index // remote_scale >= len(
                    remote_blocks
                ):
                    raise ValueError("Push block tables do not cover the ready token range")
                # 物理页 = 逻辑 block * scale + 页内偏移。
                local_block = local_blocks[local_kernel_index // local_scale]
                remote_block = remote_blocks[remote_kernel_index // remote_scale]
                if final_only and remote_block == 0:
                    # 滑窗未命中的空槽位可以跳过，不算错误。
                    continue
                if local_block == 0 or remote_block == 0:
                    # 非滑窗场景 block=0 代表未驻留，继续写会污染内存。
                    raise ValueError("Required Push block is not resident")
                local_ids.append(local_block * local_scale + local_kernel_index % local_scale)
                remote_ids.append(remote_block * remote_scale + remote_kernel_index % remote_scale)
        # An empty DCP stripe still advances this destination's processed range.
        # Keep its event/future so completion follows the same WRITE ordering.
        # 空 stripe 仍返回请求：推进 sent_tokens，并让 event/future 参与完成排序。
        return LayerTransferRequest(request_id, tuple(local_ids), tuple(remote_ids), start, end), event

    # 普通 attention 的地址展开：把 block id 与 base_addr/stride/lens 拼成 uint64 数组。
    def _build_attention_transfer_arrays(
        self,
        batch: LayerTransferBatch,
        local_index: int,
        remote_index: int,
        pp: Any,
        worker: Any,
        spec: Any,
    ) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
        # partition 决定本 rank 负责的 head 区间；调用方已保证它不是 None。
        partition = self._get_transfer_partition(batch.layer_name, batch.remote_metadata, batch.remote_rank)
        assert partition is not None
        local_offset, remote_offset, heads = partition
        # whole 表示整页传输（不按 head 切）；否则 offset 是 head 偏移。
        whole = isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)) or is_circular_kv_cache_spec(spec)
        # 本地元数据别名，后面频繁访问 base_addr/stride/lens。
        local = self.transfer_metadata

        # 两端 block 数必须一一对应，否则地址数组会错位。
        for req in batch.requests:
            if len(req.local_block_ids) != len(req.remote_block_ids):
                raise ValueError("P/D block counts differ")
        # Reuse the request-ordered uint64 block arrays across cache components.
        # 两段数组按请求顺序摊平，后续每个 cache 组件用同一份 block 数组广播。
        local_blocks = np.fromiter((block for req in batch.requests for block in req.local_block_ids), dtype=np.uint64)
        remote_blocks = np.fromiter(
            (block for req in batch.requests for block in req.remote_block_ids), dtype=np.uint64
        )

        # 每个 cache 组件各产出一组 chunk，最后统一 concat 成一次 WRITE。
        src_chunks: list[npt.NDArray[np.uint64]] = []
        dst_chunks: list[npt.NDArray[np.uint64]] = []
        length_chunks: list[npt.NDArray[np.uint64]] = []
        # 一层可能有多个 cache 组件（K/V、indexer、conv/ssm），逐组件拼地址。
        for cache_index, (local_addr, remote_addr) in enumerate(
            zip(local.kv_caches_base_addr[local_index], worker.kv_caches_base_addr[remote_index], strict=True)
        ):
            # 页长按字节计；非整页时下一步再除以 head 数得到单 head 切片。
            local_len = local.block_lens[local_index][cache_index]
            remote_len = pp.block_lens[remote_index][cache_index]
            if not whole:
                # 非整页时除以 head 数，得到单 head 的字节长度。
                local_len //= local.block_shapes[local_index][cache_index][0]
                remote_len //= pp.block_shapes[remote_index][cache_index][0]
            # 两端切片长度必须一致，否则一次 WRITE 会读到错误范围。
            if local_len != remote_len:
                raise ValueError("P/D cache slice lengths differ")
            # 本层没有待发 block（全部已发），跳过该组件。
            if not local_blocks.size:
                continue
            # 源地址 = base + head_offset*len + block_id*stride。
            src_chunks.append(
                local_blocks * np.uint64(local.block_strides[local_index][cache_index])
                + np.uint64(local_addr + local_offset * local_len)
            )
            # 目的地址用 D 的 stride 与偏移，两端地址空间完全独立。
            dst_chunks.append(
                remote_blocks * np.uint64(pp.block_strides[remote_index][cache_index])
                + np.uint64(remote_addr + remote_offset * remote_len)
            )
            # 每个 block 传 len*heads 字节，与地址数组等长。
            length_chunks.append(np.full(local_blocks.size, local_len * heads, dtype=np.uint64))
        # concat 把多组件数组合并成一次 WRITE 的扁平参数。
        return concat_uint64_chunks(src_chunks), concat_uint64_chunks(dst_chunks), concat_uint64_chunks(length_chunks)

    # 【阅读提示】单层同步 WRITE：
    # - 本地/远端按 layer_name 找到对应位置；
    # - Mamba 走 _append_mamba_transfer_addresses，普通 attention 走
    #   _build_attention_transfer_arrays；
    # - batch.event.synchronize() 后调用 batch_transfer_sync_write。
    def _execute_layer_transfer(self, batch: LayerTransferBatch) -> str | None:
        # Backend contract: synchronous WRITE returns only after host/device
        # accesses finish, including on failure. The connector waits for this
        # return before notifying D or allowing source blocks to be reused.
        # 该函数在线程池中运行；返回值 None 表示成功，字符串表示失败原因。
        try:
            # 用 layer_name 在本地注册表与远端 layout 各自定位，顺序不保证一致。
            local_index = self._layer_indices[batch.layer_name]
            remote = batch.remote_metadata
            # 远端按 PP 分组；worker 是该 D rank 的 TP 级地址表。
            pp = remote.metadata_by_pp_rank[batch.remote_rank[0]]
            remote_index = pp.layer_names.index(batch.layer_name)
            worker = pp.metadata_by_pcp_rank[batch.remote_rank[1]].metadata_by_tp_rank[batch.remote_rank[2]]
            # spec 类型决定走 Mamba state 还是 attention 地址展开。
            spec = self.kv_cache_specs[self.layer_name_to_spec_index[batch.layer_name]]
            if isinstance(spec, MambaSpec):
                # helper 通过 list 就地追加地址/长度，先准备三个输出容器。
                src_list: list[int] = []
                dst_list: list[int] = []
                length_list: list[int] = []
                # Mamba 分支复用 Pull 的地址 helper，保持两端计算公式一致。
                self._append_mamba_transfer_addresses(
                    spec,
                    batch.remote_rank[1],
                    batch.remote_rank[2],
                    remote.tp_size,
                    # 传入 layer 下标对与每请求 block 列表，helper 内部处理 PCP/TP 投影。
                    {
                        (local_index, remote_index): [
                            (req.request_id, list(req.local_block_ids), list(req.remote_block_ids))
                            for req in batch.requests
                        ]
                    },
                    pp,
                    src_list,
                    dst_list,
                    length_list,
                )
                # helper 以 Python list 追加，最后统一转 uint64 数组。
                src_addrs = as_uint64_transfer_array(src_list)
                dst_addrs = as_uint64_transfer_array(dst_list)
                lengths = as_uint64_transfer_array(length_list)
            else:
                # attention 分支：head 分片 + block stride 展开，直接产出 numpy 数组。
                src_addrs, dst_addrs, lengths = self._build_attention_transfer_arrays(
                    batch, local_index, remote_index, pp, worker, spec
                )
            # 必须等计算流写完这些 KV 才能 WRITE；event 由 save_kv_layer 记录。
            batch.event.synchronize()
            # 空数组表示本层/本 rank 没有数据，跳过调用避免空传输。
            if src_addrs.size:
                # TE session 由 D worker 的 IP:rpc_port 标识，逐 rank 独立。
                session = f"{worker.local_ip}:{worker.te_rpc_port}"
                ret = batch_transfer_sync_write(self.engine, session, src_addrs, dst_addrs, lengths)
                if ret < 0:
                    # 负返回是 TE 失败码；错误串随后随 DONE 回传 D。
                    return f"Mooncake WRITE failed: session={session}, ret={ret}"
        except Exception as exc:
            # 任何异常都转成字符串返回，避免线程池 Future 把异常抛到回收路径之外。
            return str(exc) or type(exc).__name__
        # None 表示成功，_process_sending_requests 据此推进 sent_tokens。
        return None

    # 唯一的 WRITE 提交入口：回收已完成 future、提交新 batch；DONE 由 _send_completions 负责。
    def _process_sending_requests(
        self,
        wait: bool = False,
        *,
        layer_hook: bool = False,
        force: bool = False,
        wait_for_metadata: bool = False,
    ) -> None:
        """Collect WRITE results and submit ready layers; never send DONE here."""
        # 重建待回收列表：未完成的 batch 原样保留到下次调用。
        pending = []
        # 非 wait 模式只回收已完成的 future；未完成的留到 step 末统一 drain。
        for batch, future in self._pending_sends:
            if not wait and not future.done():
                # 还有在飞任务，保留 (batch, future) 稍后再收。
                pending.append((batch, future))
                continue
            try:
                error = future.result()
            except Exception as exc:
                # Future 可能携带线程池内部异常（如 device 不可用），统一转错误字符串。
                error = str(exc) or type(exc).__name__
            if error:
                # 失败只记日志；错误随后写回请求账本并随 DONE 传给 D。
                logger.error(
                    "Push transfer failed: layer=%s, rank=%s, error=%s", batch.layer_name, batch.remote_rank, error
                )
            # 回到批次里每个请求：撤销 pending 标记，并推进已发送位置。
            for req in batch.requests:
                state = self._reqs_send_state[req.request_id]
                destination = state.destinations[batch.remote_rank]
                # 层结束才允许同层再次入队（例如滑窗下一 step 继续推进）。
                destination.pending_layers.remove(batch.layer_name)
                if error:
                    state.error = error
                else:
                    # 记录到 end_token，下一轮从该位置续传。
                    destination.sent_tokens[batch.layer_name] = req.end_token
        # 只保留未完成批次，避免列表无限增长。
        self._pending_sends = pending
        # 丢弃已完成 future；空列表也删除，保持“engine 是否空闲”的语义。
        self._sending_futures = {
            engine_id: unfinished
            for engine_id, futures in self._sending_futures.items()
            if (unfinished := [future for future in futures if not future.done()])
        }
        # 同一 (engine, rank, layer, event) 的请求合并成一次 WRITE，减少 RPC 次数。
        batches: dict[
            tuple[str, WorkerRank, str, int],
            tuple[MooncakeTransferMetadataGroups, Any, list[LayerTransferRequest]],
        ] = {}
        # A free engine flushes every ready layer accumulated while it was busy.
        # The last layer and the step boundary bypass this submission gate.
        # 层 hook 只推进本 step 活跃请求；step 边界遍历全部在途请求。
        request_ids = self._prefilling_request_ids if layer_hook else self._reqs_send_state
        # 只有 wait 模式才做超时判定，避免逐层读时钟。
        now = time.monotonic() if wait else 0
        # 逐请求推进：先判超时，再按 engine 闸门与目标状态决定是否发送。
        for request_id in request_ids:
            state = self._reqs_send_state[request_id]
            # Metadata/WRITE waits may have crossed the request's deadline.
            # 超时后置错误，本 pass 只做 drain，不再发新数据。
            if wait and state.error is None and now - state.start_time > envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT:
                state.error = "Push transfer timed out"
            # 没有 metadata 说明请求尚未安装，等下一 step。
            if state.error or state.metadata is None:
                continue
            assert state.consumer_engine_id is not None
            # 同一 D engine 已有在飞传输时不并发，防止 TE session 争用。
            if not (wait or force) and state.consumer_engine_id in self._sending_futures:
                continue
            # 逐 D rank 推进；已提交 completion 的目标不再处理。
            for rank, destination in state.destinations.items():
                if state.error or destination.completion is not None:
                    continue
                assert destination.metadata_future is not None
                # Shared sources wait for discovery while their slot is valid.
                # 共享槽位在 hook 期间必须拿到 layout，否则无法在槽位失效前发出。
                if not wait_for_metadata and not destination.metadata_future.done():
                    continue
                try:
                    # 这里才真正解 future；失败会落到下面的 except。
                    remote = destination.metadata_future.result()
                    # 首次解出 metadata 时校验地址表覆盖完整拓扑。
                    if state.expected_ranks is None:
                        expected = {
                            (pp, pcp, tp)
                            for pp in range(remote.pp_size)
                            for pcp in range(remote.pcp_size)
                            for tp in range(remote.tp_size)
                        }
                        if set(state.destinations) != expected:
                            # 缺失 rank 会让 D 永远等不到 DONE，必须显式失败。
                            raise ValueError("D worker endpoints do not match its topology")
                        state.expected_ranks = expected
                    # 预计算本 rank 负责的层，后续每 step 只遍历这些。
                    if destination.required_layers is None:
                        destination.required_layers = {
                            name
                            for name in self._layer_indices
                            if self._get_transfer_partition(name, remote, rank) is not None
                        }
                    # 只发 ready 且非 pending 的层；已发到 end 的层由 builder 返回 None。
                    for layer_name in state.available_layers:
                        if layer_name not in destination.required_layers or layer_name in destination.pending_layers:
                            continue
                        task = self._build_layer_transfer_request(request_id, state, destination, layer_name)
                        if task is not None:
                            # builder 可能因进度/对齐返回 None，跳过即可。
                            request, event = task
                            # 用 id(event) 区分不同 fence：同一层不同 step 的 event 不同，不能合并。
                            key = (state.consumer_engine_id, rank, layer_name, id(event))
                            # 同一 batch 累积多个请求的 block 片段。
                            entry = batches.setdefault(key, (remote, event, []))
                            entry[2].append(request)
                            # 入队即算 pending，防止本 step 后续 hook 重复提交。
                            destination.pending_layers.add(layer_name)
                except Exception as exc:
                    # 单个目标/层计算失败只标记该请求，不影响其他请求。
                    state.error = str(exc) or type(exc).__name__
                    logger.exception("Failed to prepare Push transfer %s", request_id)
        for (engine_id, rank, layer_name, _), (remote, event, requests) in batches.items():
            # A later layer/destination may have failed while building this pass.
            # 提交前再过滤：本 pass 中其他层可能已把请求置错。
            active = []
            for req in requests:
                state = self._reqs_send_state[req.request_id]
                if state.error is None:
                    active.append(req)
                else:
                    # 被剔除的请求要撤销 pending 标记，否则 completion 永远等不到。
                    state.destinations[rank].pending_layers.remove(layer_name)
            if active:
                batch = LayerTransferBatch(layer_name, rank, remote, tuple(active), event)
                assert self._sender_executor is not None
                # 提交到固定 device 的发送线程池；真正 WRITE 在工作线程执行。
                future = self._sender_executor.submit(self._execute_layer_transfer, batch)
                # pending_sends 服务 drain，sending_futures 服务 engine 并发闸门。
                self._pending_sends.append((batch, future))
                self._sending_futures.setdefault(engine_id, []).append(future)

    def _send_done_after_transfers(self, params: dict[str, Any], error: str | None, transfers: list[Future]) -> bool:
        # This task is submitted after all its dependencies. Its Future includes
        # the notification itself, unlike a WRITE Future's add_done_callback.
        # 在依赖全部结束后才执行：任一 WRITE 失败都把 error 带给 D，但 DONE 本身一定发出。
        for future in transfers:
            try:
                transfer_error = future.result()
            except Exception as exc:
                # WRITE 线程池内部异常同样视为传输失败。
                transfer_error = str(exc) or type(exc).__name__
            # error 一旦确定就不再被后续成功覆盖。
            error = error or transfer_error
        return self._send_done(params, error)

    def _send_completions(self) -> None:
        """Queue DONE after a request's complete set of submitted WRITEs."""
        # 只有某请求对某 D rank 的 required_layers 全部达到 end 时才发 DONE。
        transfers_by_request: dict[str, list[Future]] = {}
        pending_by_request: dict[str, dict[WorkerRank, dict[str, int]]] = {}
        # 收集本请求仍挂着的 WRITE future，作为 DONE 的依赖。
        for batch, future in self._pending_sends:
            for request in batch.requests:
                transfers_by_request.setdefault(request.request_id, []).append(future)
                # 同时记录在飞请求覆盖到的 token，完成判定要把它们算进去。
                pending_tokens = pending_by_request.setdefault(request.request_id, {})
                pending_tokens.setdefault(batch.remote_rank, {})[batch.layer_name] = request.end_token
        # 遍历所有在途请求；目标已提交 completion 的直接跳过。
        for request_id, state in self._reqs_send_state.items():
            transfers = transfers_by_request.get(request_id, [])
            pending_tokens = pending_by_request.get(request_id, {})
            for rank, destination in state.destinations.items():
                if destination.completion is not None:
                    continue
                pending = pending_tokens.get(rank, {})
                # D 期望的 token 上界来自调度器转发的 D 侧分配快照，两端用同一基准。
                end = (
                    destination.transfer_params["num_computed_tokens"]
                    + destination.transfer_params["num_external_tokens"]
                )
                # 每层取已发送与在飞进度的较大值，全部 >= end 才算齐。
                complete = destination.required_layers is not None and all(
                    max(destination.sent_tokens.get(layer, -1), pending.get(layer, -1)) >= end
                    for layer in destination.required_layers
                )
                if state.error or complete:
                    assert self._sender_executor is not None
                    # 把 DONE 与它依赖的 future 打包成任务，保证 DONE 晚于最后一次 WRITE。
                    destination.completion = self._sender_executor.submit(
                        self._send_done_after_transfers, destination.transfer_params, state.error, transfers
                    )

    def _submit_shared_layer_writes(self, shared_names: list[str]) -> None:
        # Wait for D metadata and submit WRITEs while this layer still owns the slot.
        # 强制模式 + 等 metadata：共享槽位即将复用，必须在失效前把本层发出去。
        self._process_sending_requests(layer_hook=True, force=True, wait_for_metadata=True)
        # Remove shared entries so later hooks cannot send from a reused slot.
        # 从 available_layers 删除，后续 hook 不会再从已被复用的槽位取数。
        for request_id in self._prefilling_request_ids:
            available_layers = self._reqs_send_state[request_id].available_layers
            for name in shared_names:
                available_layers.pop(name, None)

    def wait_for_layer_reuse(self, layer_idx: int) -> None:
        # The source layer submits its WRITEs before the store's save completion.
        # Push removes them from the pending list only after they finish.
        # layer_idx 是本 stage 的层号；只等属于该共享槽位的批次。
        wait_futures(
            future
            for batch, future in self._pending_sends
            if self._shared_layer_indices.get(batch.layer_name) == layer_idx
        )

    # 【阅读提示】每层 attention 写完后调用：
    # 记录 NPU event 表示该层可读；共享层立即提交；最后一层触发 completion 检查。
    # 注意这里只提交任务，真正 drain 在 wait_for_save。
    def save_kv_layer(self, layer_name: str) -> None:
        # 非 producer 或本 step 没有活跃请求时无需记录 event。
        if not self.kv_transfer_config.is_kv_producer or not self._prefilling_request_ids:
            return
        # forward_context 别名没有映射时（非 KV 层）直接忽略。
        layer_index = self._layer_index_by_name.get(layer_name)
        if layer_index is None:
            return
        # Share one fence across the physical layer's caches and requests.
        # 同一物理层的所有 cache 名共享一个 event，避免逐组件 record。
        layer_names = self._layer_names_by_index[layer_index]
        # 这些 cache 与 AscendStore 共享 buffer，需要在槽位复用前单独提交。
        shared_names = [name for name in layer_names if name in self._shared_layer_indices]
        # 延迟创建：只有确实有新 token 时才付 record 的代价。
        event = None
        # 只推进本 step 活跃且未出错的请求。
        for request_id in self._prefilling_request_ids:
            state = self._reqs_send_state[request_id]
            if state.error:
                continue
            assert state.metadata is not None
            # 本层可用的 token 上界 = 已计算 + 本 step 调度。
            end = state.metadata.num_computed_tokens + state.metadata.num_scheduled_tokens
            for cache_name in layer_names:
                # 仅当新 end 超过记录值才更新，保持单调推进。
                if state.available_layers.get(cache_name, (-1, None))[0] < end:
                    if event is None:
                        event = torch.npu.Event()
                        # record 在计算流上插 fence；synchronize 时保证该层 attention 已完成。
                        event.record()
                    # 每个 cache 名记 (end, event)，发送时据此判断是否 ready。
                    state.available_layers[cache_name] = end, event
        # 单 namespace 时用最大层号判定最后执行层；多 namespace 时为 None。
        last_layer = layer_index == self._last_layer_index
        if shared_names and event is not None:
            # 共享槽位必须立即提交，否则下一次 AscendStore save 会覆盖 buffer。
            self._submit_shared_layer_writes(shared_names)
        elif last_layer or event is not None:
            # 普通层在最后层或本层有新数据时提交；中间层也提交以流水化传输。
            self._process_sending_requests(layer_hook=True, force=last_layer)
        if last_layer:
            # 最后层提交后检查 DONE 条件，提前触发可减少 step 末等待。
            self._send_completions()

    # 【阅读提示】step 末的发送屏障：
    # 1) 补发没有命名 hook 的层（Mamba/aux）；
    # 2) 等所有 metadata 查询完成；
    # 3) drain pending sends；
    # 4) 发送 DONE 并等待 completion。
    # P 正常完成返回前必须走完这里，否则源 block 可能被回收。
    def wait_for_save(self) -> None:
        # 没有在途请求时无事可做（例如纯 decode step）。
        if not self.kv_transfer_config.is_kv_producer or not self._reqs_send_state:
            return
        # Includes cancelled requests and connector-only steps. Check deadlines
        # at the step boundary instead of on every layer hook.
        # 统一取一次时钟，所有请求用同一基准。
        now = time.monotonic()
        # 超时在 step 边界统一判定，避免逐层读时钟。
        for state in self._reqs_send_state.values():
            if state.error is None and now - state.start_time > envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT:
                state.error = "Push transfer timed out"
        # End-of-forward fallback for Mamba/auxiliary caches without named hooks.
        # Mamba/aux cache 没有 forward hook，只能在 forward 结束后统一标记到 end。
        event = None
        # 与 save_kv_layer 相同的推进逻辑，但要跳过已由共享层处理的 cache。
        for request_id in self._prefilling_request_ids:
            state = self._reqs_send_state[request_id]
            if state.error:
                continue
            # 活跃请求一定有 metadata；缺失说明状态机被破坏。
            assert state.metadata is not None
            # 本 step 的 token 上界。
            end = state.metadata.num_computed_tokens + state.metadata.num_scheduled_tokens
            # 只为没有 hook 记录的层补 event。
            for layer_name in self._layer_indices:
                # 共享层已在 hook 中提交，不能再等 forward 结束。
                if layer_name in self._shared_layer_indices:
                    continue
                if state.available_layers.get(layer_name, (-1, None))[0] < end:
                    if event is None:
                        event = torch.npu.Event()
                        # 一个 event 覆盖本 step 所有补齐层。
                        event.record()
                    state.available_layers[layer_name] = end, event
        # A late metadata query must not leave this step's KV unsent when core
        # handles normal completion and immediately releases the source blocks.
        # 必须等所有查询落地：否则 core 释放 block 后这些数据永远发不出去。
        wait_futures(
            {
                dest.metadata_future
                for state in self._reqs_send_state.values()
                if state.error is None
                for dest in state.destinations.values()
                if dest.completion is None and dest.metadata_future is not None
            }
        )
        # 回收并提交本 step 剩余 ready 层。
        self._process_sending_requests(wait=True)
        # Drain tasks just submitted above before the next step can overwrite
        # window/state pages or the scheduler can recycle any source blocks.
        # 循环 drain：提交过程中可能又产生新 batch（多 rank/多层）。
        while self._pending_sends:
            self._process_sending_requests(wait=True)
        # 覆盖没有走到最后层的请求，以及取消/失败请求。
        self._send_completions()
        # 等 DONE 真正送达 D（含 ack），之后才能允许 P block 回收。
        wait_futures(
            dest.completion
            for state in self._reqs_send_state.values()
            for dest in state.destinations.values()
            if dest.completion is not None
        )
        # 清空本 step 活跃集合，下一 step 由 start_load_kv 重建。
        self._prefilling_request_ids = ()

    def maybe_raise_thread_error(self) -> None:
        # D 侧监听线程异常必须上升到调度器，否则 DONE 永不消费，请求会挂到超时。
        thread = self._decode_listener_thread
        if thread is not None and thread.error is not None:
            raise RuntimeError("Push completion listener failed") from thread.error

    # 每个 step 由 vLLM 调用：P 侧回收已完成请求，D 侧汇总 DONE 结果。
    def get_transfer_results(self) -> KVConnectorTransferResults:
        self.maybe_raise_thread_error()
        # 复用 vLLM 的结果容器：完成/失败 request id 分别累加。
        results = KVConnectorTransferResults()
        if self.kv_transfer_config.is_kv_producer:
            # P 侧完成条件：推理已结束 + 每个目标无 pending 层 + DONE future 已结束。
            for request_id, send_state in list(self._reqs_send_state.items()):
                if send_state.inference_finished and all(
                    not dest.pending_layers and dest.completion is not None and dest.completion.done()
                    for dest in send_state.destinations.values()
                ):
                    # 只上报本 step 已完成的本地 id，并移出账本防止重复上报。
                    results.finished_sending.add(send_state.local_request_id)
                    del self._reqs_send_state[request_id]
        else:
            # D 侧消费监听线程与早到缓存投递的结果。
            while True:
                try:
                    kind, request_id, payload = self._result_queue.get_nowait()
                except queue.Empty:
                    # 非阻塞排空队列，单次调用只处理当前已有消息。
                    break
                # 已完成请求的迟到消息直接丢弃。
                if request_id in self._finished_requests:
                    continue
                state = self._reqs_recv_state.get(request_id)
                if state is None:
                    # Proxy may dispatch P before D's allocation metadata reaches
                    # this worker. Preserve early DONE, deduplicated by source.
                    # 早到消息按来源去重后缓存，等 start_load_kv 安装请求后回放。
                    pending = self._pending_completions.setdefault(request_id, {})
                    # 同一 P rank 的重复 DONE 只保留最后一份。
                    source_key = (
                        payload["producer_engine_id"],
                        tuple(payload["producer_sizes"]),
                        tuple(payload["producer_rank"]),
                        payload["status"],
                    )
                    pending[source_key] = payload
                    continue
                if kind in ("failed", "virtual"):
                    # 控制面结果直接终结请求，不参与 rank 计数。
                    results.finished_recving.add(state.request_id)
                    if kind == "failed":
                        results.failed_recving.add(state.request_id)
                    self._finished_requests[request_id] = True
                    del self._reqs_recv_state[request_id]
                    continue
                # 首个 DONE 携带 P 拓扑；用它推导需要集齐的 producer rank 全集。
                if not state.expected_ranks:
                    sizes = payload["producer_sizes"]
                    state.expected_ranks = {
                        (pp, pcp, tp) for pp in range(sizes[0]) for pcp in range(sizes[1]) for tp in range(sizes[2])
                    }
                source = tuple(payload["producer_rank"])
                # 任一来源失败即整请求失败，但仍等其余来源收齐。
                state.failed |= payload["status"] == "error"
                # 同一来源重复上报只计一次。
                if source in state.finished_ranks:
                    continue
                state.finished_ranks.add(source)
                if state.finished_ranks == state.expected_ranks:
                    # 集齐全部 P rank 才算完成，避免只收到部分分片就释放 D block。
                    results.finished_recving.add(state.request_id)
                    if state.failed:
                        results.failed_recving.add(state.request_id)
                    self._finished_requests[request_id] = True
                    del self._reqs_recv_state[request_id]
            # 超时兜底：缺失 DONE 视为失败，防止请求无限挂起。
            for request_id, state in list(self._reqs_recv_state.items()):
                if time.monotonic() - state.start_time > envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT:
                    logger.error("Missing terminal Push completion for request %s", state.request_id)
                    # 同时标记 finished 与 failed：既解除调度器等待，也让上层走回退。
                    results.finished_recving.add(state.request_id)
                    results.failed_recving.add(state.request_id)
                    self._finished_requests[request_id] = True
                    del self._reqs_recv_state[request_id]
        return results

    def get_block_ids_with_load_errors(self) -> set[int]:
        # Request results and control errors are handled by get_transfer_results.
        # Push 没有“按 block 局部失败”的语义：整请求失败由 DONE status 表达。
        return set()

    def shutdown(self) -> None:
        # 先停监听线程：它阻塞在 recv 上，必须用 stop_event 唤醒。
        self._stop_event.set()
        for thread in (self._decode_listener_thread,):
            if thread is not None:
                thread.shutdown()
        if self._sender_executor is not None:
            # wait=True 等在飞 WRITE 结束，避免设备内存释放后仍被访问。
            self._sender_executor.shutdown(wait=True)
            self._sender_executor = None
        if self._zmq_context is not None:
            # 最后销毁 context，确保前面创建的 socket 都已关闭。
            self._zmq_context.destroy(linger=0)
            self._zmq_context = None
