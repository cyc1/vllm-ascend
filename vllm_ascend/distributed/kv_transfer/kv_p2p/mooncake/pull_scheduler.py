# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Scheduler-side logic for Mooncake pull transfers."""

# =============================================================================
# 【源码阅读导读】Mooncake Pull 调度器
#
# 文件职责：
#   D 侧调度逻辑：接收 do_remote_prefill 请求、记录待接收 block、
#   生成 ReqMeta、维护 P 侧 block 的延迟释放与 lease 心跳；
#   P 侧调度逻辑：request_finished 时延迟释放并返回 kv_transfer_params。
#
# 在整体链路中的位置：
#   D scheduler get_num_new_matched_tokens -> update_state_after_alloc
#     -> build_connector_meta -> D worker start_load_kv
#     -> D worker 完成 -> update_connector_output -> DONE_RECVING -> P 释放。
#
# 阅读顺序 / 关键类：
#   1. MooncakePullConnectorScheduler.__init__：线程与 lease 配置；
#   2. on_new_request：校验 P 的 lease 时长；
#   3. update_state_after_alloc：把请求放入 _reqs_need_recv；
#   4. build_connector_meta：生成 ReqMeta；
#   5. request_finished：P 侧计算传输 block 并延迟释放；
#   6. update_connector_output：D 完成通知 P / P 转 finished_sending。
#
# 关键概念：
#   - delayed free：P 的 block 在 D 读完前不能回收；
#   - lease：D 周期性续租，避免 P 侧对象过期；
#   - _reqs_recv_info：D 记录 P scheduler 地址，用于完成通知。
#
# 注意：
#   - do_remote_prefill 只触发一次，update_state_after_alloc 后会清零；
#   - 取消/零外部 token 的请求也要通知 P，避免 block 永久占用。
# =============================================================================

# 标准库：日志、异步队列、线程、时间与容器工具
import logging
import queue
import threading
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

# 第三方库：msgspec 编解码、zmq 通信、TTL 缓存
import msgspec
import zmq
from cachetools import TTLCache
# vLLM 上游：connector 基类、日志、网络与调度输出结构
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_path, make_zmq_socket
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

# vllm-ascend：KV cache 兼容层、mooncake 基类/心跳/元数据/工具
from vllm_ascend.core.kv_cache_compat import SlidingWindowSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    GET_META_MSG,
    MooncakeBaseConnectorScheduler,
    MooncakeMetadataThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.heartbeat import (
    DEFAULT_KV_LEASE_DURATION,
    HEARTBEAT_MSG,
    MooncakeHeartbeatThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    ensure_zmq_recv,
    ensure_zmq_send,
    zmq_ctx,
)

# TYPE_CHECKING 块：仅类型检查时导入，避免运行时循环依赖
if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


# D 侧读完后发给 P 的完成通知消息类型
DONE_RECVING_MSG = b"done_recving_msg"
# 控制面应答消息，表示对端已成功处理
ACK_MSG = b"ACK"
# producer lease 校验结果的缓存有效期（秒）
PRODUCER_LEASE_CACHE_TTL_SECONDS = 600
# producer lease 校验缓存的最大端点数
PRODUCER_LEASE_CACHE_MAX_SIZE = 1024

# Cadence of the DEBUG-only "Mooncake delayed-free status" sample. 10s keeps
# the diagnostic cheap while still showing a pending-release backlog on the
# scale of a heartbeat interval (kv_lease_duration // 6 = 20s by default).
DELAYED_FREE_STATUS_INTERVAL_SECONDS = 10.0


class MooncakeSchedulerSendingThread(MooncakeMetadataThread):
    """Serve worker metadata and collect D-side completion messages."""

    def __init__(
        self,
        host: str,
        port: int,
        engine_id: str,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
        tp_size: int,
        pp_size: int,
        pcp_size: int,
        dcp_size: int,
        use_kv_pp: bool,
        ready_event: threading.Event,
        kv_lease_duration: int = DEFAULT_KV_LEASE_DURATION,
    ) -> None:
        # 调用基类初始化：保存 host/port/engine_id/metadata 等共用状态
        super().__init__(host, port, engine_id, metadata, tp_size, pp_size, pcp_size, dcp_size, use_kv_pp, ready_event)
        # 待延迟释放请求表：request_id -> 租约到期时刻（按到期排序）
        self.delayed_free_requests: OrderedDict[str, float] = OrderedDict()
        # 已续租请求表：request_id -> 续租后的到期时刻
        self.renewed_requests: OrderedDict[str, float] = OrderedDict()
        # 本连接器使用的租约总时长（秒）
        self.kv_lease_duration = kv_lease_duration
        # 每次续租延长 2/3 租约时长，给心跳留出重试余量
        self.lease_extension = kv_lease_duration * 2 // 3
        # 已确认可释放的 request_id 队列，等待调度侧取走
        self.finished_requests: queue.SimpleQueue[str] = queue.SimpleQueue()
        # 保护上面两张租约表与完成队列的互斥锁
        self.state_lock = threading.Lock()
        # Deadline of the next pending-release sample. 0.0 makes the first
        # DEBUG evaluation report immediately; the reporter only reads this
        # field from the sending thread, so it needs no lock.
        # 下一次 DEBUG 状态采样的时间点（仅发送线程读写，无需加锁）
        self._next_status_report_at = 0.0

    def add_delayed_request(self, request_id: str) -> None:
        # 加锁后判断是否需要登记
        with self.state_lock:
            # 已登记过的请求不重复刷新到期时间
            if request_id not in self.delayed_free_requests and request_id not in self.renewed_requests:
                # 记录到期时刻 = 当前单调时钟 + 租约时长
                self.delayed_free_requests[request_id] = time.monotonic() + self.kv_lease_duration

    def _handle_heartbeat(self, request_ids: Sequence[str]) -> None:
        # 分别统计延长/未变/未知三类处理结果
        extended = unchanged = unknown = 0
        # 收集本次已过期、需要强制释放的请求
        expired: list[tuple[str, float]] = []
        # 持锁遍历心跳携带的 request_id
        with self.state_lock:
            # 以单调时钟作为比较基准
            now = time.monotonic()
            # 逐个处理 D 上报的请求
            for request_id in request_ids:
                # 优先在待释放表中查到期时刻
                expiry = self.delayed_free_requests.get(request_id)
                # 待释放表没有则回退到续租表
                if expiry is None:
                    # 续租表里存的是续租后的到期时刻
                    expiry = self.renewed_requests.get(request_id)
                # 两张表都查不到：说明请求已结束或 ID 非法
                if expiry is None:
                    # 计入 unknown 统计
                    unknown += 1
                    # 跳过该请求，继续处理下一个
                    continue
                # 已到期：立即结束租约
                if now >= expiry:
                    # 标记完成并移出两张表（内部会入完成队列）
                    self._mark_finished_locked(request_id)
                    # 记录已超时的时长，稍后统一打印错误日志
                    expired.append((request_id, now - expiry))
                # 临近到期：续租后能覆盖剩余时间则延长
                elif now + self.lease_extension > expiry:
                    # 从待释放表移除，改放进续租表
                    self.delayed_free_requests.pop(request_id, None)
                    # 续租到期时间 = 现在 + 续租窗口
                    self.renewed_requests[request_id] = now + self.lease_extension
                    # 移到队尾，保持两张表按到期时间有序
                    self.renewed_requests.move_to_end(request_id)
                    # 计入延长统计
                    extended += 1
                # 剩余时间充足，本次心跳无需处理
                else:
                    # 计入未变统计
                    unchanged += 1
        # 输出本批心跳的处理统计（在锁外打印，避免阻塞）
        logger.debug(
            "MooncakeHeartbeat event=process engine_id=%s received=%d extended=%d unchanged=%d expired=%d unknown=%d",
            self.engine_id,
            len(request_ids),
            extended,
            unchanged,
            len(expired),
            unknown,
        )
        # 对每个过期请求补一条 lease_finish 错误日志
        for request_id, expired_by in expired:
            # 记录过期原因与超时秒数
            self._log_lease_finish(request_id, expired_by)

    def get_and_clear_finished_requests(self) -> set[str]:
        # 汇总本次要返回的已完成请求
        finished: set[str] = set()
        # 持锁批量扫描两张表中已到期的请求
        with self.state_lock:
            # 取出所有已过期请求（同时移出表并入队）
            expired = self._retrieve_expired_requests_locked()
        # 过期请求逐个补日志
        for request_id, expired_by in expired:
            # 记录强制释放原因
            self._log_lease_finish(request_id, expired_by)
        # 非阻塞地排空完成队列
        while True:
            # 尝试立即取出一个已完成请求
            try:
                # 加入返回集合
                finished.add(self.finished_requests.get_nowait())
            # 队列已空则结束排空
            except queue.Empty:
                # 返回本次取到的全部已完成请求
                return finished

    def shutdown(self) -> None:
        # 置位停止事件，通知 busy loop 退出
        self.stop_event.set()
        # 线程已真正启动过才需要 join
        if self.ident is not None:
            # 等待线程结束
            self.join()
        # 持锁清空两张租约表
        with self.state_lock:
            # 清空待释放表
            self.delayed_free_requests.clear()
            # 清空续租表
            self.renewed_requests.clear()
        # 排空完成队列中残留的 request_id
        while not self.finished_requests.empty():
            # 丢弃残留项（此时已不再需要释放通知）
            self.finished_requests.get_nowait()

    def run(self) -> None:
        # 拼接本调度线程监听的 tcp 地址
        path = make_zmq_path("tcp", self.host, self.port)
        # 捕获启动/运行期异常，保证 ready_event 一定被置位
        try:
            # 记录监听地址，便于排查连接问题
            logger.info("Mooncake scheduler sending thread listening on %s", path)
            # 创建 ROUTER socket 并进入上下文管理，退出时自动关闭
            with zmq_ctx(zmq.ROUTER, path) as sock:  # type: ignore[attr-defined]
                # 发送超时 1s，避免发送端永久阻塞
                sock.setsockopt(zmq.SNDTIMEO, 1000)  # type: ignore[attr-defined]
                # 接收超时 1s，让循环周期性检查 stop_event
                sock.setsockopt(zmq.RCVTIMEO, 1000)  # type: ignore[attr-defined]
                # 通知启动方：socket 已就绪
                self.ready_event.set()
                # 进入收发主循环
                self._run_busy_loop(sock)
        # 任何异常都记录后退出线程
        except Exception:
            # 失败时同样置位事件，避免调用方一直等待
            self.ready_event.set()
            # 记录完整异常栈
            logger.exception("Mooncake scheduler sending thread failed on %s", path)

    def _run_busy_loop(self, sock: Any) -> None:
        # 复用 msgpack 解码器解析 (type, ...) 控制消息
        decoder: msgspec.msgpack.Decoder[tuple] = msgspec.msgpack.Decoder(type=tuple)
        # 主循环：直到显式停止
        while not self.stop_event.is_set():
            # 仅在 DEBUG 日志开启时采样待释放队列深度
            if logger.isEnabledFor(logging.DEBUG):
                # 采样并限频打印 pending 数量
                self._report_delayed_free_status()
            # 捕获单次接收的超时/异常
            try:
                # 非阻塞接收一帧多段消息
                frames = sock.recv_multipart()
            # 接收超时（1s 内无消息）
            except zmq.Again:  # type: ignore[attr-defined]
                # 回到循环顶部，检查停止标志
                continue

            # 第一段是请求方 identity，回包时原样带回
            identity = frames[0]
            # 过滤空帧，只保留实际载荷
            payload = [frame for frame in frames[1:] if frame]
            # 控制消息必须且只能有一个载荷帧
            if len(payload) != 1:
                # 记录非法帧内容
                logger.warning("Invalid Mooncake scheduler control frames: %s", frames)
                # 丢弃该消息，继续下一轮
                continue

            # 解码并分发单条控制消息
            try:
                # 把载荷解码为元组
                msg = decoder.decode(payload[0])
                # D worker 请求元数据：回编码好的 metadata
                if msg and msg[0] == GET_META_MSG:
                    # 把 metadata 原样回给请求方
                    sock.send_multipart((identity, b"", self.encoded_metadata))
                # D 通知某请求已读完：登记释放
                elif msg[0] == DONE_RECVING_MSG and len(msg) == 2:
                    # 标记完成移出表并放入完成队列
                    self._handle_finished_request(str(msg[1]))
                    # 回 ACK，告知 D 无需重发
                    sock.send_multipart((identity, b"", ACK_MSG))
                # 心跳消息：校验后延长相关请求的租约
                elif msg[0] == HEARTBEAT_MSG and len(msg) == 2:
                    # 心跳载荷必须是由字符串组成的列表/元组
                    if not isinstance(msg[1], (list, tuple)) or not all(isinstance(req_id, str) for req_id in msg[1]):
                        # 格式非法直接抛错，由外层统一记录
                        raise ValueError("Invalid Mooncake heartbeat request IDs")
                    # 批量处理心跳续租/过期
                    self._handle_heartbeat(msg[1])
                    # 回 ACK 表示心跳已处理
                    sock.send_multipart((identity, b"", ACK_MSG))
                # 未知消息类型
                else:
                    # 只记录告警，不中断控制循环
                    logger.warning("Unexpected Mooncake scheduler control message: %s", msg)
            # 单条消息处理失败不应终止线程
            except Exception:
                # 记录异常栈后继续处理下一条
                logger.exception("Failed to handle Mooncake scheduler control message")

    def _handle_finished_request(self, request_id: str) -> None:
        # 持锁修改两张租约表
        with self.state_lock:
            # 标记完成：成功则移出并进入完成队列
            finished = self._mark_finished_locked(request_id)
        # 首次登记成功才打印 lease_finish 日志
        if finished:
            # 记录 done 原因
            self._log_lease_finish(request_id)
        # 重复或过期的 DONE
        else:
            # 告警后忽略，ACK 仍会照常返回
            logger.warning(
                "Received Mooncake DONE for request %s with no pending delayed free; ignoring completion",
                request_id,
            )

    def _mark_finished_locked(self, request_id: str) -> bool:
        # request_finished registers the request before exposing its transfer
        # parameters to D. Unknown IDs are therefore stale or duplicate DONEs;
        # the control loop still ACKs them so D can stop retrying.
        # 未登记过的请求视为重复/过期 DONE
        if request_id not in self.delayed_free_requests and request_id not in self.renewed_requests:
            # 返回 False，调用方据此选择只告警
            return False
        # 从待释放表移除
        self.delayed_free_requests.pop(request_id, None)
        # 从续租表移除
        self.renewed_requests.pop(request_id, None)
        # 放入完成队列，等待调度侧取走并释放 block
        self.finished_requests.put(request_id)
        # 返回 True 表示此次调用真正完成了登记
        return True

    def _log_lease_finish(self, request_id: str, expired_by: float | None = None) -> None:
        # Call only after releasing state_lock; logging must not hold up lease updates.
        # 未携带过期时长 => 正常完成路径
        if expired_by is None:
            # DEBUG 记录正常完成（reason=done）
            logger.debug(
                "MooncakeHeartbeat event=lease_finish engine_id=%s request_id=%s reason=done action=queued_for_release",
                self.engine_id,
                request_id,
            )
        # 携带过期时长 => 租约超时强制释放
        else:
            # ERROR 记录超时秒数，便于定位 P 侧未收到 DONE
            logger.error(
                "Force freed expired Mooncake request %s after KV lease expired; "
                "MooncakeHeartbeat event=lease_finish engine_id=%s request_id=%s "
                "reason=expired expired_by_s=%.3f action=queued_for_release",
                request_id,
                self.engine_id,
                request_id,
                expired_by,
            )

    def _retrieve_expired_requests_locked(self) -> list[tuple[str, float]]:
        # 取当前单调时钟作为扫描基准
        now = time.monotonic()
        # 收集本次扫描到的过期请求
        expired: list[tuple[str, float]] = []
        # Each queue has one fixed duration. Renewals only move to the tail
        # when the deadline increases, keeping both queues expiry-ordered.
        # 依次扫描两张按到期时间排序的表
        for requests in (self.delayed_free_requests, self.renewed_requests):
            # 从最早到期的请求开始处理
            while requests:
                # 取队首元素（到期时间最早）
                request_id, expiry = next(iter(requests.items()))
                # 队首未到期则后面更晚，结束该表扫描
                if now < expiry:
                    # 队首未到期，结束该表的扫描
                    break
                # 标记完成并移出两张表
                self._mark_finished_locked(request_id)
                # 记录超时时长，供日志使用
                expired.append((request_id, now - expiry))
        # 返回本表扫出的过期请求
        return expired

    def _report_delayed_free_status(self) -> None:
        """Sample the pending-release queue; a depth alone does not prove a stall.

        The producer control thread can receive a DONE and queue a request for
        release while the scheduler drain path is idle (engine on 0-token
        steps / the connector gate closed). This sample makes that pending
        backlog visible in DEBUG logs at a bounded cadence.

        Deliberately minimal: it does not take `state_lock`, does not track a
        cross-thread drain flag, does not scan leases, does not consume the
        queue and does not release blocks. A repeated count, or the same count
        under ongoing traffic, is therefore not proof of a stalled drain,
        and the absence of a line is not proof of health - it only means no
        nonzero queue was sampled while logging was enabled.
        """
        try:
            # 取当前时间用于限频判断
            now = time.monotonic()
            # 尚未到采样时间点
            if now < self._next_status_report_at:
                # 直接返回，避免刷屏
                return
            # 更新下一次采样时间点
            self._next_status_report_at = now + DELAYED_FREE_STATUS_INTERVAL_SECONDS
            # 非阻塞读取待释放队列深度
            pending = self.finished_requests.qsize()
            # 仅在队列非空时打印
            if pending:
                # 打印 pending_release 数量，作为排查线索
                logger.debug(
                    "Mooncake delayed-free status: engine_id=%s pending_release=%d",
                    self.engine_id,
                    pending,
                )
        # 采样失败不影响 DONE/心跳处理
        except Exception:
            # Observation must not interrupt DONE or heartbeat handling.
            # 记录异常但不抛出
            logger.exception("Mooncake delayed-free status report failed")


class MooncakeSchedulerRecvingThread(threading.Thread):
    """Send scheduler-level completion messages from D to P."""

    def __init__(self, ready_event: threading.Event) -> None:
        # 初始化守护线程并设置线程名
        super().__init__(daemon=True, name="MooncakeSchedulerRecvingThread")
        # run 启动后置位，供启动方同步
        self.ready_event = ready_event
        # 停止标志，驱动主循环退出
        self.stop_event = threading.Event()
        # 待发送通知队列：(host, port, request_id) 或 None 哨兵
        self.request_queue: queue.Queue[tuple[str, int, str] | None] = queue.Queue()
        # 复用 msgpack 编码器
        self.encoder = msgspec.msgpack.Encoder()
        # 按 endpoint 复用的 REQ socket 池
        self.remote_sockets: dict[str, deque[Any]] = defaultdict(deque)
        # 保护 socket 池的互斥锁
        self.remote_sockets_lock = threading.Lock()
        # 懒创建的 zmq Context，退出时统一销毁
        self.zmq_context: Any | None = None

    def add_request(self, remote_host: str, remote_port: int, request_id: str) -> None:
        # 把一次完成通知放入队列，由 recving 线程异步发送
        self.request_queue.put((remote_host, remote_port, request_id))

    def shutdown(self) -> None:
        # 仅在尚未停止时投递终止哨兵
        if not self.stop_event.is_set():
            # 置位停止事件
            self.stop_event.set()
            # 投递 None 唤醒阻塞中的 get
            self.request_queue.put(None)
        # 线程已启动则等待其退出
        if self.ident is not None:
            # 等待线程结束
            self.join()
        # Also handle shutdown before start and a sentinel enqueued while the
        # thread was already completing its final cleanup.
        # 清理 shutdown 前后可能残留的队列任务
        self._clear_pending_requests()

    def _clear_pending_requests(self) -> None:
        # 非阻塞排空队列
        while True:
            # 尝试立即取出一个任务
            try:
                # 丢弃残留任务
                self.request_queue.get_nowait()
            # 队列为空
            except queue.Empty:
                # 结束排空
                break
            # 标记任务完成，保持队列计数一致
            self.request_queue.task_done()

    def run(self) -> None:
        # 线程一启动就置位就绪事件
        self.ready_event.set()
        # 捕获异常以保证 finally 中的清理逻辑执行
        try:
            # 主循环：持续消费通知队列
            while not self.stop_event.is_set():
                # 阻塞等待下一条通知（或终止哨兵）
                request = self.request_queue.get()
                # 单条通知处理失败不应终止线程
                try:
                    # 收到哨兵或已要求停止
                    if request is None or self.stop_event.is_set():
                        # 退出消费循环
                        break
                    # 真正发送 DONE_RECVING 并等待 ACK
                    self._send_done_recving(*request)
                # 捕获发送失败（socket 工具内部已重试）
                except Exception:
                    # The socket helpers already retry. Let P's delayed-free
                    # timeout reclaim blocks if this notification cannot arrive.
                    # 记录异常；P 侧会靠 delayed-free 超时兜底释放
                    logger.exception(
                        "Failed to send Mooncake scheduler completion for request %s; "
                        "producer cleanup will rely on its delayed-free timeout",
                        request[2] if request is not None else None,
                    )
                # 无论成败都标记该队列任务完成
                finally:
                    # 调用 task_done 让 queue.join 语义正确
                    self.request_queue.task_done()
        # 退出前统一清理 socket 与队列
        finally:
            # 确保停止标志已置位
            self.stop_event.set()
            # Close sockets in their owning thread, after the last send ends.
            # 在所属线程内关闭所有缓存的 socket
            with self.remote_sockets_lock:
                # 遍历每个 endpoint 的 socket 列表
                for sockets in self.remote_sockets.values():
                    # 逐个关闭
                    for sock in sockets:
                        # linger=0 立即释放，不等待未发送数据
                        sock.close(linger=0)
                # 清空池
                self.remote_sockets.clear()
                # 销毁懒创建的 context
                if self.zmq_context is not None:
                    # linger=0 立即销毁
                    self.zmq_context.destroy(linger=0)
                    # 置空引用，避免误用已销毁的 context
                    self.zmq_context = None
            # 清理剩余未处理的通知任务
            self._clear_pending_requests()

    def _send_done_recving(self, remote_host: str, remote_port: int, request_id: str) -> None:
        # 拼出 P scheduler 的 tcp 地址
        path = make_zmq_path("tcp", remote_host, remote_port)
        # 从池中借一个到该地址的 REQ socket
        sock = self._get_remote_socket(path)
        # 发送失败时关闭 socket 并向上抛出
        try:
            # 发送 (DONE_RECVING, request_id) 消息
            ensure_zmq_send(
                sock,
                self.encoder.encode((DONE_RECVING_MSG, request_id)),  # 消息体：消息类型 + 请求 ID
                path,
            )
            # 同步等待 P 返回 ACK
            response = ensure_zmq_recv(sock, path)
            # 非 ACK 视为协议错误
            if response != ACK_MSG:
                # 抛出异常，触发上层重试/兜底逻辑
                raise RuntimeError(f"Unexpected Mooncake scheduler completion response: {response!r}")
        # 统一异常处理
        except Exception:
            # 关闭坏 socket，避免污染复用池
            sock.close(linger=0)
            # 向上抛出，由调用方记录
            raise
        # 发送成功则把 socket 放回池中复用
        self._return_remote_socket(path, sock)

    def _get_remote_socket(self, path: str) -> Any:
        """Borrow a persistent REQ socket for one producer scheduler."""
        # 在锁内检查是否有可复用的 socket
        with self.remote_sockets_lock:
            # 取该 endpoint 的 socket 双端队列
            sockets = self.remote_sockets[path]
            # 池中有空闲 socket
            if sockets:
                # 直接复用队首 socket
                return sockets.popleft()

            # 首次使用才创建 Context
            if self.zmq_context is None:
                # 创建 REQ 客户端用的 zmq Context
                self.zmq_context = zmq.Context()  # type: ignore[attr-defined]
            # 为 REQ 模式创建到远端的连接
            sock = make_zmq_socket(
                ctx=self.zmq_context,
                path=path,
                socket_type=zmq.REQ,  # type: ignore[attr-defined]
                bind=False,
            )
            # 发送超时 1s
            sock.setsockopt(zmq.SNDTIMEO, 1000)  # type: ignore[attr-defined]
            # 接收超时 1s，避免无限等待 ACK
            sock.setsockopt(zmq.RCVTIMEO, 1000)  # type: ignore[attr-defined]
            # 返回新建 socket
            return sock

    def _return_remote_socket(self, path: str, sock: Any) -> None:
        """Return a healthy REQ socket to its endpoint pool."""
        # 在锁内归还 socket
        with self.remote_sockets_lock:
            # 追加到该 endpoint 池尾，供下次复用
            self.remote_sockets[path].append(sock)


class MooncakePullConnectorScheduler(MooncakeBaseConnectorScheduler):
    """Scheduler-side Mooncake pull connector implementation."""

    # 【阅读提示】D 侧启动 recving/heartbeat 线程；P 侧后续在
    # set_xfer_handshake_metadata_from_workers 中启动 sending 线程。
    # kv_lease_duration 至少 6 秒，且 P/D 必须一致。
    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        # 调用基类：解析 kv_transfer 配置与 side channel 参数
        super().__init__(vllm_config, engine_id, kv_cache_config)

        # Requests waiting for the worker to start a READ transfer.
        # D 侧待接收表：request_id -> (Request, 未哈希块, 全量块, 外部 token 数)
        self._reqs_need_recv: dict[str, tuple[Request, BlockIds, BlockIds, int]] = {}
        # Producer requests whose blocks must remain allocated until read.
        # P 侧延迟释放表：request_id -> 延迟开始时刻
        self._reqs_need_send: dict[str, float] = {}
        # 本 step 参与传输的 request_id 集合
        self._reqs_in_batch: set[str] = set()
        # D request -> (P scheduler host, port, P request id).
        # D 侧 P 地址表：request_id -> (P host, port, P 侧 request_id)
        self._reqs_recv_info: dict[str, tuple[str, int, str]] = {}
        # Successful validations expire and have a bounded endpoint count.
        # Only the scheduler thread accesses this cache.
        # 已校验的 P 端点 -> (engine_id, 租约时长)，TTL 到期自动失效
        self._validated_producer_leases: TTLCache[tuple[str, int], tuple[str, int]] = TTLCache(
            maxsize=PRODUCER_LEASE_CACHE_MAX_SIZE,
            ttl=PRODUCER_LEASE_CACHE_TTL_SECONDS,
            timer=time.monotonic,
        )
        # P 侧调度线程：处理 metadata 请求、DONE 与心跳
        self._sending_thread: MooncakeSchedulerSendingThread | None = None
        # D 侧通知线程：把 DONE_RECVING 发给 P
        self._recving_thread: MooncakeSchedulerRecvingThread | None = None
        # D 侧心跳线程：周期性给 P 续租
        self._heartbeat_thread: MooncakeHeartbeatThread | None = None
        # 从额外配置读取租约时长，缺省用默认值
        self._kv_lease_duration = self.kv_transfer_config.get_from_extra_config(
            "kv_lease_duration", DEFAULT_KV_LEASE_DURATION
        )
        # 校验租约时长必须是 >=6 的整数
        if type(self._kv_lease_duration) is not int or self._kv_lease_duration < 6:
            # 配置非法直接拒绝启动
            raise ValueError("Mooncake kv_lease_duration must be an integer of at least 6 seconds")

        # 打印生效的租约与心跳配置，便于与 P 对账
        logger.debug(
            "MooncakeHeartbeat event=config engine_id=%s kv_role=%s "
            "initial_lease_s=%d renewal_window_s=%d heartbeat_interval_s=%d",
            self.engine_id,
            self.kv_transfer_config.kv_role,
            self._kv_lease_duration,
            self._kv_lease_duration * 2 // 3,  # 续租窗口
            self._kv_lease_duration // 6,  # 心跳间隔
        )

        # D（consumer）角色才需要启动通知与心跳线程
        if self.kv_transfer_config.is_kv_consumer:
            # 用于等待 recving 线程启动完成
            recving_ready_event = threading.Event()
            # 创建向 P 发送完成通知的线程
            self._recving_thread = MooncakeSchedulerRecvingThread(recving_ready_event)
            # 启动线程
            self._recving_thread.start()
            # 阻塞到线程就绪，确保后续可以立刻投递
            recving_ready_event.wait()
            # 创建心跳线程，间隔为租约时长的 1/6
            self._heartbeat_thread = MooncakeHeartbeatThread(self._kv_lease_duration // 6)
            # 启动心跳线程
            self._heartbeat_thread.start()

    def on_new_request(self, request: "Request") -> None:
        """Track remote KV leases from scheduler admission until receive completion."""
        # 先让基类完成通用的请求登记
        super().on_new_request(request)
        # 取出请求携带的传输参数
        params = request.kv_transfer_params
        # 仅当 D 侧、待远程 prefill、有 block 且字段齐全时登记心跳
        if (
            self._heartbeat_thread is not None
            and params is not None
            and params.get("do_remote_prefill")
            and not params.get("do_virtual", False)  # 虚拟请求不参与真实传输
            and any(params.get("remote_block_ids", ()))
            and all(key in params for key in ("remote_host", "remote_port", "remote_request_id", "remote_engine_id"))
        ):
            # P 的 (host, port) 作为缓存键
            endpoint = (params["remote_host"], params["remote_port"])
            # P 在 kv_transfer_params 中声明的租约时长
            remote_duration = params.get("remote_kv_lease_duration")
            # 用 (engine_id, 租约时长) 作为 producer 配置指纹
            producer_config = (params["remote_engine_id"], remote_duration)
            # Reuse successful validation while this P's instance and lease
            # configuration stay unchanged. Checking the advertised duration
            # also covers restarts that reuse an explicitly configured engine ID.
            # 配置变化或首次出现时重新校验
            if type(remote_duration) is not int or self._validated_producer_leases.get(endpoint) != producer_config:
                # 校验 P 的租约时长合法且与 D 一致
                self._validate_remote_lease_duration(remote_duration, *endpoint)
                # 缓存校验结果，后续相同配置直接跳过
                self._validated_producer_leases[endpoint] = producer_config
            # 登记心跳，保证 D 读取期间 P 的 block 不被释放
            self._heartbeat_thread.add_request(
                request.request_id, params["remote_host"], params["remote_port"], params["remote_request_id"]
            )

    def _validate_remote_lease_duration(self, remote_duration: Any, host: str, port: int) -> None:
        """Validate a new producer configuration before any heartbeat or READ."""
        # P 必须提供 >=6 秒的整数租约时长
        if type(remote_duration) is not int or remote_duration < 6:
            # 非法配置直接抛错，提示先升级 P
            raise ValueError(
                "Mooncake producer must provide remote_kv_lease_duration as an integer of at least 6 seconds; "
                f"got {remote_duration!r} from {host}:{port}. "
                "Upgrade P before D and preserve kv_transfer_params through the proxy."
            )
        # P/D 租约时长必须完全一致
        if remote_duration != self._kv_lease_duration:
            # 不一致时报错并给出双方取值
            raise ValueError(
                "Mooncake kv_lease_duration mismatch: "
                f"P ({host}:{port})={remote_duration}s, "
                f"D={self._kv_lease_duration}s. Configure the same kv_lease_duration on P and D."
            )

    def shutdown(self) -> None:
        # 先停心跳线程，避免继续续租
        if self._heartbeat_thread is not None:
            # 等待心跳线程退出
            self._heartbeat_thread.shutdown()
        # 再停 P 侧发送线程
        if self._sending_thread is not None:
            # 等待发送线程退出
            self._sending_thread.shutdown()
        # 最后停 D 侧通知线程
        if self._recving_thread is not None:
            # 等待通知线程退出
            self._recving_thread.shutdown()
        # 清空待接收表
        self._reqs_need_recv.clear()
        # 清空延迟释放表
        self._reqs_need_send.clear()
        # 清空本批请求集合
        self._reqs_in_batch.clear()
        # 清空 P 地址表
        self._reqs_recv_info.clear()
        # 清空 lease 校验缓存
        self._validated_producer_leases.clear()

    def set_xfer_handshake_metadata_from_workers(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> None:
        # 仅 P 侧、且首次收到 metadata 时启动发送线程
        if not self.kv_transfer_config.is_kv_producer or not metadata or self._sending_thread is not None:
            # 其余情况直接返回
            return

        # 用于等待线程启动就绪
        ready_event = threading.Event()
        # 创建 P 侧调度线程，负责 metadata/DONE/心跳
        self._sending_thread = MooncakeSchedulerSendingThread(
            self.side_channel_host,
            self.side_channel_port,
            self.engine_id,
            metadata,
            self.tp_size,
            self.pp_size,
            self.pcp_size,
            self.dcp_size,
            self.ascend_config.kvpp_config.size > 1,  # KVPP 生效时按层间流水处理
            ready_event,
            kv_lease_duration=self._kv_lease_duration,  # 租约时长需与 P 一致
        )
        # 启动线程
        self._sending_thread.start()
        # 最多等待 10s 完成初始化
        if not ready_event.wait(timeout=10):
            # 超时则中止启动并抛错
            raise RuntimeError("Timed out starting Mooncake scheduler sending thread")
        # 线程启动后立即退出视为失败
        if not self._sending_thread.is_alive():
            # 抛出错误，避免静默降级
            raise RuntimeError("Mooncake scheduler sending thread failed to start")

    # 【阅读提示】D 侧把请求放入 _reqs_need_recv，等待 build_connector_meta 下发；
    # 如果 num_external_tokens==0，说明没有真正要读的 KV，直接通知 P 释放。
    # do_remote_prefill 清零，保证一个请求只触发一次传输。
    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        # 记录 Mamba 相关 block 分配（基类调试辅助）
        self._log_mamba_request_allocation(request.request_id, blocks)
        # 取出传输参数
        params = request.kv_transfer_params
        # 打印外部 token 数与传输参数，便于追踪
        logger.debug(
            "MooncakeConnector update_state_after_alloc: num_external_tokens=%s, kv_transfer_params=%s",
            num_external_tokens,
            params,
        )

        # 标记本 step 参与传输的请求（prefill 或 decode）
        if params is not None and (params.get("do_remote_prefill", False) or params.get("do_remote_decode", False)):
            # 加入本批集合，随后随 meta 回传
            self._reqs_in_batch.add(request.request_id)

        # 非 D 侧远程 prefill 请求无需继续处理
        if params is None or not params.get("do_remote_prefill"):
            # 非远程 prefill，直接返回
            return

        # 只有带远端 block 的请求才需要发起 READ
        if params.get("remote_block_ids"):
            # 建立传输所需的最小字段集合
            required_remote_fields = (
                "remote_engine_id",
                "remote_host",
                "remote_port",
                "remote_request_id",
            )
            # 字段齐全才继续构造远端三元组
            if all(field in params for field in required_remote_fields):
                # P scheduler 地址与 P 侧 request ID
                remote = (
                    params["remote_host"],
                    params["remote_port"],
                    params["remote_request_id"],
                )
                # 有外部 token：登记到待接收表
                if num_external_tokens > 0:
                    # 保存请求、块信息与外部 token 数，等待下发
                    self._reqs_need_recv[request.request_id] = (
                        request,
                        blocks.get_unhashed_block_ids_all_groups(),  # 未哈希块 ID（按 group）
                        blocks.get_block_ids(),  # 全量块 ID
                        num_external_tokens,
                    )
                    # 真实请求才需要记录 P 地址用于完成通知
                    if not params.get("do_virtual", False):
                        # 记录 P 地址，update_connector_output 时使用
                        self._reqs_recv_info[request.request_id] = remote
                # 零外部 token：无需读取，直接通知 P 释放
                elif not params.get("do_virtual", False):
                    # P 角色不应出现此分支
                    if self._recving_thread is None:
                        # 状态异常直接抛错
                        raise RuntimeError("Producer Mooncake scheduler cannot acknowledge a receive request")
                    # 投递 DONE_RECVING，通知 P 释放 block
                    self._recving_thread.add_request(*remote)
                    # 该请求不再需要续租
                    if self._heartbeat_thread is not None:
                        # 从心跳线程移除
                        self._heartbeat_thread.remove_request(request.request_id)
            # 远端字段缺失，无法建立传输
            else:
                # 记录告警并跳过
                logger.warning("Got invalid KVTransferParams. params=%s.", params)
        # 没有 remote_block_ids 时外部 token 必须为 0
        else:
            # 不变量校验
            assert num_external_tokens == 0

        # Only trigger one transfer for a request.
        # 清零标志，保证一个请求只触发一次传输
        params["do_remote_prefill"] = False

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        # 创建本 step 的元数据容器
        meta = MooncakeConnectorMetadata()

        # 把待接收请求逐个转成 ReqMeta
        for (
            req_id,
            (req, block_ids, full_block_ids, num_external_tokens),
        ) in self._reqs_need_recv.items():
            # 下发前传输参数必须仍在
            assert req.kv_transfer_params is not None
            # 登记请求的本地块、prompt 长度与外部 token 数
            meta.add_new_req(
                request_id=req_id,
                local_block_ids=block_ids,  # 未哈希块
                local_full_block_ids=full_block_ids,  # 全量块
                local_num_prompt_tokens=req.num_prompt_tokens,
                num_external_tokens=num_external_tokens,
                kv_transfer_params=req.kv_transfer_params,
            )

        # 下发后清空，避免重复下发
        self._reqs_need_recv.clear()
        # 回传本 step 参与传输的请求集合
        meta.reqs_in_batch = self._reqs_in_batch
        # 重置集合，开始统计下一个 step
        self._reqs_in_batch = set()
        return meta

    def _get_transfer_block_ids(self, block_ids: BlockIds, prompt_len: int) -> BlockIds:
        """Publish only the retained SWA tail, after trimming speculative blocks."""
        # 先由基类裁剪出 prompt 对应的块
        prompt_block_ids = super()._get_transfer_block_ids(block_ids, prompt_len)
        # 按 group 收集最终要传输的块
        transfer_block_ids = []
        # 逐组判断是否为滑动窗口
        for blocks, block_size, group_specs in zip(prompt_block_ids, self.group_block_size, self.group_unique_specs):
            # 整组都是 SWA 时才需要保留回放窗口
            if all(isinstance(spec, SlidingWindowSpec) for spec in group_specs):
                # A uniform group may contain different windows; keep enough
                # replay history for every layer, including an unaligned boundary page.
                # 取该组所有层中最大窗口 + 额外保留 token
                window = max(spec.sliding_window + spec.extra_retained_tokens for spec in group_specs)
                # 只保留窗口所需的尾部块（含未对齐边界页）
                blocks = blocks[-(cdiv(window, block_size) + 1) :]
            # 非 SWA 组原样保留
            transfer_block_ids.append(blocks)
        # 返回裁剪后的块列表
        return tuple(transfer_block_ids)

    # 【阅读提示】P 侧在这里决定延迟释放：
    # - 正常 prefill 完成且还有 block -> delay_free_blocks=True；
    # - 返回 kv_transfer_params 给 proxy，D 后续用它发起 READ；
    # - D 侧 request_finished 主要处理取消/未开始的接收。
    def request_finished(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Release unstarted consumer transfers or expose completed producer blocks."""
        # 取出请求携带的传输参数
        params = request.kv_transfer_params
        # 虚拟/健康探针请求不占用远端块与租约
        if params is not None and params.get("do_virtual", False) and self.kv_transfer_config.is_kv_consumer:
            # Health probes never own remote KV blocks or a producer lease.
            # 移除待接收登记
            self._reqs_need_recv.pop(request.request_id, None)
            # 移除 P 地址记录
            self._reqs_recv_info.pop(request.request_id, None)
            # 移出本批集合
            self._reqs_in_batch.discard(request.request_id)
            # 清零标志，避免重复触发
            params["do_remote_prefill"] = False
            # 本地结束，无需延迟释放
            return False, None
        # Keep renewing in-flight READs even after client cancellation. Their
        # workers must finish before P can release the source blocks.
        # 已下发 READ 的请求保留续租，其余移出心跳
        if self._heartbeat_thread is not None and request.request_id not in self._reqs_recv_info:
            # The unallocated remote-prefill path below owns the DONE notification.
            # 从心跳线程移除
            self._heartbeat_thread.remove_request(request.request_id)
        # 打印结束状态与传输参数
        logger.debug(
            "MooncakeConnector request_finished: request_status=%s, kv_transfer_params=%s",
            request.status,
            params,
        )

        # 未开始接收就被拒绝/取消：需主动通知 P 释放
        if params is not None and params.get("do_remote_prefill"):
            # Allocation clears this flag before starting a READ. A rejected
            # or cancelled request that still has it never started receiving,
            # so notify P directly instead of leaving its blocks pinned.
            # 有远端 block 才需要通知
            if params.get("remote_block_ids"):
                # 通知所需的最小字段
                required_remote_fields = ("remote_host", "remote_port", "remote_request_id")
                # 字段齐全则投递完成通知
                if all(field in params for field in required_remote_fields):
                    # D 角色不应缺少该线程
                    if self._recving_thread is None:
                        # 状态异常直接抛错
                        raise RuntimeError("Producer Mooncake scheduler cannot acknowledge a receive request")
                    # 异步发送 DONE_RECVING
                    self._recving_thread.add_request(
                        params["remote_host"], params["remote_port"], params["remote_request_id"]
                    )
                # 字段缺失无法通知
                else:
                    # 记录告警
                    logger.warning("Got invalid KVTransferParams. params=%s.", params)
            # Make repeated finish callbacks harmless, including zero-block
            # requests. Transfers already handed to workers use their normal
            # aggregated receive-completion notification instead.
            # 清零，保证重复 finish 回调无副作用
            params["do_remote_prefill"] = False
            # 不延迟释放
            return False, None

        # 仅 P 侧正常完成（长度上限）的请求才发布 block
        if (
            params is None
            or not params.get("do_remote_decode")
            or request.status != RequestStatus.FINISHED_LENGTH_CAPPED
        ):
            # 其他情况无需处理
            return False, None

        # 取 prompt token 列表（可能为空）
        prompt_token_ids = request.prompt_token_ids or []
        # prompt 长度，用于裁剪传输块
        prompt_len = len(prompt_token_ids)
        # 按 SWA 规则裁剪出实际要发布的块
        computed_block_ids = self._get_transfer_block_ids(block_ids, prompt_len)
        # 统计要发布的块总数
        num_computed_blocks = sum(len(group_block_ids) for group_block_ids in computed_block_ids)
        # 有块需要发布时才延迟释放
        delay_free_blocks = num_computed_blocks > 0
        # 进入延迟释放流程
        if delay_free_blocks:
            # 记录延迟释放的块数
            logger.info(
                "Delaying free of %d blocks for request %s",
                num_computed_blocks,
                request.request_id,
            )
            # 记录延迟开始时间
            delay_start_time = time.monotonic()
            # 登记到延迟释放表
            self._reqs_need_send[request.request_id] = delay_start_time
            # P 侧发送线程必须已初始化
            if self._sending_thread is None:
                # 未初始化直接报错
                raise RuntimeError("Mooncake scheduler metadata has not been initialized")
            # 在 sending 线程登记租约，等待 D 的 DONE
            self._sending_thread.add_delayed_request(request.request_id)

        # 把传输参数返回给 proxy，供 D 发起 READ
        return delay_free_blocks, {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_block_ids": computed_block_ids,  # 要读取的 P 侧块
            "remote_num_prompt_tokens": prompt_len,
            "remote_engine_id": self.engine_id,
            "remote_request_id": request.request_id,
            "remote_host": self.side_channel_host,
            "remote_port": self.side_channel_port,
            "remote_kv_lease_duration": self._kv_lease_duration,  # 供 D 校验/续租
            "last_token_id": request.output_token_ids[-1],  # 最后一个输出 token，供 D 校验
        }

    # 【阅读提示】D 侧收到 worker 聚合的 finished_recving 后，
    # 通过 MooncakeSchedulerRecvingThread 给 P 发 DONE_RECVING；
    # P 侧把 sending 线程收到的 ACK 转成 finished_sending，交给 vLLM 释放 block。
    def update_connector_output(
        self,
        connector_output: KVConnectorOutput,
    ) -> None:
        # D side: this output has already aggregated completion from all
        # workers. Send one scheduler-to-scheduler ACK for the request.
        # D 侧：遍历 worker 聚合完成的请求
        for req_id in connector_output.finished_recving or ():
            # 读完后不再需要续租
            if self._heartbeat_thread is not None:
                # 从心跳线程移除
                self._heartbeat_thread.remove_request(req_id)
            # 取出并移除 P 地址；未登记则跳过
            remote = self._reqs_recv_info.pop(req_id, None)
            # 只有登记过的请求才发完成通知
            if remote is not None:
                # D 角色不应缺少该线程
                if self._recving_thread is None:
                    # 状态异常直接抛错
                    raise RuntimeError("Producer Mooncake scheduler received a receive-completion event")
                # 异步发送 DONE_RECVING 给 P
                self._recving_thread.add_request(*remote)
                # 接收失败也要通知 P 释放
                if req_id in connector_output.failed_recving:
                    # 记录失败详情与释放策略
                    logger.error(
                        "Mooncake D receive failed after worker aggregation: request_id=%s, "
                        "remote_request_id=%s, producer=%s:%s, failure_policy=%s; producer release notification queued",
                        req_id,
                        remote[2],
                        remote[0],
                        remote[1],
                        self.kv_transfer_config.kv_load_failure_policy,
                    )

        # P side: feed scheduler-received ACKs into vLLM's standard delayed
        # free path. Scheduler._update_from_kv_xfer_finished reads this same
        # KVConnectorOutput immediately after this hook returns.
        # P 侧：取走 sending 线程中已完成/过期的请求
        finished_sending = (
            self._sending_thread.get_and_clear_finished_requests() if self._sending_thread is not None else set()
        )
        # 有完成请求才更新状态表与 output
        if finished_sending:
            # 逐个清理延迟释放登记
            for req_id in finished_sending:
                # 从延迟释放表移除
                self._reqs_need_send.pop(req_id, None)
            # output 为空则直接赋值
            if connector_output.finished_sending is None:
                # 赋值给 connector_output
                connector_output.finished_sending = finished_sending
            # 已有内容则合并
            else:
                # 合并其余完成请求
                connector_output.finished_sending.update(finished_sending)


# 对外导出：调度器与两个辅助线程
__all__ = [
    "MooncakePullConnectorScheduler",
    "MooncakeSchedulerRecvingThread",
    "MooncakeSchedulerSendingThread",
]
