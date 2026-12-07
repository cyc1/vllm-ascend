# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Scheduler-independent lease heartbeats for Mooncake pull requests."""

# =============================================================================
# 【源码阅读导读】Mooncake Pull 租约心跳
#
# 文件职责：
#   D 侧周期性给 P 续租，避免 P 的 KV lease 在传输完成前过期。
#
# 在整体链路中的位置：
#   MooncakePullConnectorScheduler 在 consumer 角色启动本线程。
#
# 阅读顺序 / 关键类：
#   1. add_request/remove_request；
#   2. 心跳周期；
#   3. 失败处理。
#
# 关键概念：
#   - lease duration 至少 6 秒；
#   - P/D 配置必须一致；
#   - 续租失败会导致 P 提前释放。
#
# 注意：
#   - 请求完成后及时 remove，避免无意义心跳。
# =============================================================================

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import msgspec
import zmq
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_path, make_zmq_socket

# 控制面指令：P 侧只需识别这一种心跳帧，同帧携带本批要续租的 request id 列表
HEARTBEAT_MSG = b"heartbeat_msg"
# 租约默认时长（秒）；调用方要求 P/D 两侧一致，且 >= 6 秒，否则续租来不及到达
DEFAULT_KV_LEASE_DURATION = 120
# 单条心跳帧最多携带的 request id 数：限制单帧体积，避免一次 send 阻塞过久
MAX_HEARTBEAT_REQUESTS = 512
# 单条心跳等待 ACK 的秒数；超过即判定对端失联并断开重连，下一周期再试
HEARTBEAT_ACK_TIMEOUT = 1.0


@dataclass
class _Peer:
    # 到某个 P 端点的 REQ socket；REQ 语义要求一问一答，故同一时刻只能有一条未确认消息
    socket: Any
    # 待发送队列：元素为 (已编码帧, 该帧包含的 request id 数)
    pending: deque[tuple[bytes, int]] = field(default_factory=deque)
    # 当前已发消息的 ACK 截止时间（time.monotonic 秒）；0.0 表示没有在途消息
    ack_deadline: float = 0.0


class MooncakeHeartbeatThread(threading.Thread):
    """Renew outstanding requests even when the scheduler waits on a worker.

    Only this thread owns sockets. The scheduler changes the request registry
    in O(1); snapshots and network work happen once per heartbeat interval.
    Each producer has at most one unacknowledged message, independently of
    other producers. Failed sockets are retried at the next interval.
    """

    def __init__(self, interval: float) -> None:
        super().__init__(daemon=True, name="MooncakeHeartbeatThread")
        # 心跳周期（秒）：调用方取 kv_lease_duration // 6，保证租约过期前至少能续租数次
        self.interval = interval
        # local_id -> (P 主机, P 端口, P 侧 request id)；只存远端定位信息，不持有请求对象
        self.requests: dict[str, tuple[str, int, str]] = {}
        # 保护 requests 的增删与遍历快照；网络操作一律在锁外做，避免阻塞 scheduler
        self.state_lock = threading.Lock()
        self.stop_event = threading.Event()
        # 用于从空闲等待中立即唤醒：新增首个请求时置位，避免等满一个周期
        self.wake_event = threading.Event()

    def add_request(self, local_id: str, host: str, port: int, remote_id: str) -> None:
        # O(1) 登记，不触碰 socket；真正的网络发送留给后台线程按周期批量处理
        with self.state_lock:
            # 记录是否从“无请求”变为“有请求”，只有这一跳需要唤醒空闲线程
            was_empty = not self.requests
            self.requests[local_id] = (host, port, remote_id)
        # 在锁外置位，避免持锁调用 Event.set 造成不必要的串行
        if was_empty:
            self.wake_event.set()

    def remove_request(self, local_id: str) -> tuple[str, int, str] | None:
        # 原子摘除并返回旧值；已完成/失败的请求不再续租，缺失时返回 None 不影响调用方
        with self.state_lock:
            return self.requests.pop(local_id, None)

    def shutdown(self) -> None:
        # 先唤醒可能正阻塞在 idle wait 的线程，再 join，避免停机关闭被最长一个周期拖住
        self.stop_event.set()
        self.wake_event.set()
        if self.ident is not None:
            self.join()
        # 线程退出后清空登记表，释放对 request id 字符串的引用
        with self.state_lock:
            self.requests.clear()

    def run(self) -> None:
        # 端点 -> 连接状态；同一 P 端点上的多个请求共用一条 REQ 连接
        peers: dict[tuple[str, int], _Peer] = {}
        poller = zmq.Poller()  # type: ignore[attr-defined]
        encoder = msgspec.msgpack.Encoder()
        # 下次构建快照并开始发送的时间点；0.0 让首轮立即发送
        next_send = 0.0
        with zmq.Context() as context:  # type: ignore[attr-defined]
            try:
                while not self.stop_event.is_set():
                    now = time.monotonic()
                    # 到达发送周期：重新快照请求表并按 P 端点分组
                    if now >= next_send:
                        with self.state_lock:
                            # 锁内只做浅拷贝，快照后的分组与编码都在锁外
                            requests = list(self.requests.values())
                        groups: dict[tuple[str, int], set[str]] = defaultdict(set)
                        for host, port, remote_id in requests:
                            # set 去重：同一 request 重复登记也只续租一次
                            groups[host, port].add(remote_id)
                        # 本周期没有请求的端点：关闭连接，避免残留 socket 泄漏
                        for endpoint in peers.keys() - groups.keys():
                            self._close_peer(peers.pop(endpoint), poller)
                        for endpoint, ids in groups.items():
                            peer = peers.get(endpoint)
                            if peer is None:
                                # 首次见到该 P：建 REQ 连接；失败则跳过，下周期再试
                                peer = self._connect_peer(context, endpoint, poller)
                                if peer is None:
                                    continue
                                peers[endpoint] = peer
                            # Drain the current snapshot before starting another;
                            # slow ACKs must not repeatedly discard its tail.
                            # 仅在队列排空后装载新快照：上一批未 ACK 完就重装会丢尾部 id
                            if not peer.pending:
                                ids_list = tuple(ids)
                                # 把本批 id 切成 <=512 的多个帧；每帧记录条数用于日志
                                peer.pending = deque(
                                    (
                                        encoder.encode((HEARTBEAT_MSG, ids_list[i : i + MAX_HEARTBEAT_REQUESTS])),
                                        # 该帧实际携带的 id 数（末帧可能不足 512）
                                        min(MAX_HEARTBEAT_REQUESTS, len(ids_list) - i),
                                    )
                                    for i in range(0, len(ids_list), MAX_HEARTBEAT_REQUESTS)
                                )
                        next_send = now + self.interval
                    # 逐端点推进“收 ACK -> 发下一帧”的状态机
                    for endpoint, peer in list(peers.items()):
                        try:
                            # 若有在途消息，先尝试非阻塞收 ACK（REQ 必须一问一答）
                            if peer.ack_deadline:
                                try:
                                    response = peer.socket.recv(flags=zmq.NOBLOCK)  # type: ignore[attr-defined]
                                except zmq.Again:  # type: ignore[attr-defined]
                                    # 尚未收到：未超时就等下一轮；超时则抛错走重连
                                    if now < peer.ack_deadline:
                                        continue
                                    raise TimeoutError("heartbeat ACK timed out") from None
                                # 只接受固定 ACK 字面量，其他内容说明对端协议不匹配
                                if response != b"ACK":
                                    raise ValueError(f"Unexpected heartbeat ACK: {response!r}")
                                # ACK 到达：清空截止时间，允许发下一帧
                                peer.ack_deadline = 0.0
                            # 无在途消息且有排队帧：发送队首，并把 ACK 截止时间推到 now+1s
                            if peer.pending:
                                payload, request_count = peer.pending[0]
                                peer.socket.send(payload, flags=zmq.NOBLOCK)  # type: ignore[attr-defined]
                                peer.pending.popleft()
                                peer.ack_deadline = now + HEARTBEAT_ACK_TIMEOUT
                                logger.debug(
                                    "MooncakeHeartbeat event=send producer=%s:%d request_count=%d",
                                    *endpoint,
                                    request_count,
                                )
                        except zmq.Again:  # type: ignore[attr-defined]
                            # 发送缓冲区满：保持队首不动，下一轮再发
                            continue
                        except (zmq.ZMQError, TimeoutError, ValueError) as exc:  # type: ignore[attr-defined]
                            # 连接损坏/ACK 超时/协议错误：记录后丢弃该端点，下周期重建连接
                            logger.warning(
                                "Mooncake heartbeat failed for %s:%d; retrying next interval: %s: %s",
                                *endpoint,
                                type(exc).__name__,
                                exc,
                            )
                            self._close_peer(peers.pop(endpoint), poller)
                    # 有连接时最多阻塞 100ms 等 ACK；这也是本循环的最小节流粒度
                    if peers:
                        poller.poll(100)
                    else:
                        # An idle connector needs no periodic wakeup.
                        # 无连接时确认是否真的空闲：空表则无限等待新请求，否则等到下一个发送点
                        with self.state_lock:
                            idle = not self.requests
                        self.wake_event.wait(None if idle else max(0.0, next_send - time.monotonic()))
                        self.wake_event.clear()
                        # 被唤醒后立即重算快照，而不是等原定周期
                        next_send = 0.0
            except Exception:
                # 未预期异常终止线程：记录堆栈，finally 仍会清理所有 socket
                logger.exception("Mooncake heartbeat thread failed")
            finally:
                # 统一关闭剩余连接；linger=0 保证退出不被未发数据阻塞
                for peer in peers.values():
                    self._close_peer(peer, poller)

    @staticmethod
    def _connect_peer(context: Any, endpoint: tuple[str, int], poller: Any) -> _Peer | None:
        sock = None
        try:
            # REQ + connect（不 bind）：D 侧主动连 P 的心跳监听端口
            path = make_zmq_path("tcp", *endpoint)
            sock = make_zmq_socket(context, path, zmq.REQ, bind=False)  # type: ignore[attr-defined]
            # LINGER=0：close 时不等待未发送数据，线程能快速退出
            sock.setsockopt(zmq.LINGER, 0)  # type: ignore[attr-defined]
            # 注册 POLLIN 使 poll() 能感知 ACK 可读
            poller.register(sock, zmq.POLLIN)  # type: ignore[attr-defined]
            return _Peer(sock)
        except Exception:
            # 建连失败可能是对端未起：释放半开 socket，本周期跳过，下周期再试
            if sock is not None:
                sock.close(linger=0)
            logger.warning(
                "Cannot connect Mooncake heartbeat peer %s:%s; retrying next interval", *endpoint, exc_info=True
            )
            return None

    @staticmethod
    def _close_peer(peer: _Peer, poller: Any) -> None:
        # 先注销再关闭，避免 poller 持有已关闭 fd
        poller.unregister(peer.socket)
        peer.socket.close(linger=0)
