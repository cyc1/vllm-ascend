# =============================================================================
# 【源码阅读导读】LookupKeyClient / LookupKeyServer：池命中查询 IPC 通道
#
# 文件职责：
#   在 scheduler 进程与 rank0 worker 进程之间建立一条 ZMQ REQ/REP 通道：
#   scheduler 发“这些 hash 在池里连续命中多少 token”，rank0 worker 用
#   pool_worker.lookup_scheduler 查询存储后端并回复命中长度与尾部 key 边界。
#
# 在整体链路中的位置：
#   BaseKVPoolScheduler.get_num_new_matched_tokens
#     -> _lookup_external_hit_tokens
#       -> LookupKeyClient.lookup（ZMQ REQ）
#         -> LookupKeyServer 处理线程（ZMQ REP，运行在 rank0 worker）
#           -> BaseKVPoolWorker.lookup_scheduler
#             -> AscendStoreCoordinator / m_store.exists
#   结果回填 StoreLookupResult，最终生成 LoadSpec。
#
# 阅读顺序 / 关键类：
#   1. get_zmq_rpc_path_lookup：ipc 路径拼接（含 dp_rank 隔离）。
#   2. LookupKeyClient：encode 请求、发送、解码 (hit_length, boundaries)。
#   3. LookupKeyServer：REP 循环，区分 LOOKUP_MSG 与 RESET_MSG。
#
# 关键概念：
#   - LOOKUP_MSG 参数顺序：token_len、kv_group_ids、hbm_hit_tokens、hashes。
#   - hbm_hit_tokens：本地 HBM 已命中前缀，server 侧可与池命中合并。
#   - TailKeyBoundary：组内最后一个可恢复页所对应的 hash 边界。
#   - RESET_MSG：清空池（remove_all），仅 reset_cache 路径使用。
#
# 注意：
#   - 客户端 RCVTIMEO=1000ms，超时或 ZMQ 异常会关闭客户端并返回 0 命中，
#     即“查询失败退化为不命中”，保证调度不会被阻塞。
#   - REP socket 接收失败后协议状态未知，服务端直接退出循环，不再合成回复。
# =============================================================================

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import vllm.envs as envs
import zmq
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import StoreLookupResult, TailKeyBoundary
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.protocol import (  # type: ignore[import-not-found]
        LOOKUP_MSG,
        RESET_MSG,
        RESP_ERR,
        RESP_OK,
    )
else:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (
        LOOKUP_MSG,
        RESET_MSG,
        RESP_ERR,
        RESP_OK,
    )

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker


# 长度字段固定 4 字节大端：两端不必依赖 msgpack 的整数宽度，解析成本也最低。
# Request token counts are unsigned 32-bit values.
_LOOKUP_INT_BYTES_LEN = 4


# 拼出查询通道的 ipc 地址；scheduler 与 rank0 worker 必须各自算出完全相同的字符串才能对上。
def get_zmq_rpc_path_lookup(vllm_config: VllmConfig) -> str:
    # NOTE: This isolates lookup IPC paths only. MooncakeConnector (V1) worker
    # handshake ports and MooncakeConnectorV2 scheduler control ports may still
    # overlap ports reserved by other workers or components. DP indices do not
    # guarantee disjoint TCP port ranges.
    # Dense engines reset their compute DP rank, but retain their serving index.
    # dp_rank 参与路径，避免同一 base path 下的多个数据并行实例抢同一个 socket。
    dp_index = vllm_config.parallel_config.data_parallel_index
    # VLLM_RPC_BASE_PATH 是共享 ipc 目录，通常落在 /tmp 或容器挂载卷。
    base_url = envs.VLLM_RPC_BASE_PATH
    # 默认 0：即使未配置也生成稳定路径，不与 mooncake 的端口语义耦合。
    rpc_port = 0
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    if "lookup_rpc_port" in extra_config:
        # 优先使用专用端口，显式表达“这是命中查询通道”。
        rpc_port = extra_config["lookup_rpc_port"]
    elif "mooncake_rpc_port" in extra_config:
        # 兼容旧配置键：回退到 mooncake_rpc_port 并告警，留出迁移窗口。
        rpc_port = extra_config["mooncake_rpc_port"]
        logger.warning(
            "It is recommended to use the lookup_rpc_port, as the mooncake_rpc_port will be removed in the future."
        )
    logger.debug("Base URL: %s, RPC Port: %s", base_url, rpc_port)
    # ipc:// 前缀表示 Unix domain socket；端口 + dp_rank 共同保证读写两端唯一配对。
    return f"ipc://{base_url}/lookup_rpc_port_{rpc_port}_dp_rank{dp_index}"


# 【阅读提示】scheduler 侧客户端：每个 client 独占一个 zmq.Context 与 REQ socket，
# 路径由 lookup_rpc_port + data_parallel_index 决定。
# 注意 REQ 必须严格一问一答；异常时会主动 close，下次 lookup 再重建。
class LookupKeyClient:
    def __init__(self, vllm_config: VllmConfig):
        # encoder 无固定 schema：hash 列表与组 id 各自编码成一帧。
        self.encoder = MsgpackEncoder()
        # decoder 绑定响应类型 (hit_length, boundaries)，类型不符会在解码时立刻暴露协议错误。
        self.decoder = MsgpackDecoder(tuple[int, tuple[TailKeyBoundary, ...]])
        # 每个 client 独占 context：REQ 出错后只能整体重建，共享 context 会牵连其他组件。
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REQ,  # type: ignore[attr-defined]
            bind=False,  # 端点由 rank0 worker 的 REP socket 绑定，client 只 connect
        )
        # 1 秒超时，防止 server 卡死时把调度线程一起拖住；超时按 ZMQError 走失败降级。
        self.socket.setsockopt(zmq.RCVTIMEO, 1000)  # type: ignore[attr-defined]
        # 标记 client 已销毁，后续 lookup 不再复用这个 socket。
        self._closed = False

    # 【阅读提示】一次查询：把 token_len / group ids / hbm 命中 / hash 列表
    # 用 msgpack 编码后多帧发送，等待服务端返回 (hit_length, tail_boundaries)。
    # 任何异常都返回 StoreLookupResult(0)，把“查询失败”降级成“池不命中”。
    def lookup(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        kv_cache_group_ids: list[int] | None = None,
        hbm_hit_tokens: int = 0,
    ) -> StoreLookupResult:
        """Return the recoverable prefix length and per-group tail-key boundaries."""
        # 上次失败已关闭：不再重建 context，直接把“查不了”当成“不命中”。
        if self._closed:
            return StoreLookupResult(0)

        # 未指定组时默认组 0，兼容单组模型。
        kv_cache_group_ids = kv_cache_group_ids or [0]
        # BlockHash 是 bytes，转 hex 与 store 侧 key 的字符串表示保持一致。
        hash_strs = [h.hex() for h in block_hashes]
        # hash 与组 id 分开编码，server 按帧位置解析，不必猜长度。
        hash_frames = self.encoder.encode(hash_strs)
        kv_group_frames = self.encoder.encode(kv_cache_group_ids)
        # 帧顺序必须与 server 解析一致：TYPE / token_len / groups / hbm_hit / hashes。
        all_frames = [
            LOOKUP_MSG,  # 首帧固定为消息类型
            token_len.to_bytes(_LOOKUP_INT_BYTES_LEN, byteorder="big"),  # 请求 token 总数
            *kv_group_frames,  # 组 id 列表（可能多帧）
            hbm_hit_tokens.to_bytes(_LOOKUP_INT_BYTES_LEN, byteorder="big"),  # 本地 HBM 已命中
            *hash_frames,  # 待查询的 block hash
        ]
        try:
            # REQ 必须一问一答：send 后立即 recv；copy=False 避免复制可能很大的帧。
            self.socket.send_multipart(all_frames, copy=False)
            resp = self.socket.recv_multipart()
        except zmq.ZMQError:  # type: ignore[attr-defined]
            # 失败即 close：REQ 未收到回复时状态不确定，不能复用；返回 0 让调度继续。
            logger.exception("KV pool lookup failed; reporting 0 hit tokens")
            self.close()
            return StoreLookupResult(0)

        # 响应恰为 (hit_length, boundaries) 两元素，与 decoder 声明的类型对应。
        hit_length, boundaries = self.decoder.decode(resp)
        return StoreLookupResult(hit_length, boundaries)

    def reset(self) -> bool:
        """Ask rank 0 to drain queued puts, then ``remove_all(force=True)``."""
        # 复用同一条 REQ 通道清池：server 先 drain 队列再 remove_all，client 只等一个 ACK。
        self.socket.send(RESET_MSG)  # 单帧、无参数
        # 同步等待，超时由 RCVTIMEO 决定；异常向上抛，由调用方视为清池失败。
        resp = self.socket.recv()
        # 只认 RESP_OK；非 OK 说明 server 未真正清空，返回 False 让上层拒绝继续。
        return bytes(resp) == RESP_OK

    def close(self):
        # 幂等：lookup 失败与进程 shutdown 可能各调一次。
        if self._closed:
            return
        # 先置位，避免 close 过程中被重入。
        self._closed = True
        try:
            # linger=0 不等待未发出的数据，避免关闭时阻塞。
            self.socket.close(linger=0)
        finally:
            # Each client owns a private context. Close it too so repeated
            # lookup failures do not leak ZeroMQ IO threads.
            # 无论 socket 关闭是否成功都要终止 context，否则每次失败重建都会泄漏 IO 线程。
            self.ctx.term()

    @property
    def closed(self) -> bool:
        return self._closed


# 【阅读提示】rank0 worker 侧服务端：bind REP socket，后台 daemon 线程轮询请求。
# 收到 LOOKUP_MSG 后调用 pool_worker.lookup_scheduler（整块模式 use_layerwise=False），
# 收到 RESET_MSG 则执行 reset_store；未知消息回 RESP_ERR。
class LookupKeyServer:
    def __init__(
        self,
        pool_worker: BaseKVPoolWorker,
        vllm_config: VllmConfig,
    ):
        # server 端 decoder 无 schema：先按帧位置还原 LOOKUP_MSG 的参数。
        self.decoder = MsgpackDecoder()
        self.encoder = MsgpackEncoder()
        # 与 client 一样独占 context，关闭时整体释放。
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REP,  # type: ignore[attr-defined]
            bind=True,  # rank0 worker 持有 ipc 端点；同一路径只能有一个 bind 者
        )

        # 只做回调：真正的存储查询在 worker 进程内完成，服务端不复制存储逻辑。
        self.pool_worker = pool_worker
        # running=False 让 poll 循环在下一个 100ms 超时后退出。
        self.running = True
        # 保证 close 幂等。
        self._closed = False

        # 【阅读提示】服务线程主体：poller 100ms 超时循环，便于 running=False 时退出。
        # 收发任意一步失败都跳出循环，避免 REP socket 处于错误协议状态后继续应答。
        def process_request():
            # 事件驱动轮询，避免服务线程忙等占满 IO。
            poller = zmq.Poller()  # type: ignore[attr-defined]
            poller.register(self.socket, zmq.POLLIN)  # type: ignore[attr-defined]
            try:
                # 循环条件与 poll 超时配合：close 置 False 后线程最多 100ms 自行退出。
                while self.running:
                    # 100ms 只是为了让 running 检查有节奏，不是请求超时。
                    if not poller.poll(timeout=100):
                        continue

                    # A failed receive leaves a REP socket in an unknown
                    # protocol state. Do not try to send a synthetic reply.
                    try:
                        # copy=False 只取引用，避免复制可能很大的 hash 帧。
                        all_frames = self.socket.recv_multipart(copy=False)
                    except zmq.ZMQError:  # type: ignore[attr-defined]
                        # 仍 running 说明是意外失败；已 close 时静默退出，不刷错误日志。
                        if self.running:
                            logger.exception("Failed to receive KV pool lookup request")
                        break

                    try:
                        # 首帧是消息类型，其余帧按类型解释；转 bytes 便于与常量比较。
                        msg_type = bytes(all_frames[0])
                        if msg_type == LOOKUP_MSG:
                            # 整块查询：这条通道只服务非 layerwise 的 rank0。
                            token_len = int.from_bytes(all_frames[1], byteorder="big")
                            # 组 id 单独一帧，包成 list 保持帧边界。
                            kv_group_ids = self.decoder.decode([all_frames[2]])
                            hbm_hit_tokens = int.from_bytes(all_frames[3], byteorder="big")
                            # 剩余帧全是 hash 十六进制串，顺序与 client 发送一致。
                            hashes_str = self.decoder.decode(all_frames[4:])
                            result = self.pool_worker.lookup_scheduler(
                                token_len,
                                hashes_str,
                                kv_group_ids,
                                use_layerwise=False,  # 该通道只服务整块模式
                                hbm_hit_tokens=hbm_hit_tokens,  # 本地 HBM 命中，供合并
                            )
                            logger.debug(
                                "KV pool lookup response token_len=%d groups=%s hit_tokens=%d",
                                token_len,
                                kv_group_ids,
                                result.hit_length,
                            )
                            # 回复 (hit_length, boundaries)，client 的 decoder 按同一类型解码。
                            response = self.encoder.encode((result.hit_length, result.tail_key_boundaries))
                        elif msg_type == RESET_MSG:
                            # reset_store 只能在 worker 进程执行，scheduler 通过这条通道间接触发。
                            self.pool_worker.reset_store()
                            logger.info("AscendStore reset via remove_all succeeded.")
                            response = [RESP_OK]
                        else:
                            # 未知类型必须回 RESP_ERR，否则 client 的 REQ 会永远等不到应答。
                            logger.warning("LookupKeyServer received unknown msg_type: %r", msg_type)
                            response = [RESP_ERR]
                    except Exception as e:
                        # 单请求异常不能拖垮服务线程：记日志并回错误，保住后续查询。
                        logger.error("Error handling lookup request: %s", e)
                        response = [RESP_ERR]

                    try:
                        self.socket.send_multipart(response)
                    except zmq.ZMQError:  # type: ignore[attr-defined]
                        # send 失败同样让 REP 状态不可信，退出循环而不是继续应答。
                        if self.running:
                            logger.exception("Failed to send KV pool lookup response")
                        break
            finally:
                # 线程退出路径统一关 socket 与 context，保证 ipc 端点被释放。
                self.socket.close(linger=0)
                self.ctx.term()

        # daemon=True：worker 进程退出时线程随之结束，不阻塞解释器 shutdown。
        self.thread = threading.Thread(target=process_request, daemon=True)
        # 启动后立即返回；就绪由 bind 保证，client 首次 connect 可能稍晚。
        self.thread.start()

    def close(self):
        # close 只改标志并等待：socket 由服务线程在 finally 中关闭，避免跨线程关闭。
        if self._closed:
            return
        self._closed = True
        # poll 超时后线程看到 False 退出循环。
        self.running = False
        # 等线程真正完成清理，close 返回后 ipc 路径已可被重新 bind。
        self.thread.join()
