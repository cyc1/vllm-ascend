# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Layerwise proxy dispatch and scheduler metadata service for Mooncake Push."""

# =============================================================================
# 【源码阅读导读】Mooncake Push 调度器
#
# 文件职责：
#   Push 模式的控制面：
#   - D 侧把 block/拓扑/worker 地址异步 POST 到 proxy 的 /v1/metaserver；
#   - P 侧记录待发送 chunk，生成 PushSendReqMeta；
#   - D 侧提供 MooncakePushMetadataThread，供 P 查询 cache layout。
#
# 在整体链路中的位置：
#   D update_state_after_alloc -> POST metaserver -> proxy 转发 P
#     -> P update_state_after_alloc/build_connector_meta
#     -> P worker start_load_kv -> save_kv_layer -> wait_for_save。
#
# 阅读顺序 / 关键类：
#   1. MooncakePushConnectorScheduler.update_state_after_alloc：D/P 两侧分支；
#   2. build_connector_meta：P 侧 chunk 快照与 abort 通知；
#   3. request_finished：P 正常完成立即释放，取消请求延迟；
#   4. set_xfer_handshake_metadata_from_workers：D 侧启动 metadata 服务；
#   5. MooncakePushMetadataThread：校验 engine_id 并响应 GET_META。
#
# 关键概念：
#   - metaserver：proxy 的 /v1/metaserver 端点，负责把 D 的目标信息转给 P；
#   - remote_worker_addresses：D 每个 PP/PCP/TP worker 的完成通知地址；
#   - push_aborted_requests：P 取消时通知 D 的清理消息。
#
# 注意：
#   - 当前 P 抢占未支持（代码中有 TODO）；
#   - metaserver POST 是异步的，但线程池与 P 完成耦合；
#   - D 侧失败按请求粒度标记，不阻塞其它请求。
# =============================================================================

# 标准库：线程与时间工具
import threading
import time
# collections.abc 提供 Mapping 类型标注
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

# 第三方库：msgspec msgpack 编解码
import msgspec
# vLLM 上游：配置、block 类型、handshake 元数据、网络工具、请求状态
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorHandshakeMetadata
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.request import RequestStatus

# vllm-ascend：mooncake 基类/元数据/工具
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    GET_META_MSG,
    MooncakeBaseConnectorScheduler,
    MooncakeMetadataThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakeTransferMetadataGroups,
)
# metaserver 异步客户端（D 侧向 proxy POST）
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import MooncakeMetaserverClient

# TYPE_CHECKING 块：仅类型检查时导入
if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request


class MooncakePushMetadataThread(MooncakeMetadataThread):
    """D metadata service with startup confirmation and engine validation."""

    def start(self) -> None:
        # 先真正启动线程
        super().start()
        # 最多等待 10s 完成初始化
        if not self.ready_event.wait(timeout=10):
            # 启动失败先回收线程
            self.shutdown()
            # 超时向上抛出
            raise TimeoutError("Timed out starting D scheduler metadata thread")
        # 线程内部报错则向上抛出
        if self.error is not None:
            # 保留原始异常链
            raise RuntimeError("Mooncake scheduler metadata thread failed") from self.error

    def _handle_message(self, message: tuple) -> bytes | None:
        # 只接受指定 engine_id 的元数据查询
        if message != (GET_META_MSG, self.engine_id):
            # 返回错误载荷，避免泄漏其它引擎的布局
            return msgspec.msgpack.encode({"error": "Expected metadata query for this engine"})
        # 合法请求交给基类处理
        return super()._handle_message(message)


class MooncakePushConnectorScheduler(MooncakeBaseConnectorScheduler):
    """Publish D allocations through the layerwise proxy; track P sends."""

    def __init__(self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: "KVCacheConfig") -> None:
        # 调用基类初始化 side channel 与配置
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # D 侧 metadata 线程：对外提供 cache layout
        self._metadata_thread: MooncakePushMetadataThread | None = None
        # D 侧待接收表：request_id -> (Request, 块, 外部 token 数)
        self._reqs_pending_recv: dict[str, tuple[Request, BlockIds, int]] = {}
        # P 侧待发送表：request_id -> (Request, 块, 外部 token 数)
        self._reqs_need_send_layerwise: dict[str, tuple[Request, BlockIds, int]] = {}
        # P 侧已下发到 worker 的 request_id 集合
        self._reqs_sent_to_worker: set[str] = set()
        # P 侧延迟释放表：request_id -> 开始时刻
        self._reqs_need_send: dict[str, float] = {}
        # P 侧待通知 core 释放的表：request_id -> 时刻
        self._reqs_pending_send: dict[str, float] = {}
        # P 侧 abort 通知表：request_id -> 给 D 的清理信息
        self._reqs_aborted: dict[str, dict[str, Any]] = {}
        # D 侧各 PP/PCP/TP worker 的完成通知地址
        self._remote_worker_addresses: tuple[tuple[int, int, int, str], ...] = ()
        # D 侧创建 metaserver 客户端；P 侧为 None
        self.metaserver_client = MooncakeMetaserverClient() if self.kv_transfer_config.is_kv_consumer else None

    def shutdown(self) -> None:
        # 优先关闭异步 POST 客户端
        try:
            # 仅 D 侧存在该客户端
            if self.metaserver_client is not None:
                # 关闭线程池与连接
                self.metaserver_client.shutdown()
        finally:
            # 置空引用，保证可重复调用
            self.metaserver_client = None
            # 再停止 metadata 线程
            if self._metadata_thread is not None:
                try:
                    # 等待线程退出
                    self._metadata_thread.shutdown()
                finally:
                    # 置空引用
                    self._metadata_thread = None

    # 【阅读提示】Push 的关键分支：
    # - P 侧：只记录需要发送的请求与 block，等待 build_connector_meta 生成 chunk；
    # - D 侧：把 block/拓扑/worker 地址异步 POST 到 proxy 的 /v1/metaserver。
    # D 的 POST 不阻塞调度，但 HTTP 线程池与 P 完成耦合。
    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int) -> None:
        """Track P source allocations or queue D receives for worker metadata."""
        # 取出请求携带的传输参数
        params = request.kv_transfer_params
        # P 侧分支：只登记待发送请求
        if self.kv_transfer_config.is_kv_producer:
            # 非 Push decode 请求直接忽略
            if not params or not params.get("do_remote_decode"):
                # 非 Push 请求，直接返回
                return
            # D 侧声明 0 外部 token，无需发送
            if params["remote_num_external_tokens"] == 0:
                # 无需发送，直接返回
                return
            # 登记请求与块，等待 build_connector_meta 生成 chunk
            self._reqs_need_send_layerwise[request.request_id] = (
                request,
                tuple(list(group) for group in blocks.get_block_ids()),
                num_external_tokens,
            )
        # D 侧分支：把目标信息 POST 给 proxy
        else:
            # 非远程 prefill 请求忽略
            if not params or not params.get("do_remote_prefill"):
                # 非远程 prefill，直接返回
                return
            # 有外部 token 才需要接收
            if num_external_tokens > 0:
                # 登记待接收请求，等待下发给 worker
                self._reqs_pending_recv[request.request_id] = (
                    request,
                    tuple(list(group) for group in blocks.get_block_ids()),
                    num_external_tokens,
                )
            # 清零标志，保证只触发一次
            params["do_remote_prefill"] = False
            # 虚拟/健康探针请求
            if params.get("do_virtual", False):
                # Health probes complete locally without dispatching P through the proxy.
                # 本地完成，不经过 proxy 转发
                return
            # The proxy matches external IDs; workers retain the full D ID.
            # 去掉 D 侧内部后缀，proxy 用外部 ID 匹配
            external_request_id = request.request_id[:-9]
            # 构造发给 proxy 的目标信息
            message = dict(
                request_id=external_request_id,
                remote_request_id=request.request_id,
                token_ids=[],  # 仅传元数据，不带 token
                do_remote_prefill=False,
                do_remote_decode=True,
                remote_block_ids=tuple(  # 待读取的 D 侧块
                    tuple(group)
                    for group in self._get_transfer_block_ids(blocks.get_block_ids(), request.num_prompt_tokens)
                ),
                remote_block_size=self.group_block_size,  # 块大小分组
                remote_engine_id=self.engine_id,
                remote_host=self.side_channel_host,
                remote_port=self.side_channel_port,
                remote_tp_size=self.tp_size,
                remote_pp_size=self.pp_size,
                remote_pcp_size=self.pcp_size,
                remote_dcp_size=self.dcp_size,
                remote_num_computed_tokens=params["num_computed_tokens"],
                remote_num_external_tokens=num_external_tokens,
                remote_worker_addresses=self._remote_worker_addresses,  # worker 完成通知地址
            )
            # D 角色必须有 metaserver 客户端
            assert self.metaserver_client is not None
            # 异步投递，不阻塞调度
            self.metaserver_client.submit(request.request_id, params.get("metaserver"), message)

    # 【阅读提示】P 侧为每个 scheduled chunk 生成 PushSendReqMeta；
    # 同时把取消/abort 通知放进 meta。has_sync_kv_loads=True 保证
    # 即使本 step 没有真正 forward，worker 也会准备请求状态。
    def build_connector_meta(self, scheduler_output: "SchedulerOutput") -> MooncakeConnectorMetadata:
        # 创建本 step 的元数据容器
        meta = MooncakeConnectorMetadata()
        # P 侧：生成逐层发送的 chunk
        if self.kv_transfer_config.is_kv_producer:
            # TODO: propagate P preemption to workers and retire the old transfer
            # before core reuses its blocks; resumed requests need fresh progress.
            # Updating resumed block IDs alone does not provide that handshake.
            # Ordinary request cancellation is handled by request_finished below.
            # The current deployment assumes P requests are not preempted.
            # 本 step 复用的 cached 请求
            cached_reqs = scheduler_output.scheduled_cached_reqs
            # 把 cached 请求的计算进度整理成映射
            num_computed_tokens = dict(zip(cached_reqs.req_ids, cached_reqs.num_computed_tokens))
            # 新请求也补进进度映射
            for req in scheduler_output.scheduled_new_reqs:
                num_computed_tokens[req.req_id] = req.num_computed_tokens
            # 为被复用请求追加新分配的块
            for req_id, new_blocks in zip(cached_reqs.req_ids, cached_reqs.new_block_ids):
                # 跳过未在本连接器登记的请求
                if req_id not in self._reqs_need_send_layerwise:
                    # 继续下一个
                    continue
                # 取出登记时的请求与块快照
                request, block_ids, num_external_tokens = self._reqs_need_send_layerwise[req_id]
                # 有新分配的块则拼接
                if new_blocks is not None:
                    # 按 group 拼接旧块与新块
                    block_ids = tuple(old + new for old, new in zip(block_ids, new_blocks, strict=True))
                    # 写回更新后的块列表
                    self._reqs_need_send_layerwise[req_id] = request, block_ids, num_external_tokens
            # 遍历本 step 实际调度的请求
            for req_id, num_scheduled_tokens in scheduler_output.num_scheduled_tokens.items():
                # 已登记延迟释放或未登记的请求跳过
                if req_id not in self._reqs_need_send_layerwise or req_id in self._reqs_need_send:
                    # 继续下一个
                    continue
                # 取出请求与块快照
                request, block_ids, num_external_tokens = self._reqs_need_send_layerwise[req_id]
                # 查询本地已计算的 token 数
                local_num_computed_tokens = num_computed_tokens[req_id]
                # prompt 已算完，无需再发送
                if local_num_computed_tokens >= request.num_prompt_tokens:
                    # 继续下一个
                    continue
                # 登记一个待发送的 Push 请求
                meta.add_new_push_send_req(
                    request_id=req_id,
                    # Match D's transfer table: the final Mamba block must be
                    # the prompt state, not a speculative lookahead block.
                    local_block_ids=self._get_transfer_block_ids(block_ids, request.num_prompt_tokens),
                    num_prompt_tokens=request.num_prompt_tokens,
                    num_computed_tokens=local_num_computed_tokens,
                    num_scheduled_tokens=min(  # 截断到 prompt 剩余长度
                        num_scheduled_tokens, request.num_prompt_tokens - local_num_computed_tokens
                    ),
                    kv_transfer_params=request.kv_transfer_params,
                    num_external_tokens=num_external_tokens,
                )
                # 记录已下发，用于区分取消时机
                self._reqs_sent_to_worker.add(req_id)
            # These notifications must also be delivered in connector-only steps.
            # 把待释放通知随 meta 下发
            meta.requests_to_send = self._reqs_pending_send
            # 重置，避免重复通知
            self._reqs_pending_send = {}
            # 把 abort 通知随 meta 下发
            meta.push_aborted_requests = self._reqs_aborted
            # 重置 abort 表
            self._reqs_aborted = {}
            # P layer hooks need request state before forward, including steps
            # that only drain outstanding transfers or process cancellations.
            # 有任一待处理项就需要 worker 提前准备请求状态
            if self._reqs_need_send_layerwise or meta.requests_to_send or meta.push_aborted_requests:
                # 强制本 step 同步准备 KV 加载状态
                scheduler_output.has_sync_kv_loads = True

        else:
            # Poll without waiting, including connector-only steps. Workers
            # decide when failed receives are safe to release.
            # 非阻塞取回 proxy 上报的失败请求
            if self.metaserver_client is not None:
                # 交给 worker 决定何时可安全释放
                meta.push_failed_requests = self.metaserver_client.get_failed_requests()
            # 逐个下发待接收请求
            for req_id, (req, block_ids, num_external_tokens) in self._reqs_pending_recv.items():
                # 下发前传输参数必须仍在
                assert req.kv_transfer_params is not None
                # 登记接收请求及其传输参数
                meta.add_new_push_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    num_external_tokens=num_external_tokens,
                    kv_transfer_params=req.kv_transfer_params,
                )
            # 下发后清空，避免重复下发
            self._reqs_pending_recv.clear()
        # 返回本 step 的元数据
        return meta

    # 【阅读提示】Push 的释放策略与 Pull 不同：
    # - P 正常完成：KV 已经通过 wait_for_save 排空，可立即释放；
    # - P 取消：可能仍有 WRITE 在读源 block，必须延迟到 finished_sending。
    def request_finished(self, request: "Request", block_ids: BlockIds) -> tuple[bool, dict[str, Any] | None]:
        # D 侧分支：只处理虚拟请求的清理
        if not self.kv_transfer_config.is_kv_producer:
            # 取出传输参数
            params = request.kv_transfer_params
            # 虚拟请求不占用远端块
            if params is not None and params.get("do_virtual", False):
                # 移除待接收登记
                self._reqs_pending_recv.pop(request.request_id, None)
                # 清零标志
                params["do_remote_prefill"] = False
            # Core pins cancelled D receives until finished_recving.
            # D 侧不在此处延迟释放
            return False, None
        # P 侧开始处理
        req_id = request.request_id
        # 取出传输参数
        params = request.kv_transfer_params
        # 非 Push 请求无需处理
        if not params or not params.get("do_remote_decode"):
            # 无需处理，直接返回
            return False, None
        # 区分正常完成与取消（含抢占/abort）
        normal_finish = request.status in (RequestStatus.FINISHED_LENGTH_CAPPED, RequestStatus.FINISHED_STOPPED)
        # 非正常结束：准备 abort 通知
        if not normal_finish:
            # Notify workers even if cancellation precedes the first dispatch.
            # 记录给 D 的清理信息（含 worker 地址）
            self._reqs_aborted[req_id] = dict(
                remote_request_id=params["remote_request_id"],
                remote_engine_id=params["remote_engine_id"],
                remote_worker_addresses=tuple(tuple(address) for address in params["remote_worker_addresses"]),
            )
        # 从未登记的请求无需延迟释放
        if req_id not in self._reqs_need_send_layerwise:
            # 未登记过，直接返回
            return False, None
        # Normal prefill output is returned only after the worker's send barrier.
        # Transfer failures are reported to D through the worker's DONE status.
        # 正常完成或尚未下发：可立即释放
        if normal_finish or req_id not in self._reqs_sent_to_worker:
            # 已下发且正常完成：下个 step 通知 core 释放
            if normal_finish and req_id in self._reqs_sent_to_worker:
                # Retire worker bookkeeping on the next step; KV is already safe to free.
                # 登记待通知，附带当前时间
                self._reqs_pending_send[req_id] = time.monotonic()
            # 清理已下发标记
            self._reqs_sent_to_worker.discard(req_id)
            # 移出待发送表
            self._reqs_need_send_layerwise.pop(req_id)
            # 不延迟释放
            return False, None
        # Includes cancellation: submitted WRITEs may still read P blocks.
        # 取消且已下发：延迟释放，登记开始时刻
        self._reqs_need_send[req_id] = time.monotonic()
        # 同时登记待通知，交给下个 step
        self._reqs_pending_send[req_id] = self._reqs_need_send[req_id]
        # 要求 core 延迟释放这些块
        return True, None

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        # D 侧无需处理
        if not self.kv_transfer_config.is_kv_producer:
            # D 侧不处理，直接返回
            return
        # 收集本 step 真正完成发送的请求
        finished_sending: set[str] = set()
        # 遍历 worker 上报的发送完成
        for req_id in connector_output.finished_sending or ():
            # 只处理此前登记为延迟释放的请求
            if req_id in self._reqs_need_send:
                # 加入结果集合
                finished_sending.add(req_id)
                # 从延迟释放表移除
                self._reqs_need_send.pop(req_id)
                # 清理已下发标记
                self._reqs_sent_to_worker.discard(req_id)
                # 移出待发送表
                self._reqs_need_send_layerwise.pop(req_id)
                # 清理待通知表
                self._reqs_pending_send.pop(req_id, None)
                # 清理 abort 表
                self._reqs_aborted.pop(req_id, None)
        # Normal requests were already freed; only delayed cancellations need
        # finished_sending forwarded to core.
        # 交回 core 触发实际释放
        connector_output.finished_sending = finished_sending or None

    # 【阅读提示】D 侧启动 MooncakePushMetadataThread，对外提供 cache layout；
    # 同时把每个 D worker 的 completion address 收集到 _remote_worker_addresses，
    # 后续 P 用这些地址发送 DONE。
    def set_xfer_handshake_metadata_from_workers(
        self, metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata]
    ) -> None:
        """Serve D cache layouts and publish its worker completion endpoints."""
        # 仅 D 侧（consumer）需要该服务
        if self.kv_transfer_config.is_kv_producer:
            # P 侧无需该服务，直接返回
            return
        # 是否启用 KVPP 层间流水
        use_kv_pp = self.ascend_config.kvpp_config.size > 1
        # KVPP 与 DCP 不兼容
        if use_kv_pp and self.dcp_size != 1:
            # 配置冲突直接报错
            raise ValueError("Mooncake KVPP cannot be combined with DCP")
        # 创建 metadata 线程，等待首条握手
        thread = MooncakePushMetadataThread(
            self.side_channel_host,
            self.side_channel_port,
            self.engine_id,
            metadata,
            self.tp_size,
            self.pp_size,
            self.pcp_size,
            self.dcp_size,
            use_kv_pp,
            # 传入就绪事件，由 start 内部等待
            threading.Event(),
        )
        # 已存在线程：校验后可复用
        if self._metadata_thread is not None:
            # 旧线程出错则向上抛出
            if self._metadata_thread.error is not None:
                # 保留原始异常
                raise RuntimeError("Mooncake scheduler metadata thread failed") from self._metadata_thread.error
            # 元数据变化不支持热替换
            if self._metadata_thread.encoded_metadata != thread.encoded_metadata:
                # 直接报错
                raise RuntimeError("Replacing active D worker metadata is not supported")
            # 元数据一致，复用旧线程
            return
        # 启动失败需要回收
        try:
            # 启动线程并等待就绪
            thread.start()
        except Exception:
            # 先回收再抛出
            thread.shutdown()
            # 向上抛出
            raise
        # 保存线程引用
        self._metadata_thread = thread
        # 解码元数据，提取各组 worker 地址
        groups: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
            thread.encoded_metadata, type=MooncakeTransferMetadataGroups
        )
        # 按 PP/PCP/TP 维度展开 worker 地址
        self._remote_worker_addresses = tuple(
            (pp_rank, pcp_rank, tp_rank, make_zmq_path("tcp", worker.local_ip, worker.handshake_port))
            for pp_rank, pp in groups.metadata_by_pp_rank.items()
            for pcp_rank, pcp in pp.metadata_by_pcp_rank.items()
            for tp_rank, worker in pcp.metadata_by_tp_rank.items()
        )
