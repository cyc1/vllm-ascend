# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Worker-side implementation entry point for Mooncake pull transfers."""

# =============================================================================
# 【源码阅读导读】Mooncake Pull Worker 与接收线程
#
# 文件职责：
#   D 侧 worker 的常驻接收线程：从 P scheduler 拉取 handshake 元数据，
#   计算本地/远端 TP/PP/PCP/DCP 分片与地址，提交 Mooncake batch READ，
#   并把完成/失败结果回传给 vLLM。
#
# 在整体链路中的位置：
#   start_load_kv(metadata) -> MooncakePullRecvingThread.add_requests
#     -> _process_next_request -> _submit_transfer_group
#     -> global_te.batch_transfer_sync_read
#     -> finished_requests -> get_transfer_results。
#
# 阅读顺序 / 关键类：
#   1. MooncakePullRecvingThread.run：队列消费与线程初始化；
#   2. _process_next_request：单个远端 engine 的元数据查询与提交；
#   3. _submit_transfer_group：按 TP/PP/PCP/DCP 规划传输；
#   4. _build_remote_transfer_layout：地址/stride/shape 展开；
#   5. MooncakePullConnectorWorker.register_kv_caches / start_load_kv；
#   6. _MemFabricPullWorker：MemFabric 传输适配。
#
# 关键概念：
#   - request grouping：同一 remote engine 的请求批量处理；
#   - TP 分片：P/D TP 不等时按 head/block 选择远端 rank；
#   - failure isolation：单个请求失败只标记该请求，不拖垮线程。
#
# 注意：
#   - READ 提交失败也必须 drain 已提交的 future，避免 block 提前复用；
#   - get_block_ids_with_load_errors 用于 recompute 回退。
# =============================================================================

# 标准库：queue/threading 构建接收线程与完成通知，futures 提供并发桶执行
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import suppress
from typing import Any, TypeVar

# 三方：msgspec 编解码线上元数据，numpy 生成批量地址数组，zmq 做控制面 RPC
import msgspec
import numpy as np
import numpy.typing as npt
import torch
import zmq
# vLLM 上游：配置、传输结果类型、cdiv 向上取整、ZMQ 路径与 KV spec
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)

# vllm-ascend 内部：spec 兼容层、元数据类型、MemFabric 适配与 batch READ 引擎
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendSFAIndexerCacheSpec,
    is_circular_kv_cache_spec,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import (
    MooncakeBaseConnectorWorker,
    MooncakeTransferAddressMixin,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakePPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport import _MemFabricTransport
# 本模块工具：SizedDict 缓存元数据，ensure_zmq_* 重试，worker_rank_to_dcp_rank 做 DCP 映射
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    SizedDict,
    ensure_zmq_recv,
    ensure_zmq_send,
    worker_rank_to_dcp_rank,
    zmq_ctx,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
    batch_transfer_sync_read,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    as_uint64_transfer_array,
    concat_uint64_chunks,
)


class MooncakePullRecvingThread(threading.Thread, MooncakeTransferAddressMixin):
    """D-side execution thread for Mooncake pull requests.

    The queue/result lifecycle is intentionally implemented separately from
    the transfer algorithm. Metadata lookup, block mapping, and Mooncake READ
    submission belong in the selected queue-processing strategy.
    """

    def __init__(
        self,
        engine: Any,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        kv_cache_specs: list[KVCacheSpec],
        layer_name_to_group_index: dict[str, int],
        layer_name_to_spec_index: dict[str, int],
        local_metadata: MooncakeTransferMetadata,
        tp_rank: int,
        tp_size: int,
        pp_rank: int,
        pp_size: int,
        dp_rank: int,
        dp_size: int,
        pcp_rank: int,
        pcp_size: int,
        dcp_rank: int,
        dcp_size: int,
        device: Any,
        ready_event: threading.Event,
    ) -> None:
        # 守护线程：随主进程退出；name 便于在日志/线程栈中定位
        super().__init__(daemon=True, name="MooncakePullRecvingThread")
        # 传输引擎由 worker 传入（与本地注册同一实例），保证 READ 的目标地址空间一致
        self.engine = engine
        self.vllm_config = vllm_config
        # 传输模式决定队列消费策略：request 逐请求独立完成，batch 整批屏障
        self.pull_transfer_mode = self._get_pull_transfer_mode(vllm_config)
        # 把策略解析成方法引用，run 循环里不再做字符串比较
        self._process_next = (
            self._process_next_request if self.pull_transfer_mode == "request" else self._process_next_batch
        )
        # 保存连接器配置与层→group/spec 映射，供后续按 spec 选择分片策略
        self.model_config = vllm_config.model_config
        self.kv_cache_config = kv_cache_config
        self.kv_cache_specs = kv_cache_specs
        self.layer_name_to_group_index = layer_name_to_group_index
        self.layer_name_to_spec_index = layer_name_to_spec_index
        self.local_metadata = local_metadata

        # block_size 是调度粒度，layer_block_sizes 决定逻辑块到物理块的换算
        self.block_size = local_metadata.block_size
        self.layer_names = local_metadata.layer_names
        self.layer_block_sizes = local_metadata.layer_block_sizes
        self.group_indices = local_metadata.group_indices
        # spec_indices 把层名映射回 spec 下标，pull 侧按 spec 决定 TP/DCP 分片策略
        self.spec_indices = [layer_name_to_spec_index[layer_name] for layer_name in self.layer_names]
        # 每层每 tensor 的基址/stride/长度/shape 与注册顺序一一对应，是 READ 的本地地址来源
        self.kv_caches_base_addr = local_metadata.kv_caches_base_addr
        self.block_strides = local_metadata.block_strides
        self.block_lens = local_metadata.block_lens
        self.block_shapes = local_metadata.block_shapes
        self.block_size_scales = local_metadata.block_size_scales

        # MLA 模型的 KV 只有一份，head 维固定为 1，TP 分组逻辑与 GQA 不同
        self.use_mla = self.model_config.is_deepseek_mla
        hf_text_config = self.model_config.hf_text_config
        # num_key_value_heads 用于推断总 head 数与 P/D head 区间
        self.num_key_value_heads = getattr(hf_text_config, "num_key_value_heads", 0)
        # 投机解码会多出 draft token 的 block，Mamba 分支需要用它定位最后一块
        speculative_config = vllm_config.speculative_config
        self.num_speculative_tokens = speculative_config.num_speculative_tokens if speculative_config is not None else 0

        # 记录本 worker 的并行 rank，供地址计算时与远端拓扑比较
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.pcp_rank = pcp_rank
        self.pcp_size = pcp_size
        self.dcp_rank = dcp_rank
        self.dcp_size = dcp_size
        self.device = device
        self.ready_event = ready_event
        # 独立线程池执行每个 PP/PCP/TP 桶的 READ，initializer 保证池内线程绑到同一 NPU
        self.executor = ThreadPoolExecutor(
            max_workers=MooncakeBaseConnectorWorker._get_transfer_max_workers(vllm_config),
            initializer=torch.npu.set_device,  # 池内线程绑定同一 NPU
            initargs=(self.device,),  # 绑定到本 worker 的设备序号
        )
        # 只有单 group 时失败 block 才能无歧义上报，多 group 需按 group 精确映射
        self.can_report_invalid_block_ids = len(kv_cache_config.kv_cache_groups) == 1
        # msgspec 编解码器：Encoder 发 GET_META，Decoder 按结构解码远端元数据
        self.encoder = msgspec.msgpack.Encoder()
        self.decoder: msgspec.msgpack.Decoder[MooncakeTransferMetadataGroups] = msgspec.msgpack.Decoder(
            MooncakeTransferMetadataGroups
        )
        # 远端元数据按 engine 缓存，避免每次请求重复 GET_META（SizedDict 有容量上限）
        self.remote_metadata: SizedDict[str, MooncakeTransferMetadataGroups] = SizedDict()
        # Candidate producer TP ranks cached independently for each engine:
        # engine_id -> remote_pp_rank -> (local_layer_index, remote_layer_index)
        # -> candidate_groups. Each outer candidate group represents one
        # remote head/TP piece required by this local worker. With remote DCP=1,
        # ranks inside a group are interchangeable replicas and one is selected;
        # with remote DCP>1, they are the DCP shards that jointly provide it.
        # 候选 TP 分组按 engine→PP→层对 缓存，DCP=1 时组内是副本，DCP>1 时是协作分片
        self.remote_tp_rank_groups: SizedDict[str, dict[int, dict[tuple[int, int], list[list[int]]]]] = SizedDict()
        # engine_id -> remote_pp_rank
        # -> [(local_layer_index, remote_layer_index), ...]
        # 层对缓存（本地层下标, 远端层下标），表示两端同名层的对齐关系
        self.remote_layer_index_pairs: SizedDict[str, dict[int, list[tuple[int, int]]]] = SizedDict()
        # 请求队列元素是 (remote_engine_id, 该 engine 的一批请求)，保证元数据只查一次
        self.request_queue: queue.Queue[tuple[str, dict[str, ReqMeta]]] = queue.Queue()
        # 完成队列用 SimpleQueue：无锁，只需 put/get_nowait，避免主线程等待
        self.finished_requests: queue.SimpleQueue[tuple[str, bool]] = queue.SimpleQueue()
        # 失败 block 集合由接收线程写、主线程 drain，必须加锁
        self.invalid_block_ids: set[int] = set()
        self.invalid_block_ids_lock = threading.Lock()
        # 构造末尾保证元数据非空，后续可直接按属性访问，不必到处判空
        assert self.local_metadata is not None

    def add_not_transfer_request(self, request_id: str) -> None:
        """Complete a health probe without reading producer KV cache."""
        # 健康探针/虚拟请求：不产生 READ，直接以成功完成上报，让调度流程可以推进
        self.finished_requests.put((request_id, False))

    @staticmethod
    def _get_pull_transfer_mode(vllm_config: VllmConfig) -> str:
        assert vllm_config.kv_transfer_config is not None
        # 模式来自 extra_config，默认 request；非法值直接报错，避免运行期才暴露
        mode = vllm_config.kv_transfer_config.get_from_extra_config("pull_transfer_mode", "request")
        if mode not in ("batch", "request"):
            raise ValueError(f"Mooncake pull_transfer_mode must be 'batch' or 'request', got {mode!r}")
        return mode

    def add_requests(
        self,
        remote_engine_id: str,
        requests: dict[str, ReqMeta],
    ) -> None:
        """Queue requests for one remote engine."""
        # 空批次不入队，否则接收线程会取到空 dict 并做一次无意义的元数据查询
        if requests:
            self.request_queue.put((remote_engine_id, requests))

    def get_and_clear_finished_requests(self) -> KVConnectorTransferResults:
        """Drain completion and failure together for each finished request."""
        # 一次 drain 完所有完成事件，同时填充 finished 与 failed 两个集合
        results = KVConnectorTransferResults()
        while True:
            try:
                # get_nowait + queue.Empty 作为退出条件：清空即返回，不阻塞调度主循环
                request_id, failed = self.finished_requests.get_nowait()
            except queue.Empty:
                return results
            # 成功也进 finished_recving，失败额外进 failed_recving 供 recompute 使用
            results.finished_recving.add(request_id)
            if failed:
                results.failed_recving.add(request_id)

    def get_and_clear_invalid_block_ids(self) -> set[int]:
        """Drain local block IDs affected by failed pull attempts."""
        # 交换引用而不是 clear：拿到集合后立刻释放锁，不长时间阻塞接收线程
        with self.invalid_block_ids_lock:
            invalid_block_ids = self.invalid_block_ids
            self.invalid_block_ids = set()
        return invalid_block_ids

    # 【阅读提示】接收线程常驻：设置 NPU device 后进入队列循环。
    # run() 本身不处理传输，具体逻辑在 _process_next_request/_process_next_batch。
    def run(self) -> None:
        """Consume queued requests and invoke the transfer implementation."""
        # 线程必须在自己的上下文里设置 NPU device，否则线程池算子会绑到错误的卡
        torch.npu.set_device(self.device)
        # ready_event 让 register_kv_caches 确认线程已起来，避免请求入队后无人消费
        self.ready_event.set()
        while True:
            # 常驻循环：队列为空时阻塞在 _process_next 里的 request_queue.get()
            self._process_next()

    # 【阅读提示】按 remote engine 取元数据，然后逐个请求提交 READ。
    # 元数据查询失败时，所有请求直接标记失败且不提交 READ；
    # 单个请求提交失败也只影响该请求。
    def _process_next_request(self) -> None:
        """Process one queue item with independent request completion."""
        # 取一条 (engine, 请求批)：同一批共享一次远端元数据查询
        remote_engine_id, requests = self.request_queue.get()
        try:
            try:
                # 同 engine 的请求必须指向同一 scheduler 端点，否则无法用一份元数据算地址
                endpoints = {(request.remote_host, request.remote_port) for request in requests.values()}
                # 端点唯一性由 _get_remote_endpoint 保证；GET_META 失败会走整批失败分支
                remote_host, remote_port = self._get_remote_endpoint(endpoints)
                remote_metadata = self._get_remote_metadata(remote_engine_id, remote_host, remote_port)
            # 元数据查询失败：尚未提交任何 READ，可让整批请求立即以失败结束
            except Exception:
                # No READs have been submitted, so all requests can finish immediately.
                logger.exception("Mooncake request metadata lookup failed for remote engine %s", remote_engine_id)
                # 逐请求标记失败并上报；此时没有 in-flight block，无需 drain
                for request_id, request in requests.items():
                    self._finish_request(request_id, request, True)
                return

            # 逐请求独立提交：一个请求失败不会影响同批其他请求
            for selection_index, (request_id, request) in enumerate(requests.items()):
                try:
                    # selection_index 用于副本 round-robin 选远端 TP rank，把多请求摊到副本上
                    futures, error = self._submit_transfer_group(
                        remote_engine_id, remote_metadata, {request_id: request}, selection_index
                    )
                    # 即使只提交了一部分，也要把已提交 future 交给跟踪器 drain
                    # Partial submission failures must drain already submitted READs too.
                    self._track_request(request_id, request, futures, error)
                except Exception:
                    # 单请求异常只记录不中断整批：未知 in-flight block 保留，绝不提前释放
                    # Retain this request's unknown in-flight blocks, but continue the group.
                    logger.exception(
                        "Unexpected Mooncake processing failure for request %s from remote engine %s",
                        request_id,
                        remote_engine_id,
                    )
        # 外层兜底：未预期异常不能让线程退出，否则后续请求永远得不到完成通知
        except Exception:
            # Retain unknown in-flight blocks rather than publish unsafe completion.
            logger.exception("Unexpected Mooncake request processing failure for remote engine %s", remote_engine_id)
        # 无论成功失败都要 task_done，保证队列的计数语义正确
        finally:
            self.request_queue.task_done()

    def _process_next_batch(self) -> None:
        """Process one queue item with a batch completion barrier."""
        # batch 模式：整批共享元数据与完成屏障，任一桶失败则整批标记失败
        remote_engine_id, requests = self.request_queue.get()
        try:
            # failed_request_ids 收集失败桶影响的请求，最后统一上报
            failed_request_ids: set[str] = set()
            # future → (pp, pcp, tp, 该桶覆盖的请求集合)，失败时据此定位受影响请求
            future_to_task: dict[Future[None], tuple[int, int, int, set[str]]] = {}
            try:
                # 同一 engine 的请求端点必须唯一，否则元数据无法共用
                endpoints = {(request.remote_host, request.remote_port) for request in requests.values()}
                remote_host, remote_port = self._get_remote_endpoint(endpoints)
                remote_metadata = self._get_remote_metadata(remote_engine_id, remote_host, remote_port)
                # 提交所有桶；submission_error 表示部分桶未提交成功，已提交的仍需等待
                future_to_task, submission_error = self._submit_transfer_group(
                    remote_engine_id, remote_metadata, requests
                )
                # as_completed 逐个收割：某个桶失败只标记它覆盖的请求
                for future in as_completed(future_to_task):
                    remote_pp_rank, remote_pcp_rank, remote_tp_rank, request_ids = future_to_task[future]
                    # future.result() 会重新抛出桶内异常，必须捕获以免中断其他桶的收割
                    try:
                        future.result()
                    except Exception:
                        logger.exception(
                            "Mooncake transfer task failed for remote PP rank %s, PCP rank %s, TP rank %s, requests=%s",
                            remote_pp_rank,
                            remote_pcp_rank,
                            remote_tp_rank,
                            sorted(request_ids),
                        )
                        failed_request_ids.update(request_ids)

                # 提交阶段的错误推迟到收割完再抛，保证已提交 READ 都被等待
                if submission_error is not None:
                    raise submission_error
            # 兜底分支：任何异常都视为整批失败，并 drain 所有未完成 future
            except Exception:
                failed_request_ids = set(requests)
                # An aggregation/bookkeeping exception can interrupt as_completed.
                # Drain all known READs before the finally block publishes failures.
                # 未知状态的 READ 必须等待结束，否则 block 可能被复用后仍在写入
                for future in future_to_task:
                    if not future.done():
                        with suppress(Exception):
                            future.result()
                logger.exception(
                    "Mooncake batch pull failed for remote engine %s, marking batch requests failed: %s",
                    remote_engine_id,
                    sorted(failed_request_ids),
                )
            # 统一发布完成：失败请求同时进 invalid_block_ids，供 recompute 使用
            finally:
                for request_id, request in requests.items():
                    self._finish_request(request_id, request, request_id in failed_request_ids)
        except Exception:
            # Retain unknown in-flight blocks rather than publish unsafe completion.
            # 线程级兜底：异常只记录，绝不能让接收线程退出，否则后续请求永远等不到完成
            logger.exception("Unexpected Mooncake batch processing failure for remote engine %s", remote_engine_id)
        finally:
            # 兜底路径同样要归还队列计数，否则队列计数会永久泄漏
            self.request_queue.task_done()

    def _finish_request(self, request_id: str, request: ReqMeta, failed: bool) -> None:
        """Publish completion only after all submitted reads have stopped."""
        # 先登记失败 block，再发布完成事件，顺序不能反
        if failed:
            self._mark_request_failed(request)
        # SimpleQueue.put 线程安全，主线程通过 get_and_clear_finished_requests 消费
        self.finished_requests.put((request_id, failed))

    def _track_request(
        self,
        request_id: str,
        request: ReqMeta,
        future_to_task: dict[Future[None], tuple[int, int, int, set[str]]],
        submission_error: Exception | None,
    ) -> None:
        """Track completion without occupying a pool thread to wait for it."""
        # Track every future before adding callbacks: completed futures invoke
        # callbacks immediately. Even after a partial submission failure, wait
        # for every submitted READ before allowing the request's blocks to free.
        # 复制一份 future 集合作为待完成计数，回调在锁内 discard
        pending = set(future_to_task)
        # 提交阶段已失败的请求从一开始就标记 failed，但仍需等已提交 READ 结束
        failed = submission_error is not None
        if submission_error is not None:
            logger.error("Mooncake request %s submission failed: %s", request_id, submission_error)
        # 没有任何在途 READ 时直接完成，无需注册回调
        if not pending:
            self._finish_request(request_id, request, failed)
            return
        # 用锁保护 (registering, pending, failed) 三元状态，避免回调与注册竞态
        completion_lock = threading.Lock()
        # registering 期间即使 pending 已空也不能提前完成，防止回调在注册前触发
        registering = True
        finished = False

        # finish_if_ready 是唯一完成出口，且必须持锁调用，保证只完成一次
        def finish_if_ready() -> None:
            nonlocal finished
            # Called under completion_lock, including from the fallback path.
            # 三个条件缺一不可：注册结束、无在途 READ、且从未发布过完成
            if not registering and not pending and not finished:
                self._finish_request(request_id, request, failed)
                finished = True

        # 回调只做三件事：取结果、累计失败、移除自身；完成判定交给 finish_if_ready
        def on_done(future: Future[None]) -> None:
            nonlocal failed
            task_failed = False
            # result() 会重抛桶内 READ 异常：这里吞掉并记为失败，等统一完成判定
            try:
                future.result()
            except Exception:
                task_failed = True
                logger.exception("Mooncake transfer task failed for request %s", request_id)
            # 已在别处失败（如提交错误）时保持 failed=True，不因单个 future 成功而覆盖
            with completion_lock:
                failed = failed or task_failed
                pending.discard(future)
                finish_if_ready()

        # 注册回调：已完成的 future 会立即同步执行回调，registering 标志必须已就位
        try:
            for future in future_to_task:
                future.add_done_callback(on_done)
        # 回调注册本身失败时标记请求失败，并退化为同步 drain
        except Exception:
            with completion_lock:
                failed = True
            logger.exception("Mooncake callback registration failed for request %s; draining READs", request_id)
            # Some callbacks may already be attached (or running). Reuse their
            # idempotent completion path, waiting for every submitted READ.
            # 复用 on_done 同步等待：它幂等，能正确处理已注册/已执行的回调
            for future in future_to_task:
                on_done(future)
        # finally 关闭 registering 并做最后一次完成判定，覆盖“零回调但已完成”的情况
        finally:
            with completion_lock:
                registering = False
                finish_if_ready()

    def _mark_request_failed(self, request_metadata: ReqMeta) -> None:
        # 多 group 时无法把失败块安全映射到某个 group，宁可不上报也不误报
        if not self.can_report_invalid_block_ids:
            return
        # 加锁累加：接收线程可能并发为多个请求登记失败块
        with self.invalid_block_ids_lock:
            for group_block_ids in request_metadata.local_block_ids:
                self.invalid_block_ids.update(group_block_ids)

    @staticmethod
    def _get_remote_endpoint(
        endpoints: set[tuple[str, int]],
    ) -> tuple[str, int]:
        # 端点集合必须恰好一个；多个说明调度层把不同 engine 的请求混到了一批
        if len(endpoints) != 1:
            raise ValueError(
                f"Requests for one remote engine must share one scheduler endpoint, got {sorted(endpoints)}"
            )
        return next(iter(endpoints))

    def _build_remote_transfer_layout(
        self,
        remote_metadata: MooncakeTransferMetadataGroups,
    ) -> tuple[
        dict[int, dict[tuple[int, int], list[list[int]]]],
        dict[int, list[tuple[int, int]]],
    ]:
        """Build per-PP layer matches and producer PCP/TP candidates.

        Candidate ranks are TP-major/PCP-minor flattened worker ranks. Groups
        use the same layout as ``remote_tp_rank_groups``:
        one outer entry per required remote head/TP piece and one inner list of
        replica candidates (DCP=1) or participating DCP shards (DCP>1).
        """
        # KVPP 把层拆到不同 worker，DCP 又要求按 stripe 协作，同时开启会让地址归属无法确定
        if remote_metadata.use_kv_pp and remote_metadata.dcp_size != 1:
            raise ValueError("Mooncake producer cannot enable KV parallel and DCP together")
        # 输出：pp_rank → 层对 → 候选 rank 组；以及 pp_rank → 层对列表
        groups_by_pp_rank: dict[int, dict[tuple[int, int], list[list[int]]]] = {}
        layer_pairs_by_pp_rank: dict[int, list[tuple[int, int]]] = {}
        # 记录已被远端覆盖的本地层，最后校验本地所有层都能在某个 PP rank 找到
        matched_local_layer_indices: set[int] = set()
        # Local spec and remote sequence layout -> topology-derived candidate
        # 按 (spec, 是否 DCP 分片, block 缩放) 缓存原始候选组，同布局的层复用同一分组
        # groups before the per-layer KVPP owner filter.
        raw_tp_rank_groups_by_spec: dict[tuple[int, bool, tuple[int, ...]], list[list[int]]] = {}

        # 按 PP rank 升序处理：每个 PP rank 持有自己那一段层，层名是跨 PP 对齐的唯一键
        for remote_pp_rank, pp_metadata in sorted(remote_metadata.metadata_by_pp_rank.items()):
            layer_index_pairs: list[tuple[int, int]] = []
            groups_by_layer_pair: dict[tuple[int, int], list[list[int]]] = {}
            # 远端层名 → 下标，用于把本地层名映射到远端层表位置
            remote_layer_index_by_name = {
                layer_name: layer_index for layer_index, layer_name in enumerate(pp_metadata.layer_names)
            }
            # remote_layer_index -> TP-major/PCP-minor flattened worker ranks
            # that physically own this layer.
            # 每个远端层可能被多个 worker 拥有（KVPP），先收集 owner 集合供后续过滤
            owner_worker_ranks_by_layer_index: list[set[int]] = [set() for _ in pp_metadata.layer_names]
            # KVPP 模式下扫描所有 PCP/TP 元数据，反查每层被哪些 worker rank 实际拥有
            if remote_metadata.use_kv_pp:
                for remote_pcp_rank, pcp_metadata in pp_metadata.metadata_by_pcp_rank.items():
                    for remote_tp_rank, tp_metadata in pcp_metadata.metadata_by_tp_rank.items():
                        # worker rank 展平：tp 主序、pcp 次序，与 handshake 端口公式保持一致
                        worker_rank = remote_tp_rank * remote_metadata.pcp_size + remote_pcp_rank
                        # layer_indices 是该 worker 真正持有地址的层，未拥有的层地址表为空
                        for owned_remote_layer_index in tp_metadata.layer_indices:
                            owner_worker_ranks_by_layer_index[owned_remote_layer_index].add(worker_rank)

            # 用本地层序驱动匹配，保证输出顺序与本地地址表一致
            for local_layer_index, layer_name in enumerate(self.layer_names):
                # 远端没有同名层则跳过：PP 切分下每个 rank 只持有部分层
                remote_layer_index = remote_layer_index_by_name.get(layer_name)
                if remote_layer_index is None:
                    continue

                # 记录层对；matched 集合用于最后检测缺失层
                layer_pair = (local_layer_index, remote_layer_index)
                layer_index_pairs.append(layer_pair)
                matched_local_layer_indices.add(local_layer_index)
                # 布局键相同的层可复用候选分组，避免重复做拓扑推断
                local_spec_index = self.spec_indices[local_layer_index]
                layout_key = (
                    local_spec_index,
                    pp_metadata.dcp_sharded[remote_layer_index],
                    tuple(pp_metadata.block_size_scales[remote_layer_index]),
                )
                # 命中缓存直接复用；未命中才按本层 spec 与远端拓扑推断 TP 分组
                raw_tp_rank_groups = raw_tp_rank_groups_by_spec.get(layout_key)
                if raw_tp_rank_groups is None:
                    # 推断依据：本地 spec（Mamba/MLA/attention）+ 远端 pcp/tp/dcp 规模
                    raw_tp_rank_groups = self._get_layer_remote_tp_rank_groups(
                        local_layer_index,
                        remote_layer_index,
                        self.kv_cache_specs[local_spec_index],
                        pp_metadata,
                        remote_metadata.pcp_size,
                        remote_metadata.tp_size,
                        remote_metadata.dcp_size,
                    )
                    raw_tp_rank_groups_by_spec[layout_key] = raw_tp_rank_groups

                # KVPP 下再按 owner 过滤：只保留真正持有该层地址的远端 worker
                remote_tp_rank_groups = raw_tp_rank_groups
                if remote_metadata.use_kv_pp:
                    # 过滤后任一候选组为空，说明该 TP 分片没有 owner，无法完成传输
                    owner_worker_ranks = owner_worker_ranks_by_layer_index[remote_layer_index]
                    remote_tp_rank_groups = [
                        [worker_rank for worker_rank in group if worker_rank in owner_worker_ranks]
                        for group in remote_tp_rank_groups
                    ]
                    if any(not group for group in remote_tp_rank_groups):
                        raise ValueError(
                            "Mooncake KV parallel metadata has no producer PCP/TP worker owning "
                            f"layer {layer_name!r} for every required TP group on PP rank {remote_pp_rank}"
                        )
                # 保存本 PP rank 的层对与分组结果
                groups_by_layer_pair[layer_pair] = remote_tp_rank_groups

            layer_pairs_by_pp_rank[remote_pp_rank] = layer_index_pairs
            groups_by_pp_rank[remote_pp_rank] = groups_by_layer_pair

        # 本地层若在所有 PP rank 都找不到，说明 P/D 模型结构不一致（如层数不同）
        missing_local_layer_indices = set(range(len(self.layer_names))) - matched_local_layer_indices
        if missing_local_layer_indices:
            missing_local_layers = [
                self.layer_names[layer_index] for layer_index in sorted(missing_local_layer_indices)
            ]
            raise ValueError(
                f"Mooncake producer metadata is missing layers required by this worker: {missing_local_layers}"
            )
        # 返回 (pp→层对→候选组, pp→层对列表)
        return groups_by_pp_rank, layer_pairs_by_pp_rank

    def _get_layer_remote_tp_rank_groups(
        self,
        local_layer_index: int,
        remote_layer_index: int,
        spec: KVCacheSpec,
        remote_metadata: MooncakePPTransferMetadata,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
    ) -> list[list[int]]:
        """Infer one matched layer's TP strategy and remote rank groups."""
        # Mamba 状态不按 head 均匀切分，单独走 Mamba 分组规则
        if isinstance(spec, MambaSpec):
            # tp_replicated（如 PLE）每个 worker 都有完整状态，所有远端 rank 都是副本
            if getattr(spec, "tp_replicated", False):
                # PLE keeps the complete state on every PCP/TP worker.
                return [list(range(remote_pcp_size * remote_tp_size))]
            # 否则按 head 分片比例计算每个本地 rank 对应哪些远端 rank
            return self._get_mamba_remote_tp_rank_groups(
                remote_pcp_size,
                remote_tp_size,
            )

        # attention 类先解析两端有效 DCP 规模：未分片的层按 1 处理
        local_dcp_size, remote_dcp_size = self._get_attention_dcp_sizes(
            spec, remote_layer_index, remote_metadata, remote_dcp_size
        )
        # 总 head 数在 MLA/circular 下固定为 1；GQA 从 block shape 首轴读取
        fixed_total_num_kv_heads = None
        if is_circular_kv_cache_spec(spec) or isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)):
            local_num_kv_heads = remote_num_kv_heads = 1
            fixed_total_num_kv_heads = 1
        elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
            # GQA 的 block shape[0] 就是单 TP rank 的 KV head 数
            local_num_kv_heads = self.block_shapes[local_layer_index][0][0]
            remote_num_kv_heads = remote_metadata.block_shapes[remote_layer_index][0][0]
        else:
            raise NotImplementedError(f"Mooncake pull has no TP grouping rule for KV cache spec {type(spec).__name__}")

        # 推断全局 head 总数并校验两端一致，是后续 head 区间切分的前提
        total_num_kv_heads = self._infer_total_num_kv_heads(
            local_num_kv_heads=local_num_kv_heads,
            remote_num_kv_heads=remote_num_kv_heads,
            local_pcp_size=self.pcp_size,
            remote_pcp_size=remote_pcp_size,
            remote_tp_size=remote_tp_size,
            local_dcp_size=local_dcp_size,
            remote_dcp_size=remote_dcp_size,
            fixed_total_num_kv_heads=fixed_total_num_kv_heads,
        )
        # 由 head 总数与两端 TP 规模生成远端候选组
        return self._get_attention_remote_tp_rank_groups(
            remote_tp_size=remote_tp_size,
            remote_pcp_size=remote_pcp_size,
            local_dcp_size=local_dcp_size,
            remote_dcp_size=remote_dcp_size,
            total_num_kv_heads=total_num_kv_heads,
        )

    def _get_attention_dcp_sizes(
        self,
        spec: KVCacheSpec,
        remote_layer_index: int,
        remote_metadata: MooncakePPTransferMetadata,
        remote_dcp_size: int,
    ) -> tuple[int, int]:
        """Resolve each endpoint's sequence layout from its cache spec."""
        # spec.dcp_sharded 表示该层是否真的按 DCP 切分；否则有效规模为 1
        local_size = self.dcp_size if spec.dcp_sharded else 1
        remote_size = remote_dcp_size if remote_metadata.dcp_sharded[remote_layer_index] else 1
        # circular（滑动环）缓存不参与 DCP stripe 切分
        if is_circular_kv_cache_spec(spec):
            return 1, 1
        # SFA 复制的 indexer 页已含全部 DCP 分片，按 1 处理避免重复切分
        if isinstance(spec, AscendSFAIndexerCacheSpec):
            # Packed indexer pages already contain all DCP sequence pieces.
            if spec.sfa_dcp_replicated_indexer_size > 1:
                local_size = 1
            if remote_metadata.indexer_replication_sizes[remote_layer_index] > 1:
                remote_size = 1
        return local_size, remote_size

    def _get_mamba_remote_tp_rank_groups(
        self,
        remote_pcp_size: int,
        remote_tp_size: int,
    ) -> list[list[int]]:
        """Each Mamba PCP/TP worker owns a required head shard, not a replica."""
        # 与 _append_mamba_transfer_addresses 相同的展平公式，保证两端 rank 可比
        local_rank = self.tp_rank * self.pcp_size + self.pcp_rank
        local_size = self.pcp_size * self.tp_size
        remote_size = remote_pcp_size * remote_tp_size
        # 只允许整数倍：小规模 rank 对应大规模的一段连续 rank
        larger_size, smaller_size = max(local_size, remote_size), min(local_size, remote_size)
        if smaller_size <= 0 or larger_size % smaller_size:
            raise ValueError(
                "Mooncake Mamba head shard sizes must have an integer ratio, "
                f"got local={local_size}, remote={remote_size}"
            )
        ratio = larger_size // smaller_size
        # 远端更细：本地第 i 个 rank 对应远端 [i*ratio, (i+1)*ratio)
        if remote_size >= local_size:
            remote_ranks = range(local_rank * ratio, (local_rank + 1) * ratio)
        # 本地更细：多个本地 rank 共享同一个远端 rank
        else:
            remote_ranks = range(local_rank // ratio, local_rank // ratio + 1)
        # head 分片不可复制：每个远端 rank 只贡献自己那一片，每组只有一个元素
        # Head shards follow transfer worker IDs: TP-major, PCP-minor.
        return [[rank] for rank in remote_ranks]

    def _infer_total_num_kv_heads(
        self,
        local_num_kv_heads: int,
        remote_num_kv_heads: int | None,
        local_pcp_size: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        local_dcp_size: int,
        remote_dcp_size: int,
        fixed_total_num_kv_heads: int | None,
    ) -> int:
        """Infer and validate the total KV heads for one transfer spec."""
        # MLA/circular 场景 head 数已知为 1，直接返回
        if fixed_total_num_kv_heads is not None:
            return fixed_total_num_kv_heads
        if remote_num_kv_heads is None:
            raise ValueError("Remote KV head count is required when it cannot be inferred from the cache spec")
        # TP 规模与 head 数都必须成整数倍关系，否则 head 区间无法对齐
        assert max(self.tp_size, remote_tp_size) % min(self.tp_size, remote_tp_size) == 0
        assert max(local_num_kv_heads, remote_num_kv_heads) % min(local_num_kv_heads, remote_num_kv_heads) == 0
        # DCP 与 PCP 重叠时，真正切 head 的 TP 维度要扣掉 DCP 复制部分
        local_dcp_tp_size = 1 if local_dcp_size == 1 else local_dcp_size // local_pcp_size
        remote_dcp_tp_size = 1 if remote_dcp_size == 1 else remote_dcp_size // remote_pcp_size
        # head 维 TP 规模 = TP 规模 / 有效 DCP-TP 规模
        local_head_tp_size = self.tp_size // local_dcp_tp_size
        remote_head_tp_size = remote_tp_size // remote_dcp_tp_size
        # 从两端分别反推总 head 数，取交集校验一致性
        inferred_total_heads: set[int] = set()
        # head>1 时可直接相乘得到全局 head 数
        if local_num_kv_heads > 1:
            inferred_total_heads.add(local_num_kv_heads * local_head_tp_size)
        if remote_num_kv_heads > 1:
            inferred_total_heads.add(remote_num_kv_heads * remote_head_tp_size)
        # head==1 但 DCP-TP>1：head 被复制而非切分，总数等于 head 维 TP 规模
        if local_dcp_tp_size > 1 and local_num_kv_heads == 1:
            inferred_total_heads.add(local_head_tp_size)
        if remote_dcp_tp_size > 1 and remote_num_kv_heads == 1:
            inferred_total_heads.add(remote_head_tp_size)

        # 两端都无法反推时退化为较小一方，作为最保守估计
        if not inferred_total_heads:
            inferred_total_heads.add(min(local_head_tp_size, remote_head_tp_size))
        # 反推结果不一致说明 P/D 拓扑或 shape 元数据有误
        if len(inferred_total_heads) != 1:
            raise ValueError(f"Mooncake inferred inconsistent total KV head counts: {sorted(inferred_total_heads)}")

        return inferred_total_heads.pop()

    def _get_attention_remote_tp_rank_groups(
        self,
        remote_tp_size: int,
        remote_pcp_size: int,
        local_dcp_size: int,
        remote_dcp_size: int,
        total_num_kv_heads: int,
    ) -> list[list[int]]:
        """Build remote TP groups from an already inferred head topology.

        Each result entry covers one intersection between this local rank's
        head interval and a remote head shard. Its rank list contains either
        interchangeable replicas or all DCP ranks for that remote head shard.
        """
        # 有效 DCP-TP 规模：DCP=1 时不需要再除 PCP
        local_dcp_tp_size = 1 if local_dcp_size == 1 else local_dcp_size // self.pcp_size
        remote_dcp_tp_size = 1 if remote_dcp_size == 1 else remote_dcp_size // remote_pcp_size
        local_head_tp_size = self.tp_size // local_dcp_tp_size
        remote_head_tp_size = remote_tp_size // remote_dcp_tp_size
        # 本地 head 区间由 head 维 TP rank 与总 head 数决定
        local_head_tp_rank = self.tp_rank // local_dcp_tp_size
        local_head_interval = self._get_head_interval(local_head_tp_rank, local_head_tp_size, total_num_kv_heads)

        # 按远端 DCP 组遍历：每组是同一 head 分片在 DCP 上的协作 worker
        ranks_by_head_piece: dict[tuple[int, int], list[int]] = {}
        num_remote_dcp_groups = remote_pcp_size * remote_tp_size // remote_dcp_size
        for remote_dcp_group_rank in range(num_remote_dcp_groups):
            # 组内起始 worker rank；由它反推 TP rank，再换算 head 区间
            remote_rank_start = remote_dcp_group_rank * remote_dcp_size
            remote_tp_rank = remote_rank_start // remote_pcp_size
            remote_head_tp_rank = remote_tp_rank // remote_dcp_tp_size
            remote_head_interval = self._get_head_interval(remote_head_tp_rank, remote_head_tp_size, total_num_kv_heads)
            # 本地区间与远端区间取交集，交集非空才需要传输这段 head
            head_start = max(local_head_interval[0], remote_head_interval[0])
            head_end = min(local_head_interval[1], remote_head_interval[1])
            if head_start >= head_end:
                continue
            # 交集相同的 DCP 组归并到同一候选组：它们提供的是同一段 head
            group_workers = range(remote_rank_start, remote_rank_start + remote_dcp_size)
            # 组内按 DCP rank 排序，保证多分片拼接顺序与 vLLM 的 DCP 顺序一致
            ranks_by_head_piece.setdefault((head_start, head_end), []).extend(
                sorted(group_workers, key=lambda rank: worker_rank_to_dcp_rank(rank, remote_pcp_size, remote_dcp_size))
            )

        # 没有任何交集说明本地 head 区间在远端不存在，属于拓扑错误
        if not ranks_by_head_piece:
            raise ValueError(
                "MooncakeConnector found no remote TP group for local rank "
                f"{self.pcp_rank}/{self.tp_rank}, local_pcp/tp={self.pcp_size}/{self.tp_size}, "
                f"remote_pcp/tp={remote_pcp_size}/{remote_tp_size}, "
                f"total_heads={total_num_kv_heads}, local_dcp={local_dcp_size}, remote_dcp={remote_dcp_size}"
            )
        # 按 head 区间起点排序输出，保证地址拼接顺序稳定可复现
        return [ranks for _, ranks in sorted(ranks_by_head_piece.items())]

    @staticmethod
    def _get_head_interval(
        tp_rank: int,
        tp_size: int,
        total_num_kv_heads: int,
    ) -> tuple[int, int]:
        # head 数 >= TP 规模：每个 rank 分到连续的一段 head
        if total_num_kv_heads >= tp_size:
            heads_per_rank = total_num_kv_heads // tp_size
            start = tp_rank * heads_per_rank
            return start, start + heads_per_rank

        # head 数 < TP 规模：多个 rank 复制同一 head，replication_size 为复制倍数
        replication_size = tp_size // total_num_kv_heads
        # 用整除把 TP rank 折叠到 head 序号，实现复制
        head_index = tp_rank // replication_size
        return head_index, head_index + 1

    # 【阅读提示】Pull 的核心地址规划：
    # - 按本地/远端 TP/PP/PCP/DCP 选择远端 rank；
    # - 把 block_ids 展开成 src/dst/length 数组；
    # - 通过全局线程池提交 batch READ。
    # 看不懂时先看 _build_remote_transfer_layout 和 _compute_group_block_ids。
    def _submit_transfer_group(
        self,
        remote_engine_id: str,
        remote_metadata: MooncakeTransferMetadataGroups,
        requests: dict[str, ReqMeta],
        selection_index_offset: int = 0,
    ) -> tuple[dict[Future[None], tuple[int, int, int, set[str]]], Exception | None]:
        """Submit buckets, retaining submitted futures if a later submission fails."""
        # 请求级块映射缓存：相同 spec + 相同候选拓扑的层可共享 block id 计算结果
        # Cache block mappings for this producer-engine batch:
        # request_id -> (local_spec_index, normalized_remote_tp_rank_groups) ->
        # [(selected_remote_tp_rank, local_kernel_block_ids,
        #   remote_kernel_block_ids), ...].
        # Layers with the same spec and candidate topology share their block
        # mapping across PP ranks. Candidate groups are part of the key because
        # KVPP layers using the same spec can have different owner TP ranks.
        # 缓存键含候选组与 block 缩放：KVPP 下同 spec 不同 owner 不能混用
        transfer_block_ids_by_spec: dict[
            str,
            dict[
                tuple[int, int, tuple[tuple[int, ...], ...], int, tuple[int, ...]],
                list[tuple[int, list[int], list[int]]],
            ],
        ] = {}
        # 每个 future 记录所属 PP/PCP/TP 桶以及影响哪些请求，用于失败隔离
        # future -> (remote_pp_rank, remote_pcp_rank, remote_tp_rank,
        # affected_request_ids). A failed replica/TP task marks only the
        # requests represented in that bucket.
        future_to_task: dict[Future[None], tuple[int, int, int, set[str]]] = {}
        submission_error: Exception | None = None
        # 整体提交包在 try 中：任何异常只记为 submission_error，保留已提交的 future
        try:
            # 从缓存取该 engine 的候选组与层对；未查询过会在 _get_remote_metadata 填充
            tp_rank_groups_by_pp_rank = self.remote_tp_rank_groups[remote_engine_id]
            layer_pairs_by_pp_rank = self.remote_layer_index_pairs[remote_engine_id]
            # 逐 PP rank 处理：每个 PP rank 有自己的层、块表与 DCP 设置
            for remote_pp_rank, layer_pairs in layer_pairs_by_pp_rank.items():
                pp_metadata = remote_metadata.metadata_by_pp_rank[remote_pp_rank]
                # 先按 (pcp,tp) 桶聚合请求的块映射，再为每个桶提交一个线程池任务
                transfer_block_buckets, request_ids_by_remote_rank = self._build_transfer_block_buckets(
                    pp_metadata,
                    layer_pairs,
                    tp_rank_groups_by_pp_rank[remote_pp_rank],
                    remote_metadata.pcp_size,
                    remote_metadata.dcp_size,
                    requests,
                    transfer_block_ids_by_spec,
                    selection_index_offset=selection_index_offset,
                )
                # 每个桶对应一个远端 worker，地址计算与 READ 都在该 worker 的会话上执行
                for (remote_pcp_rank, remote_tp_rank), transfer_entries_by_spec in transfer_block_buckets.items():
                    request_ids = request_ids_by_remote_rank[(remote_pcp_rank, remote_tp_rank)]
                    # 提交到线程池：桶之间并行 READ，避免单线程串行拖慢大 batch
                    future = self.executor.submit(
                        self._execute_tp_transfer_bucket,
                        remote_pp_rank,
                        remote_pcp_rank,
                        remote_tp_rank,
                        remote_metadata.pcp_size,
                        remote_metadata.tp_size,
                        remote_metadata.dcp_size,
                        pp_metadata,
                        transfer_entries_by_spec,
                    )
                    future_to_task[future] = (
                        remote_pp_rank,
                        remote_pcp_rank,
                        remote_tp_rank,
                        request_ids,
                    )
        # 记录首个提交异常：已提交的桶必须继续等待，不能直接丢弃
        except Exception as exc:
            submission_error = exc

        return future_to_task, submission_error

    def _build_transfer_block_buckets(
        self,
        remote_metadata: MooncakePPTransferMetadata,
        layer_pairs: list[tuple[int, int]],
        tp_rank_groups_by_layer: dict[tuple[int, int], list[list[int]]],
        remote_pcp_size: int,
        remote_dcp_size: int,
        requests: dict[str, ReqMeta],
        transfer_block_ids_by_spec: dict[
            str,
            dict[
                tuple[int, int, tuple[tuple[int, ...], ...], int, tuple[int, ...]],
                list[tuple[int, list[int], list[int]]],
            ],
        ],
        selection_index_offset: int = 0,
    ) -> tuple[
        dict[tuple[int, int], dict[int, dict[tuple[int, int], list[tuple[str, list[int], list[int]]]]]],
        dict[tuple[int, int], set[str]],
    ]:
        """Bucket one PP rank's requests by PCP replica, TP, spec, and layer."""
        # (remote_pcp_rank, remote_tp_rank) -> local_spec_index ->
        # (local_layer_index, remote_layer_index) ->
        # [(request_id, local_kernel_block_ids, remote_kernel_block_ids), ...]
        # 桶结构：(pcp,tp) → spec → 层对 → [(请求, 本地块, 远端块)]
        transfer_block_buckets: dict[
            tuple[int, int],
            dict[
                int,
                dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
            ],
        ] = {}
        # (remote_pcp_rank, remote_tp_rank) -> requests with at least one
        # transfer entry in the bucket.
        # 反向索引：每个桶覆盖了哪些请求，用于失败时只标记相关请求
        request_ids_by_remote_rank: dict[tuple[int, int], set[str]] = {}
        # 逐请求、逐层展开：块映射在相同布局的层之间复用
        for selection_index, (request_id, request_metadata) in enumerate(
            requests.items(), start=selection_index_offset
        ):
            # 请求级的 spec→块映射缓存，跨层复用计算结果
            request_block_ids_by_spec = transfer_block_ids_by_spec.setdefault(request_id, {})
            # 本地层与远端层下标可能不同（PP 切分），必须成对使用
            for local_layer_index, remote_layer_index in layer_pairs:
                spec_index = self.spec_indices[local_layer_index]
                spec = self.kv_cache_specs[spec_index]
                layer_pair = (local_layer_index, remote_layer_index)
                remote_tp_rank_groups = tp_rank_groups_by_layer[layer_pair]
                # 该层有效的本地/远端 DCP 规模决定 stripe 切分方式
                local_dcp_size, layer_remote_dcp_size = self._get_attention_dcp_sizes(
                    spec, remote_layer_index, remote_metadata, remote_dcp_size
                )
                # 缓存键必须覆盖所有影响块映射的因素：spec、DCP、候选组、group、块大小与交织
                cache_key = (
                    spec_index,
                    layer_remote_dcp_size,
                    tuple(tuple(group) for group in remote_tp_rank_groups),
                    remote_metadata.group_indices[remote_layer_index],
                    # Request mappings can span PP ranks with different layouts.
                    (
                        local_dcp_size,
                        layer_remote_dcp_size,
                        remote_metadata.layer_block_sizes[remote_layer_index],
                        remote_metadata.block_size_scales[remote_layer_index][0],
                        remote_metadata.cp_kv_cache_interleave_size,
                        remote_metadata.indexer_replication_sizes[remote_layer_index],
                    ),
                )
                # 命中则复用；未命中才调用 _compute_group_block_ids 做真实换算
                transfer_block_ids = request_block_ids_by_spec.get(cache_key)
                if transfer_block_ids is None:
                    group_index = self.group_indices[local_layer_index]
                    # 非 Mamba 缓存要校验 P/D kernel block 大小一致，否则 token 与块下标无法对齐
                    if not isinstance(spec, MambaSpec):
                        local_kernel_block_size = (
                            self.layer_block_sizes[local_layer_index] // self.block_size_scales[local_layer_index][0]
                        )
                        remote_kernel_block_size = (
                            remote_metadata.layer_block_sizes[remote_layer_index]
                            // remote_metadata.block_size_scales[remote_layer_index][0]
                        )
                        assert local_kernel_block_size == remote_kernel_block_size, (
                            "MooncakeConnector does not support different local and remote kernel block size %s | %s.",
                            local_kernel_block_size,
                            remote_kernel_block_size,
                        )
                    # 关键换算：把调度层 block id 展开为 (远端 worker rank, 本地物理块, 远端物理块)
                    transfer_block_ids = self._compute_group_block_ids(
                        request_id,
                        remote_tp_rank_groups,
                        layer_remote_dcp_size,
                        spec_index,
                        self.layer_block_sizes[local_layer_index],
                        remote_metadata.layer_block_sizes[remote_layer_index],
                        request_metadata.local_block_ids[group_index],
                        request_metadata.local_full_block_ids[group_index],
                        request_metadata.remote_block_ids[remote_metadata.group_indices[remote_layer_index]],
                        request_metadata.local_num_prompt_tokens,
                        request_metadata.remote_num_prompt_tokens,
                        request_metadata.num_computed_tokens,
                        self.block_size_scales[local_layer_index][0],
                        remote_metadata.block_size_scales[remote_layer_index][0],
                        spec,
                        selection_index,
                        remote_metadata.cp_kv_cache_interleave_size,
                        local_dcp_size,
                        remote_metadata.indexer_replication_sizes[remote_layer_index],
                    )
                    request_block_ids_by_spec[cache_key] = transfer_block_ids

                # 把 worker rank 拆回 (tp, pcp)：pcp 是最快的维度，与 handshake 展平一致
                for remote_worker_rank, local_block_ids, remote_block_ids in transfer_block_ids:
                    remote_tp_rank, remote_pcp_rank = divmod(
                        remote_worker_rank,
                        remote_pcp_size,
                    )
                    remote_rank = (remote_pcp_rank, remote_tp_rank)
                    # 登记该桶影响的请求，失败时据此标记失败块
                    request_ids_by_remote_rank.setdefault(remote_rank, set()).add(request_id)
                    # 三层嵌套写入桶：按远端 rank → spec → 层对 聚合，便于一次 READ 提交
                    transfer_entries_by_spec = transfer_block_buckets.setdefault(remote_rank, {})
                    transfer_entries_by_layer = transfer_entries_by_spec.setdefault(spec_index, {})
                    # 同一层对下按请求顺序追加，保持块数组顺序稳定
                    transfer_entries_by_layer.setdefault(layer_pair, []).append(
                        (request_id, local_block_ids, remote_block_ids)
                    )
        return transfer_block_buckets, request_ids_by_remote_rank

    @staticmethod
    def _expand_block_ids(block_ids: list[int], scale: int) -> list[int]:
        """Expand logical block IDs into contiguous kernel block IDs."""
        if scale == 1:
            # scale==1 时逻辑块即物理块，直接返回避免额外分配
            return block_ids
        # scale>1 时一个调度块映射成连续的 scale 个物理 kernel block
        return [block_id * scale + offset for block_id in block_ids for offset in range(scale)]

    def _select_remote_tp_rank(self, candidate_tp_ranks: list[int], selection_index: int) -> int:
        """Select a replicated producer TP rank using round-robin."""
        # 副本之间用请求序号取模轮转，把负载摊到不同远端 worker
        return candidate_tp_ranks[selection_index % len(candidate_tp_ranks)]

    def _compute_group_block_ids(
        self,
        request_id: str,
        remote_tp_rank_groups: list[list[int]],
        remote_dcp_size: int,
        spec_index: int,
        local_block_size: int,
        remote_block_size: int,
        local_group_block_ids: list[int],
        local_full_group_block_ids: list[int],
        remote_group_block_ids: list[int],
        local_num_prompt_tokens: int,
        remote_num_prompt_tokens: int,
        num_computed_tokens: int,
        local_block_size_scale: int,
        remote_block_size_scale: int,
        spec: KVCacheSpec,
        selection_index: int,
        remote_interleave_size: int,
        local_dcp_size: int | None = None,
        remote_indexer_replication_size: int = 1,
    ) -> list[tuple[int, list[int], list[int]]]:
        """Pair remote TP ranks with local and remote kernel block IDs."""
        # 未显式传入 DCP 规模时，从 spec.dcp_sharded 推出有效规模
        if local_dcp_size is None:
            local_dcp_size = self.dcp_size if spec.dcp_sharded else 1
        # 有效 DCP=1 时 rank 恒为 0，避免访问未初始化的 dcp_rank
        local_dcp_rank = self.dcp_rank if local_dcp_size > 1 else 0
        # SFA 复制 indexer 的块已含所有 DCP 分片，不能再用 stripe 逻辑切分
        is_replicated_sfa_indexer = isinstance(spec, AscendSFAIndexerCacheSpec) and (
            spec.sfa_dcp_replicated_indexer_size > 1 or remote_indexer_replication_size > 1
        )
        full_attention = isinstance(spec, (FullAttentionSpec, MLAAttentionSpec))
        # DCP 传输仅对 full attention 且非复制 indexer 生效
        is_dcp_transfer = (
            (local_dcp_size > 1 or remote_dcp_size > 1) and full_attention and not is_replicated_sfa_indexer
        )
        # circular 缓存整块换入换出，必须 1:1 对应且物理块数相等
        if is_circular_kv_cache_spec(spec):
            if len(local_group_block_ids) != 1 or len(remote_group_block_ids) != 1:
                raise ValueError(
                    "Mooncake circular cache requires exactly one block per request: "
                    f"request={request_id!r}, local={local_group_block_ids}, "
                    f"remote={remote_group_block_ids}"
                )
            # 展开逻辑块到物理块，scale 由 block_size_scales 给出
            local_kernel_block_ids = self._expand_block_ids(
                local_group_block_ids,
                local_block_size_scale,
            )
            remote_kernel_block_ids = self._expand_block_ids(
                remote_group_block_ids,
                remote_block_size_scale,
            )
            # 物理块数不等说明两侧 cache 配置不同，无法一一搬运
            if len(local_kernel_block_ids) != len(remote_kernel_block_ids):
                raise ValueError(
                    "Mooncake circular cache requires equal P/D physical block counts: "
                    f"request={request_id!r}, local={len(local_kernel_block_ids)}, "
                    f"remote={len(remote_kernel_block_ids)}"
                )
        # SWA：P 只发布窗口大小的后缀，需要先还原其逻辑起点
        elif isinstance(spec, SlidingWindowSpec):
            assert local_block_size == remote_block_size, "Mooncake SWA requires the same P/D logical block size."
            # 本地未命中前缀的长度 = 完整块数 - 需拉取块数
            local_unhashed_start_idx = len(local_full_group_block_ids) - len(local_group_block_ids)
            # P publishes a window-sized suffix. Recover its logical position
            # before intersecting it with D's unhashed suffix; prefix hits and
            # different windows in a uniform group need not start together.
            # 远端起点按 prompt token 数向上取整再减块数，得到远端窗口的逻辑起点
            remote_start_idx = max(0, cdiv(remote_num_prompt_tokens, remote_block_size) - len(remote_group_block_ids))
            # 两端取较晚的起点，只搬运共同覆盖的窗口部分
            start_idx = max(local_unhashed_start_idx, remote_start_idx)
            # 按起点裁剪本地/远端块表，再展开成物理块
            local_kernel_block_ids = self._expand_block_ids(
                local_group_block_ids[start_idx - local_unhashed_start_idx :], local_block_size_scale
            )
            remote_kernel_block_ids = self._expand_block_ids(
                remote_group_block_ids[start_idx - remote_start_idx :], remote_block_size_scale
            )
        elif full_attention:
            # 需要 DCP 分片时进入 stripe 规划；否则走下面的常规整块展开
            if is_dcp_transfer:
                # kernel block 大小 = 调度块字节数 / scale，两端必须一致
                local_kernel_block_size = local_block_size // local_block_size_scale
                remote_kernel_block_size = remote_block_size // remote_block_size_scale
                if local_kernel_block_size != remote_kernel_block_size:
                    raise ValueError(
                        "Mooncake DCP requires the same P/D kernel block size: "
                        f"local={local_kernel_block_size}, remote={remote_kernel_block_size}"
                    )

                # 以下按 stripe 规划：一页可能横跨多个 DCP stripe，需要逐 stripe 定位
                kernel_block_size = local_kernel_block_size
                # An effective-DCP1 cache is contiguous, regardless of the
                # service's configured interleave (e.g. replicated KV heads).
                # 有效 DCP=1 的缓存是连续的，交织宽度直接用整个 block size
                local_interleave = (
                    self.vllm_config.parallel_config.cp_kv_cache_interleave_size
                    if local_dcp_size > 1
                    else local_block_size
                )
                # 只有真正参与 DCP 分片的一侧才使用配置的交织宽度
                remote_interleave = remote_interleave_size if remote_dcp_size > 1 else remote_block_size
                # 校验交织宽度是 kernel block 的整数倍且能整除 page 大小
                for side, page_size, interleave in (
                    ("local", local_block_size, local_interleave),
                    ("remote", remote_block_size, remote_interleave),
                ):
                    if interleave <= 0 or interleave % kernel_block_size:
                        raise ValueError(
                            f"Mooncake {side} DCP interleave must be a positive multiple of the kernel block size: "
                            f"interleave={interleave}, kernel_block_size={kernel_block_size}"
                        )
                    if page_size % interleave:
                        raise ValueError(
                            f"Mooncake DCP interleave must divide the {side} scheduler page size: "
                            f"interleave={interleave}, page_size={page_size}"
                        )

                # 可传 token 上界 = min(本地 prompt-1, 远端 prompt)，与半开区间一致
                end_token = min(local_num_prompt_tokens - 1, remote_num_prompt_tokens)
                # 起点已覆盖到末尾则无需搬运
                if end_token <= num_computed_tokens:
                    return []
                # 已计算 token 向下对齐到 kernel block，避免搬运半块
                start_token = num_computed_tokens // kernel_block_size * kernel_block_size
                # Visit only stripes owned by this D rank. Within each stripe,
                # one entry covers a whole kernel block, including prefix/tail
                # boundary blocks. Both page tables use absolute local positions.
                # 只访问归属于本 DCP rank 的 stripe：先定位首个匹配 stripe
                first_stripe = start_token // local_interleave
                # 用取模把起点推进到本 rank 拥有的 stripe 上
                first_stripe += (local_dcp_rank - first_stripe) % local_dcp_size
                # end_stripe 向上取整，保证尾部不满一个 stripe 的 token 也被覆盖
                end_stripe = (end_token + local_interleave - 1) // local_interleave
                # 按远端 DCP rank 分组收集块下标，不同 stripe 归属不同远端 rank
                block_ids_by_remote_dcp_rank: dict[int, tuple[list[int], list[int]]] = {}
                # 步长为 DCP 规模：跳过其他 rank 的 stripe
                for stripe in range(first_stripe, end_stripe, local_dcp_size):
                    stripe_start = stripe * local_interleave
                    # 在 stripe 内按 kernel block 步进，逐块生成映射
                    for token_start in range(
                        max(start_token, stripe_start),
                        min(end_token, stripe_start + local_interleave),
                        kernel_block_size,
                    ):
                        # 本地 token = stripe 序号折算回连续地址，再取 stripe 内偏移
                        local_token = stripe // local_dcp_size * local_interleave + token_start - stripe_start
                        # 远端按自己的交织宽度重新分 stripe，并确定归属的远端 DCP rank
                        remote_stripe, remote_stripe_offset = divmod(token_start, remote_interleave)
                        remote_dcp_rank = remote_stripe % remote_dcp_size
                        # 远端 token 按远端 rank 的 stripe 布局折算
                        remote_token = remote_stripe // remote_dcp_size * remote_interleave + remote_stripe_offset
                        # 分别定位两端 page 与页内偏移
                        local_page, local_offset = divmod(local_token, local_block_size)
                        remote_page, remote_offset = divmod(remote_token, remote_block_size)
                        # page 下标越界说明块表没有覆盖该 token 区间，属于元数据不一致
                        if local_page >= len(local_full_group_block_ids) or remote_page >= len(remote_group_block_ids):
                            raise ValueError(
                                "Mooncake DCP block tables do not cover the requested transfer token range"
                            )
                        # 首次访问该远端 rank 时创建 (本地块, 远端块) 列表
                        local_ids, remote_ids = block_ids_by_remote_dcp_rank.setdefault(remote_dcp_rank, ([], []))
                        # 本地物理块 = page id * scale + 页内块偏移
                        local_ids.append(
                            local_full_group_block_ids[local_page] * local_block_size_scale
                            + local_offset // kernel_block_size
                        )
                        # 远端同理，但 scale 与 page 大小可能不同
                        remote_ids.append(
                            remote_group_block_ids[remote_page] * remote_block_size_scale
                            + remote_offset // kernel_block_size
                        )

                # 为每个候选 head 分片挑选具体远端 rank
                transfer_block_ids: list[tuple[int, list[int], list[int]]] = []
                for candidate_tp_ranks in remote_tp_rank_groups:
                    # DCP=1 时组内是副本，按序号轮转选一个
                    if remote_dcp_size == 1:
                        remote_tp_ranks = [self._select_remote_tp_rank(candidate_tp_ranks, selection_index)]
                    else:
                        # 候选组长度必须是远端 DCP 规模的整数倍，才能切成若干副本集合
                        if len(candidate_tp_ranks) % remote_dcp_size != 0:
                            raise ValueError(
                                "Mooncake DCP candidate rank count must be a multiple of remote DCP size: "
                                f"ranks={candidate_tp_ranks}, remote_dcp={remote_dcp_size}"
                            )
                        # 按请求序号选一份副本，再取出该副本的 DCP 分片
                        num_remote_replicas = len(candidate_tp_ranks) // remote_dcp_size
                        replica_start = selection_index % num_remote_replicas * remote_dcp_size
                        remote_tp_ranks = candidate_tp_ranks[replica_start : replica_start + remote_dcp_size]
                    # 每个 DCP 分片配自己那份块表，拼成该候选组的全部传输项
                    transfer_block_ids.extend(
                        (remote_tp_ranks[rank], local_ids, remote_ids)
                        for rank, (local_ids, remote_ids) in block_ids_by_remote_dcp_rank.items()
                    )
                return transfer_block_ids
            # 常规 full attention：两端逻辑块各自展开成物理块
            local_kernel_block_ids = self._expand_block_ids(local_group_block_ids, local_block_size_scale)
            remote_kernel_block_ids = self._expand_block_ids(remote_group_block_ids, remote_block_size_scale)
            # 已计算 token 之前的块不需要重复搬运，按 kernel block 对齐后截断远端块表
            kernel_block_size = local_block_size // local_block_size_scale
            remote_start_block_idx = num_computed_tokens // kernel_block_size
            remote_kernel_block_ids = remote_kernel_block_ids[remote_start_block_idx:]
        # Mamba：只搬最后一块（含投机 token 的 draft 块），状态是单块覆盖式写入
        elif isinstance(spec, MambaSpec):
            local_kernel_block_ids = [local_group_block_ids[-spec.num_speculative_blocks - 1]]
            remote_kernel_block_ids = [remote_group_block_ids[-1]]
        else:
            raise NotImplementedError(f"Mooncake block ID expansion does not support {type(spec).__name__}")

        # 取两端块数的较小值截断，避免越界访问
        num_kernel_blocks = min(len(local_kernel_block_ids), len(remote_kernel_block_ids))
        local_kernel_block_ids = local_kernel_block_ids[:num_kernel_blocks]
        remote_kernel_block_ids = remote_kernel_block_ids[:num_kernel_blocks]
        # 每个候选组输出一项：选定远端 rank + 两端物理块表
        return [
            (
                candidate_tp_ranks[0]
                if len(candidate_tp_ranks) == 1
                else self._select_remote_tp_rank(candidate_tp_ranks, selection_index),
                local_kernel_block_ids,
                remote_kernel_block_ids,
            )
            for candidate_tp_ranks in remote_tp_rank_groups
        ]

    @staticmethod
    def _prepare_block_transfer_ranges(
        local_block_ids: list[int], remote_block_ids: list[int], coalesce: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return local/remote start block IDs and block counts for each transfer range."""
        # 统一转成 uint64 数组，后续地址运算全部在 numpy 里向量化完成
        local_ids = np.asarray(local_block_ids, dtype=np.uint64)
        remote_ids = np.asarray(remote_block_ids, dtype=np.uint64)
        # 不合并或空输入：每个块单独一段，长度为 1
        if not coalesce or not local_ids.size:
            return local_ids, remote_ids, np.ones(local_ids.size, dtype=np.uint64)
        # 找出两端 id 不连续的位置作为分段边界：只有两侧同时连续才能合并
        breaks = np.flatnonzero((np.diff(local_ids) != 1) | (np.diff(remote_ids) != 1)) + 1
        # starts 是每段起点下标；lengths 是每段包含的块数
        starts = np.concatenate(([0], breaks))
        lengths = np.diff(np.concatenate((starts, [local_ids.size]))).astype(np.uint64)
        # 返回每段起始块 id 与块数，地址由调用方按 stride 展开
        return local_ids[starts], remote_ids[starts], lengths

    @staticmethod
    def _append_block_transfer_addresses(
        block_transfer_ranges: tuple[np.ndarray, np.ndarray, np.ndarray],
        local_base_addr: int,
        remote_base_addr: int,
        local_block_stride: int,
        remote_block_stride: int,
        transfer_len: int,
        src_list: list[npt.NDArray[np.uint64]],
        dst_list: list[npt.NDArray[np.uint64]],
        length_list: list[npt.NDArray[np.uint64]],
        local_inner_offset: int = 0,
        remote_inner_offset: int = 0,
        address_components_cache: dict[tuple[str, tuple[str, bool] | None, int], Any] | None = None,
        request_cache_key: tuple[str, bool] | None = None,
    ) -> None:
        """Append addresses from block transfer ranges prepared for one request."""
        # 展开成 (起始块, 块数) 后：地址 = base + start*stride + 内偏移，长度 = 块数*单块长度
        local_starts, remote_starts, block_counts = block_transfer_ranges
        if transfer_len <= 0 or not local_starts.size:
            # 空传输或长度为 0 直接跳过，避免提交零长度区间
            return
        # 单段快路径：直接构造三个单元素数组，省去缓存与向量化开销
        if local_starts.size == 1:
            src_list.append(
                np.array(
                    [local_base_addr + int(local_starts[0]) * local_block_stride + local_inner_offset],
                    dtype=np.uint64,
                )
            )
            dst_list.append(
                np.array(
                    [remote_base_addr + int(remote_starts[0]) * remote_block_stride + remote_inner_offset],
                    dtype=np.uint64,
                )
            )
            length_list.append(np.array([transfer_len * int(block_counts[0])], dtype=np.uint64))
            return
        # 段数>1 时才使用按请求/布局缓存的偏移数组
        if address_components_cache is None:
            address_components_cache = {}
        # 缓存键含方向与 stride：不同层基址不同，但块偏移*stride 可复用
        # Byte offsets and lengths are shared across layers with matching layouts.
        # Keep bases and head offsets outside the cache; cached arrays stay read-only.
        # 本地块偏移数组只读，缓存后可被同布局的多个层共享
        local_key = ("local", request_cache_key, local_block_stride)
        local_offsets = address_components_cache.get(local_key)
        if local_offsets is None:
            local_offsets = local_starts * np.uint64(local_block_stride)
            address_components_cache[local_key] = local_offsets
        # 远端偏移同理，但 stride 可能不同，必须单独缓存
        remote_key = ("remote", request_cache_key, remote_block_stride)
        remote_offsets = address_components_cache.get(remote_key)
        if remote_offsets is None:
            remote_offsets = remote_starts * np.uint64(remote_block_stride)
            address_components_cache[remote_key] = remote_offsets
        # 基址与 head 内偏移不参与缓存：它们随层变化，加在偏移数组上即可
        src_addrs = local_offsets + np.uint64(local_base_addr + local_inner_offset)
        dst_addrs = remote_offsets + np.uint64(remote_base_addr + remote_inner_offset)
        # 长度数组只与块数、单块长度有关，同样可跨层复用
        length_key = ("lengths", request_cache_key, transfer_len)
        lengths = address_components_cache.get(length_key)
        if lengths is None:
            lengths = block_counts * np.uint64(transfer_len)
            address_components_cache[length_key] = lengths
        # 追加到本次传输的扁平数组，最终在桶级别 concat 成一次 batch READ
        src_list.append(src_addrs)
        dst_list.append(dst_addrs)
        length_list.append(lengths)

    def _append_spec_transfer_addresses(
        self,
        spec_index: int,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
        transfer_entries_by_layer: dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
        remote_metadata: MooncakePPTransferMetadata,
        src_list: list[npt.NDArray[np.uint64]],
        dst_list: list[npt.NDArray[np.uint64]],
        length_list: list[npt.NDArray[np.uint64]],
    ) -> Callable[[], None] | None:
        """Append all layers and requests belonging to one local spec."""
        spec = self.kv_cache_specs[spec_index]
        # Mamba 走标量地址路径：地址逐段计算，量小但形状不规则
        if isinstance(spec, MambaSpec):
            mamba_src: list[int] = []
            mamba_dst: list[int] = []
            mamba_lengths: list[int] = []
            # 复用 Mamba 专用地址生成器，输出扁平 int 列表
            self._append_mamba_transfer_addresses(
                spec,
                remote_pcp_rank,
                remote_tp_rank,
                remote_tp_size,
                transfer_entries_by_layer,
                remote_metadata,
                mamba_src,
                mamba_dst,
                mamba_lengths,
            )
            # 有实际区间才转 uint64 数组，避免提交空数组
            if mamba_src:
                src_list.append(as_uint64_transfer_array(mamba_src))
                dst_list.append(as_uint64_transfer_array(mamba_dst))
                length_list.append(as_uint64_transfer_array(mamba_lengths))
            return None

        # attention 类：同一请求在所有层的块表必须一致，先做一致性校验
        block_ids_by_request: dict[str, tuple[list[int], list[int]]] = {}
        for (local_layer_index, _), transfer_entries in transfer_entries_by_layer.items():
            for request_id, local_block_ids, remote_block_ids in transfer_entries:
                # 两端块数不等说明该层映射错误，直接失败而不是截断
                if len(local_block_ids) != len(remote_block_ids):
                    raise ValueError(
                        f"Mooncake block ID count mismatch for request {request_id!r}, "
                        f"layer {self.layer_names[local_layer_index]!r}: "
                        f"local={len(local_block_ids)}, remote={len(remote_block_ids)}"
                    )
                block_ids = (local_block_ids, remote_block_ids)
                # 同一请求在不同层出现不同块表，说明缓存键划分有误
                previous_block_ids = block_ids_by_request.setdefault(request_id, block_ids)
                if previous_block_ids != block_ids:
                    raise ValueError(f"Mooncake block IDs differ within spec {spec_index} for request {request_id!r}")

        # 所有请求都没有块可传时提前返回，避免空 batch READ
        if not any(local_block_ids for local_block_ids, _ in block_ids_by_request.values()):
            return None

        # 以下缓存与数组都限定在本 spec + 远端桶内，避免跨桶污染
        # Scope all derived arrays/lists to this spec and remote transfer bucket.
        address_components_cache: dict[tuple[str, tuple[str, bool] | None, int], Any] = {}
        block_transfer_ranges_by_request: dict[tuple[str, bool], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        # 按 (请求, 是否合并) 缓存分段结果：padding/部分 head 场景需逐块处理
        def get_block_transfer_ranges(request_id: str, coalesce: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            # Some layouts only need single blocks (padding or partial heads).
            # Build each required representation once and reuse it across layers.
            key = (request_id, coalesce)
            if key not in block_transfer_ranges_by_request:
                local_ids, remote_ids = block_ids_by_request[request_id]
                block_transfer_ranges_by_request[key] = self._prepare_block_transfer_ranges(
                    local_ids, remote_ids, coalesce
                )
            return block_transfer_ranges_by_request[key]

        # 取该远端 (pcp,tp) 的地址表：地址只在 TP 维度私有
        remote_tp_metadata = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        # MLA/circular/SFA 整块传输，不按 head 切分
        transfer_whole_block = is_circular_kv_cache_spec(spec) or isinstance(
            spec,
            (MLAAttentionSpec, SlidingWindowMLASpec, AscendSFAIndexerCacheSpec),
        )
        # 整块路径：一个 page 描述符对应一次 READ，长度与 stride 由注册时给出
        if transfer_whole_block:
            for (local_layer_index, remote_layer_index), transfer_entries in transfer_entries_by_layer.items():
                local_base_addrs = self.kv_caches_base_addr[local_layer_index]
                remote_base_addrs = remote_tp_metadata.kv_caches_base_addr[remote_layer_index]
                # 组件数不一致说明 P/D 的 cache tensor 结构不同
                if len(local_base_addrs) != len(remote_base_addrs):
                    raise ValueError(
                        f"Mooncake KV tensor count mismatch for layer {self.layer_names[local_layer_index]!r}: "
                        f"local={len(local_base_addrs)}, remote={len(remote_base_addrs)}"
                    )
                for cache_index, (local_base_addr, remote_base_addr) in enumerate(
                    zip(local_base_addrs, remote_base_addrs)
                ):
                    # circular 缓存还要求 shape 完全一致，否则环内偏移对不上
                    if is_circular_kv_cache_spec(spec):
                        local_shape = self.block_shapes[local_layer_index][cache_index]
                        remote_shape = remote_metadata.block_shapes[remote_layer_index][cache_index]
                        if local_shape != remote_shape:
                            raise ValueError(
                                f"Mooncake circular cache layout mismatch for layer "
                                f"{self.layer_names[local_layer_index]!r}, cache {cache_index}: "
                                f"local={local_shape}, remote={remote_shape}"
                            )
                    local_block_stride = self.block_strides[local_layer_index][cache_index]
                    remote_block_stride = remote_metadata.block_strides[remote_layer_index][cache_index]
                    local_block_len = self.block_lens[local_layer_index][cache_index]
                    remote_block_len = remote_metadata.block_lens[remote_layer_index][cache_index]
                    # 两端块长必须相同，否则同一条 READ 无法用统一 length 覆盖本地与远端
                    if local_block_len != remote_block_len:
                        raise ValueError(
                            f"Mooncake whole-block length mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}: "
                            f"local={local_block_len}, remote={remote_block_len}"
                        )
                    # 只有 stride 等于块长度（块间无 padding）才能把连续块合并成一段
                    coalesce = local_block_stride == remote_block_stride == local_block_len
                    # 逐请求追加区间；块表由 get_block_transfer_ranges 缓存复用
                    for request_id, _, _ in transfer_entries:
                        self._append_block_transfer_addresses(
                            block_transfer_ranges=get_block_transfer_ranges(request_id, coalesce),
                            local_base_addr=local_base_addr,
                            remote_base_addr=remote_base_addr,
                            local_block_stride=local_block_stride,
                            remote_block_stride=remote_block_stride,
                            transfer_len=local_block_len,
                            src_list=src_list,
                            dst_list=dst_list,
                            length_list=length_list,
                            address_components_cache=address_components_cache,
                            request_cache_key=(request_id, coalesce),
                        )
            return None

        # 其余 spec 必须是普通 attention，否则没有 head 切分规则
        if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
            raise NotImplementedError(f"Mooncake transfer address calculation does not support {type(spec).__name__}")

        # 用第一个层对的 shape 推断 head 拓扑，后续层再逐一校验一致性
        first_local_layer_index, first_remote_layer_index = next(iter(transfer_entries_by_layer))
        local_num_heads = self.block_shapes[first_local_layer_index][0][0]
        remote_num_heads = remote_metadata.block_shapes[first_remote_layer_index][0][0]
        local_attention_dcp_size, remote_attention_dcp_size = self._get_attention_dcp_sizes(
            spec, first_remote_layer_index, remote_metadata, remote_dcp_size
        )
        # 推断全局 head 总数：两端推导必须一致
        total_num_kv_heads = self._infer_total_num_kv_heads(
            local_num_kv_heads=local_num_heads,
            remote_num_kv_heads=remote_num_heads,
            local_pcp_size=self.pcp_size,
            remote_pcp_size=remote_pcp_size,
            remote_tp_size=remote_tp_size,
            local_dcp_size=local_attention_dcp_size,
            remote_dcp_size=remote_attention_dcp_size,
            fixed_total_num_kv_heads=None,
        )
        # 有效 DCP-TP 规模与 head 维 TP 规模，用于把 TP rank 折算成 head 区间
        local_dcp_tp_size = 1 if local_attention_dcp_size == 1 else local_attention_dcp_size // self.pcp_size
        remote_dcp_tp_size = 1 if remote_attention_dcp_size == 1 else remote_attention_dcp_size // remote_pcp_size
        local_head_tp_size = self.tp_size // local_dcp_tp_size
        remote_head_tp_size = remote_tp_size // remote_dcp_tp_size
        local_head_tp_rank = self.tp_rank // local_dcp_tp_size
        remote_head_tp_rank = remote_tp_rank // remote_dcp_tp_size
        # 本地/远端各自覆盖的 head 区间
        local_head_start, local_head_end = self._get_head_interval(
            local_head_tp_rank, local_head_tp_size, total_num_kv_heads
        )
        remote_head_start, remote_head_end = self._get_head_interval(
            remote_head_tp_rank, remote_head_tp_size, total_num_kv_heads
        )
        # 只传两端 head 区间的交集：这是本 pair 真正负责的 head
        transfer_head_start = max(local_head_start, remote_head_start)
        transfer_head_end = min(local_head_end, remote_head_end)
        # 交集为空说明两端 TP 分组不匹配，无法完成传输
        if transfer_head_start >= transfer_head_end:
            raise ValueError(
                f"Mooncake found no head overlap for local TP {self.tp_rank} and remote TP {remote_tp_rank}"
            )
        # 推断出的区间宽度必须与实际 block shape 的 head 数一致
        if local_head_end - local_head_start != local_num_heads:
            raise ValueError(
                f"Mooncake local HND head shape does not match inferred topology for spec {spec_index}: "
                f"shape={local_num_heads}, interval={local_head_end - local_head_start}"
            )
        # 远端同样要求 head 区间宽度等于其 block shape 的 head 数
        if remote_head_end - remote_head_start != remote_num_heads:
            raise ValueError(
                f"Mooncake remote HND head shape does not match inferred topology for spec {spec_index}: "
                f"shape={remote_num_heads}, interval={remote_head_end - remote_head_start}"
            )

        # 内偏移 = 交集起点相对各端 head 区间的偏移 * 单 head 字节数
        local_head_offset = transfer_head_start - local_head_start
        remote_head_offset = transfer_head_start - remote_head_start
        # 本次传输的 head 数与字节长度
        num_transfer_heads = transfer_head_end - transfer_head_start
        # 逐层追加：每层地址表独立，但 head 区间相同
        for (local_layer_index, remote_layer_index), transfer_entries in transfer_entries_by_layer.items():
            local_base_addrs = self.kv_caches_base_addr[local_layer_index]
            remote_base_addrs = remote_tp_metadata.kv_caches_base_addr[remote_layer_index]
            # 两端 cache tensor 数必须一致，否则基址无法一一配对，head 偏移也就无从施加
            if len(local_base_addrs) != len(remote_base_addrs):
                raise ValueError(
                    f"Mooncake KV tensor count mismatch for layer {self.layer_names[local_layer_index]!r}: "
                    f"local={len(local_base_addrs)}, remote={len(remote_base_addrs)}"
                )
            # 同 spec 内所有层的 head 数必须一致，否则不能共用同一套区间计算
            if self.block_shapes[local_layer_index][0][0] != local_num_heads:
                raise ValueError(f"Mooncake local head count differs within spec {spec_index}")
            if remote_metadata.block_shapes[remote_layer_index][0][0] != remote_num_heads:
                raise ValueError(f"Mooncake remote head count differs within local spec {spec_index}")

            # 每个 K/V 组件都按 head 轴切分，组件间 head 数必须相同
            for cache_index, (local_base_addr, remote_base_addr) in enumerate(zip(local_base_addrs, remote_base_addrs)):
                local_block_shape = self.block_shapes[local_layer_index][cache_index]
                remote_block_shape = remote_metadata.block_shapes[remote_layer_index][cache_index]
                # K/V 每个组件的首轴都必须是 head 数，否则下面按 head 切分不成立
                if not local_block_shape or local_block_shape[0] != local_num_heads:
                    raise ValueError(
                        f"Mooncake local K/V head counts differ for layer {self.layer_names[local_layer_index]!r}"
                    )
                if not remote_block_shape or remote_block_shape[0] != remote_num_heads:
                    raise ValueError(
                        f"Mooncake remote K/V head counts differ for layer {self.layer_names[local_layer_index]!r}"
                    )

                local_block_stride = self.block_strides[local_layer_index][cache_index]
                remote_block_stride = remote_metadata.block_strides[remote_layer_index][cache_index]
                local_block_len = self.block_lens[local_layer_index][cache_index]
                remote_block_len = remote_metadata.block_lens[remote_layer_index][cache_index]
                # block 长度必须能被 head 数整除，才能按 head 切出等长子块
                if local_block_len % local_num_heads or remote_block_len % remote_num_heads:
                    raise ValueError(
                        f"Mooncake HND block length is not divisible by head count for layer "
                        f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                    )
                # 单 head 字节数，两端必须一致
                local_head_len = local_block_len // local_num_heads
                remote_head_len = remote_block_len // remote_num_heads
                # P/D 单 head 大小不同说明布局不可互传，必须拒绝
                if local_head_len != remote_head_len:
                    raise ValueError(
                        f"Mooncake P/D head length mismatch for layer {self.layer_names[local_layer_index]!r}, "
                        f"cache {cache_index}: local={local_head_len}, remote={remote_head_len}"
                    )
                # 传输长度 = head 数 * 单 head 字节数；内偏移按 head 偏移折算
                transfer_len = num_transfer_heads * local_head_len
                local_inner_offset = local_head_offset * local_head_len
                remote_inner_offset = remote_head_offset * remote_head_len
                # 仅当 stride、块长与传输长度三者相等时，连续块才能合并成一段
                coalesce = (
                    local_block_stride == local_block_len == transfer_len
                    and remote_block_stride == remote_block_len == transfer_len
                )
                # 逐请求追加地址数组
                for request_id, _, _ in transfer_entries:
                    self._append_block_transfer_addresses(
                        block_transfer_ranges=get_block_transfer_ranges(request_id, coalesce),
                        local_base_addr=local_base_addr,
                        remote_base_addr=remote_base_addr,
                        local_block_stride=local_block_stride,
                        remote_block_stride=remote_block_stride,
                        transfer_len=transfer_len,
                        local_inner_offset=local_inner_offset,
                        remote_inner_offset=remote_inner_offset,
                        src_list=src_list,
                        dst_list=dst_list,
                        length_list=length_list,
                        address_components_cache=address_components_cache,
                        request_cache_key=(request_id, coalesce),
                    )

        return None

    def _execute_tp_transfer_bucket(
        self,
        remote_pp_rank: int,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
        remote_metadata: MooncakePPTransferMetadata,
        transfer_entries_by_spec: dict[
            int,
            dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
        ],
    ) -> None:
        """Calculate addresses and execute one remote PP/PCP/TP transfer bucket.

        ``transfer_entries_by_spec`` maps local spec index to layer-index pairs,
        then to ``(request_id, local_block_ids, remote_block_ids)`` records.
        """
        # 收集本桶所有 spec 的地址数组，最后 concat 成一次 batch READ
        post_read_actions: list[Callable[[], None]] = []
        src_chunks: list[npt.NDArray[np.uint64]] = []
        dst_chunks: list[npt.NDArray[np.uint64]] = []
        length_chunks: list[npt.NDArray[np.uint64]] = []
        # 逐 spec 生成地址；Mamba 分支可能返回 post-action（当前恒为 None）
        for spec_index, transfer_entries_by_layer in transfer_entries_by_spec.items():
            post_read_action = self._append_spec_transfer_addresses(
                spec_index=spec_index,
                remote_pcp_rank=remote_pcp_rank,
                remote_tp_rank=remote_tp_rank,
                remote_pcp_size=remote_pcp_size,
                remote_tp_size=remote_tp_size,
                remote_dcp_size=remote_dcp_size,
                transfer_entries_by_layer=transfer_entries_by_layer,
                remote_metadata=remote_metadata,
                src_list=src_chunks,
                dst_list=dst_chunks,
                length_list=length_chunks,
            )
            if post_read_action is not None:
                post_read_actions.append(post_read_action)

        # concat 后若没有实际区间，说明本桶无需传输，直接返回
        src_addrs = concat_uint64_chunks(src_chunks)
        if not src_addrs.size:
            return
        dst_addrs = concat_uint64_chunks(dst_chunks)
        lengths = concat_uint64_chunks(length_chunks)
        # 会话地址取该远端 (pcp,tp) 的 transfer engine RPC 地址
        tp_metadata = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        session_id = f"{tp_metadata.local_ip}:{tp_metadata.te_rpc_port}"
        # 汇总本桶涉及的所有请求 id，仅用于日志定位
        request_ids = sorted(
            {
                request_id
                for transfer_entries_by_layer in transfer_entries_by_spec.values()
                for transfer_entries in transfer_entries_by_layer.values()
                for request_id, _, _ in transfer_entries
            }
        )
        transfer_start_time = time.perf_counter()
        # 同步 batch READ：阻塞直到全部区间完成，返回负数表示失败
        ret = batch_transfer_sync_read(self.engine, session_id, src_addrs, dst_addrs, lengths)
        # 失败时抛异常，由上层把该桶覆盖的请求标记失败并上报失败块
        if ret < 0:
            raise RuntimeError(
                "Mooncake KV transfer failed for remote "
                f"PP/PCP/TP rank {remote_pp_rank}/{remote_pcp_rank}/{remote_tp_rank}, ret={ret}"
            )
        # 成功后才执行 post-read 动作（未来可用于 READ 后校验/统计）
        for action in post_read_actions:
            action()
        # 统计耗时与字节数，便于观察单桶传输开销
        transfer_elapsed_ms = (time.perf_counter() - transfer_start_time) * 1000
        logger.info(
            "KV cache transfer for requests %s took %.2f ms (%d ranges, %d bytes). "
            "local_ip %s local_device_id %s remote_session_id %s",
            request_ids,
            transfer_elapsed_ms,
            int(lengths.size),
            int(lengths.sum()),
            self.local_metadata.local_ip,
            self.tp_rank,
            session_id,
        )

    @staticmethod
    def _validate_remote_metadata(
        metadata: MooncakeTransferMetadataGroups,
        expected_engine_id: str,
    ) -> None:
        # engine_id 不匹配说明拿到的不是目标 engine 的元数据（端口/缓存串了）
        if metadata.engine_id != expected_engine_id:
            raise ValueError(
                "Mooncake producer metadata engine ID mismatch: expected "
                f"{expected_engine_id!r}, got {metadata.engine_id!r}"
            )
        # 空元数据说明 P 侧尚未注册缓存或 scheduler 聚合失败
        if not metadata.metadata_by_pp_rank:
            raise ValueError("Mooncake producer scheduler returned no PP metadata")
        # PP 必须是完整的 0..pp_size-1，缺一个就无法覆盖全部层
        expected_pp_ranks = set(range(metadata.pp_size))
        if set(metadata.metadata_by_pp_rank) != expected_pp_ranks:
            raise ValueError(
                "Mooncake producer scheduler returned incomplete PP ranks: "
                f"expected {sorted(expected_pp_ranks)}, got {sorted(metadata.metadata_by_pp_rank)}"
            )
        # PCP 规模非法会导致后续 rank 展平除零或错位
        if metadata.pcp_size <= 0:
            raise ValueError(f"Mooncake producer returned invalid PCP size {metadata.pcp_size}")

        # 任何 PP/PCP 下没有 TP 元数据，意味着该分片没有 worker 提供服务
        empty_pcp_ranks = [
            (pp_rank, pcp_rank)
            for pp_rank, pp_metadata in metadata.metadata_by_pp_rank.items()
            for pcp_rank, pcp_metadata in pp_metadata.metadata_by_pcp_rank.items()
            if not pcp_metadata.metadata_by_tp_rank
        ]
        if empty_pcp_ranks:
            raise ValueError(
                f"Mooncake producer scheduler returned no TP metadata for PP/PCP ranks {sorted(empty_pcp_ranks)}"
            )
        expected_pcp_ranks = set(range(metadata.pcp_size))
        # 每个 PP rank 的 PCP 集合必须完整，否则部分 PP 段的层无人发布
        invalid_pcp_layouts = {
            pp_rank: sorted(pp_metadata.metadata_by_pcp_rank)
            for pp_rank, pp_metadata in metadata.metadata_by_pp_rank.items()
            if set(pp_metadata.metadata_by_pcp_rank) != expected_pcp_ranks
        }
        if invalid_pcp_layouts:
            raise ValueError(
                "Mooncake producer scheduler returned incomplete PCP ranks: "
                f"expected {sorted(expected_pcp_ranks)}, got {invalid_pcp_layouts}"
            )
        # TP rank 必须落在 [0, tp_size) 且每个 (pp,pcp) 下都齐全
        expected_tp_ranks = set(range(metadata.tp_size))
        invalid_tp_ranks = {
            tp_rank
            for pp_metadata in metadata.metadata_by_pp_rank.values()
            for pcp_metadata in pp_metadata.metadata_by_pcp_rank.values()
            for tp_rank in pcp_metadata.metadata_by_tp_rank
            if tp_rank < 0 or tp_rank >= metadata.tp_size
        }
        if invalid_tp_ranks:
            raise ValueError(f"Mooncake producer scheduler returned invalid TP ranks {sorted(invalid_tp_ranks)}")
        # 每个 (pp,pcp) 的 TP rank 集合也必须完整，缺一个该分片就无人发布地址
        incomplete_tp_layouts = {
            (pp_rank, pcp_rank): sorted(pcp_metadata.metadata_by_tp_rank)
            for pp_rank, pp_metadata in metadata.metadata_by_pp_rank.items()
            for pcp_rank, pcp_metadata in pp_metadata.metadata_by_pcp_rank.items()
            if set(pcp_metadata.metadata_by_tp_rank) != expected_tp_ranks
        }
        if incomplete_tp_layouts:
            raise ValueError(
                "Mooncake producer scheduler returned incomplete TP ranks: "
                f"expected {sorted(expected_tp_ranks)}, got {incomplete_tp_layouts}"
            )

    def _get_remote_metadata(
        self,
        remote_engine_id: str,
        remote_host: str,
        remote_port: int,
    ) -> MooncakeTransferMetadataGroups:
        # 命中缓存直接返回：元数据在 engine 生命周期内不变，重复查询只增加握手开销
        cached_metadata = self.remote_metadata.get(remote_engine_id)
        if cached_metadata is not None:
            return cached_metadata

        # 用 REQ 套接字向 P scheduler 请求元数据；zmq_ctx 负责创建与销毁上下文
        path = make_zmq_path("tcp", remote_host, remote_port)
        with zmq_ctx(zmq.REQ, path) as sock:  # type: ignore[attr-defined]
            # 发送/接收都设 1s 超时，避免元数据服务异常时接收线程永久阻塞
            sock.setsockopt(zmq.SNDTIMEO, 1000)  # type: ignore[attr-defined]
            sock.setsockopt(zmq.RCVTIMEO, 1000)  # type: ignore[attr-defined]
            # 消息体只是一个 tag，scheduler 根据它返回该 engine 的完整拓扑
            ensure_zmq_send(
                sock,
                self.encoder.encode((b"get_meta_msg",)),
                path,
            )
            metadata_bytes = ensure_zmq_recv(sock, path)

        # 空响应视为查询失败：没有元数据就无法计算任何地址
        if not metadata_bytes:
            raise RuntimeError(
                f"Mooncake producer scheduler returned no transfer metadata for engine {remote_engine_id!r} from {path}"
            )

        # 解码为强类型结构，随后做完整性与身份校验
        transfer_metadata = self.decoder.decode(metadata_bytes)
        self._validate_remote_metadata(transfer_metadata, remote_engine_id)
        # 预计算远端 TP 候选组与层对齐关系，之后每个请求直接复用
        remote_tp_rank_groups, remote_layer_index_pairs = self._build_remote_transfer_layout(transfer_metadata)
        # 三个缓存分别保存原始元数据、候选组、层对，键都是 engine_id
        self.remote_metadata[remote_engine_id] = transfer_metadata
        self.remote_tp_rank_groups[remote_engine_id] = remote_tp_rank_groups
        self.remote_layer_index_pairs[remote_engine_id] = remote_layer_index_pairs
        # debug 打印布局结果，仅在排查 TP 分组/层对齐问题时开启
        logger.debug(
            "Mooncake remote transfer layout for engine %s: TP candidates=%s, layer index pairs=%s",
            remote_engine_id,
            remote_tp_rank_groups,
            remote_layer_index_pairs,
        )
        return transfer_metadata


_ReceivingThreadT = TypeVar("_ReceivingThreadT", bound=MooncakePullRecvingThread)


class MooncakePullConnectorWorker(MooncakeBaseConnectorWorker):
    """Worker-side framework for Mooncake pull transfers."""

    # receiving_thread_cls 允许子类替换接收线程实现（如 MemFabric）
    receiving_thread_cls: type[MooncakePullRecvingThread] | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # 接收线程延迟到 register_kv_caches 创建，因为必须先有本地地址表
        self._recving_thread: MooncakePullRecvingThread | None = None

    def _build_recving_thread(
        self, thread_cls: type[_ReceivingThreadT], ready_event: threading.Event, **kwargs: Any
    ) -> _ReceivingThreadT:
        # 必须已完成 register_kv_caches，否则没有本地地址表可传给线程
        metadata = self.xfer_handshake_metadata
        if not isinstance(metadata, MooncakeTransferMetadata):
            raise RuntimeError("Mooncake KV caches were registered without transfer metadata")
        # 把 worker 的配置、并行 rank、本地元数据与 device 交给接收线程
        return thread_cls(
            engine=self.engine,  # 与本地注册共用的传输引擎
            vllm_config=self.vllm_config,
            kv_cache_config=self.kv_cache_config,
            kv_cache_specs=self.kv_cache_specs,
            layer_name_to_group_index=self.layer_name_to_group_index,
            layer_name_to_spec_index=self.layer_name_to_spec_index,
            local_metadata=metadata,  # 本地地址表（注册时生成）
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            dp_rank=self.dp_rank,
            dp_size=self.dp_size,
            pcp_rank=self.pcp_rank,
            pcp_size=self.pcp_size,
            dcp_rank=self.dcp_rank,
            dcp_size=self.dcp_size,
            device=torch.npu.current_device(),  # 线程绑定的 NPU 序号
            ready_event=ready_event,
            **kwargs,
        )

    def _create_recving_thread(self, ready_event: threading.Event) -> MooncakePullRecvingThread:
        # 未指定子类时使用默认接收线程
        thread_cls = self.receiving_thread_cls or MooncakePullRecvingThread
        return self._build_recving_thread(thread_cls, ready_event)

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor | list[torch.Tensor]],
    ) -> None:
        """Register caches and start the D-side pull execution thread."""
        # 先完成基类注册（生成地址表并注册显存），再启动接收线程
        super().register_kv_caches(kv_caches)
        # 只有 KV consumer（D 侧）需要接收线程；P 侧只发布地址
        if self.kv_transfer_config.is_kv_consumer:
            # ready_event 用于等待线程完成 NPU 绑核，避免请求入队后无人消费
            ready_event = threading.Event()
            self._recving_thread = self._create_recving_thread(ready_event)
            self._recving_thread.start()
            # 超时未就绪说明线程启动失败，必须快速失败而不是让请求悬空
            if not ready_event.wait(timeout=10):
                raise RuntimeError("Timed out starting Mooncake pull receiving thread")
            # 线程可能启动后又异常退出，需再确认存活
            if not self._recving_thread.is_alive():
                raise RuntimeError("Mooncake pull receiving thread failed to start")

    # 【阅读提示】D 侧入口：按 remote_engine_id 分组，把 ReqMeta 投递给接收线程。
    # do_virtual 的健康探针直接完成，不产生 READ。
    def start_load_kv(self, metadata: MooncakeConnectorMetadata) -> None:
        """Start the pull operations described by scheduler metadata."""
        # 本 step 没有拉取请求时直接返回，避免无谓的分组与入队
        if not metadata.requests:
            return
        # P 侧（producer）不走 pull 路径，只有 consumer 需要提交 READ
        if self.kv_transfer_config.is_kv_consumer:
            assert self._recving_thread is not None
            # 按 remote_engine_id 分组：同 engine 的请求共享一次元数据查询
            request_groups: dict[str, dict[str, ReqMeta]] = {}
            for request_id, request_metadata in metadata.requests.items():
                # 虚拟请求不搬数据，直接以完成上报，用于健康探针/压测
                if request_metadata.do_virtual:
                    logger.debug("Mooncake virtual receive completed without transfer: %s", request_id)
                    self._recving_thread.add_not_transfer_request(request_id)
                    continue
                # 累积到该 engine 的请求表，稍后整批入队
                requests = request_groups.setdefault(request_metadata.remote_engine_id, {})
                requests[request_id] = request_metadata

            # 每个 engine 入队一次，接收线程按批处理
            for remote_engine_id, requests in request_groups.items():
                self._recving_thread.add_requests(remote_engine_id, requests)

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Return completed receives, including their failure status."""
        # 线程未创建（非 consumer）时返回空结果，保持接口一致
        return (
            self._recving_thread.get_and_clear_finished_requests()
            if self._recving_thread is not None
            else KVConnectorTransferResults()
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return local block IDs whose pull operations failed."""
        # 未启动接收线程时没有失败块可上报
        if self._recving_thread is None:
            return set()
        return self._recving_thread.get_and_clear_invalid_block_ids()


__all__ = [
    "MooncakePullConnectorWorker",
    "MooncakePullRecvingThread",
]


# MemFabric 传输适配：通过 MRO 复用 _MemFabricTransport 覆写的引擎创建逻辑
class _MemFabricPullWorker(_MemFabricTransport, MooncakePullConnectorWorker):
    pass
