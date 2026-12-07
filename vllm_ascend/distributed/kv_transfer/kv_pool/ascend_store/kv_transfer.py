# =============================================================================
# 【源码阅读导读】kv_transfer：KV Pool 的整块收发线程
#
# 文件职责：
#   定义 KVTransferThread 基类及整块模式的 KVCacheStoreSendingThread /
#   KVCacheStoreRecvingThread，负责把 ReqMeta 展开成 (key, addr, size)，
#   调用后端 put/get，并把完成、失败与 KV 事件回传给 worker。
#   layerwise 版本在 layerwise/kv_transfer.py，继承同一基类。
#
# 在整体链路中的位置：
#   保存：worker.wait_for_save -> add_save_batch（请求 + KVCacheStoreBatch 栅栏）
#     -> 线程 run -> _handle_stored_request -> m_store.put -> completed_events
#     -> scheduler 侧 InFlightSaveBlockTracker 达 quorum 后释放 block。
#   加载：worker.start_load_kv -> recv_thread.add_request
#     -> _handle_request -> m_store.get -> set_finished_request
#     -> get_finished 返回 done_recving。
#   线程与主线程只通过 request_queue、finished_requests、completed_events 交互。
#
# 阅读顺序 / 关键类：
#   1. KVTransferThread：队列、停止标记、失败传播、run/_handle_request 模板方法。
#   2. KVCacheStoreBatch：一次 save batch 的完成栅栏。
#   3. KVCacheStoreSendingThread：_handle_stored_request 的分组/掩码/PUT/事件。
#   4. KVCacheStoreRecvingThread：_handle_request 的 key 展开、GET 与失败归类。
#
# 关键概念：
#   - request_queue：唯一输入通道；put 入队前必须持有 _request_submit_lock。
#   - _fatal_error：线程内未捕获异常会置位，后续提交被拒绝，等待方 raise。
#   - _saved_offsets：请求级持久高水位，成功后推进，失败区间下次重试。
#   - store_job_id：请求代际标识，req_id 被抢占复用后仍能区分两次保存。
#   - completed_events：event_id -> 完成计数，供 scheduler quorum 释放 block。
#
# 注意：
#   - 保存与加载共用 token_database 的不可变布局快照，不要在传输线程里修改它。
#   - 失败时要显式记录 invalid block / failed request，不能静默跳过。
#   - run() 退出前不会 drain 队列；残留请求由异常清理逻辑统一置为完成。
# =============================================================================

from __future__ import annotations

import ctypes
import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from vllm.distributed.kv_events import BlockStored
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import AttentionLoadGate
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    Backend,
    require_aligned_batch_results,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import MemoryLocation
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ChunkedTokenDatabase,
    ReqMeta,
    block_hash_to_str,
    get_block_hashes,
)

_TRANSFER_SHUTDOWN_POLL_S = 0.1


def get_bulk_by_memory_location(
    backend: Backend,
    keys: list[str],
    addrs: list[list[int]],
    sizes: list[list[int]],
    *,
    memory_locations: list[MemoryLocation],
    tp_rank: int = 0,
) -> list[int] | None:
    """Group and rotate homogeneous batches, then restore input key order."""
    # 四个列表必须一一对应：任何一个错位都会让 key 与目标地址对不上。
    if not len(keys) == len(addrs) == len(sizes) == len(memory_locations):
        raise ValueError("Bulk GET requires one buffer list and memory location per key")
    # 只有 DEVICE/HOST 两种介质桶；未知值直接报错，避免把数据静默写到错误介质。
    indices_by_location: dict[MemoryLocation, list[int]] = {MemoryLocation.DEVICE: [], MemoryLocation.HOST: []}
    for index, location in enumerate(memory_locations):
        if location not in indices_by_location:
            raise ValueError(f"Unsupported bulk GET memory location: {location!r}")
        # 记录原始下标而非元素本身，回填时才能还原调用方的输入顺序。
        indices_by_location[location].append(index)

    # 预填 -1：只有真正参与过批量 get 的下标才会被覆盖成后端返回码。
    results = [-1] * len(keys)
    for memory_location, indices in indices_by_location.items():
        # 空桶跳过，避免为一次不存在的传输发起后端调用。
        if not indices:
            continue
        # Start each TP rank at a different key to spread concurrent reads across the pool.
        # 组内轮转：每个 TP rank 从不同 key 起读，降低多 rank 同时抢同一前缀的概率。
        rotation = tp_rank % len(indices)
        indices = indices[rotation:] + indices[:rotation]
        batch_keys = [keys[i] for i in indices]
        # 同介质才能合并成一次批量 get，介质由 memory_location 交给后端选择。
        codes = backend.get(
            batch_keys, [addrs[i] for i in indices], [sizes[i] for i in indices], memory_location=memory_location
        )
        # None 表示整批失败：直接放弃这一批，不伪造部分成功的结果。
        if codes is None:
            return None
        # 返回条数必须与请求条数对齐，否则 zip 会静默截断并错配返回码。
        for i, code in zip(indices, require_aligned_batch_results("Bulk GET", batch_keys, codes), strict=True):
            results[i] = code
    return results


# 【阅读提示】传输线程基类：只实现队列/生命周期/通用 lookup，具体 put/get
# 由子类覆写 _handle_request。add_request 与 fatal 状态迁移共用提交锁，
# 保证失败后不会再有新任务进入无人消费的队列。
class KVTransferThread(threading.Thread):
    # 失败 block 集合由外部（scheduler/worker）注入并共用同一把锁，跨对象保持一致。
    _invalid_block_ids: set[int]
    _invalid_block_ids_lock: threading.Lock

    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        dcp_size: int = 1,
        ready_event: threading.Event | None = None,
        name: str = "KVTransferThread",
    ):
        super().__init__(daemon=True, name=name)
        # 守护线程：进程退出时不需要 join，残留的传输请求随进程一起丢弃。
        self.m_store = m_store
        # ready_event 由 worker 阻塞等待，表示 set_device 已完成、后端可以收发。
        self.ready_event = ready_event or threading.Event()
        self.block_size = block_size
        self.tp_rank = tp_rank
        self.dcp_size = dcp_size
        self.token_database = token_database
        # 保护 finished/failed/stored/saved 等簿记状态的唯一互斥量。
        self.done_task_lock = threading.Lock()
        # Serialize request submission with the transition to a fatal state.
        # Otherwise a producer can enqueue immediately after the failed
        # consumer has drained the queue, leaving work with no live consumer.
        self._request_submit_lock = threading.Lock()
        # 置位后不再接收新请求；已阻塞在 get() 的消费者靠哨兵 None 唤醒。
        self._stopping = threading.Event()
        # 唯一输入通道：元素是 ReqMeta 或 KVCacheStoreBatch 栅栏，严格 FIFO 处理。
        self.request_queue: queue.Queue[Any] = queue.Queue()
        # finished 表示“处理结束”，failed 表示“处理失败”，两者都在 done_task_lock 下读写。
        self.finished_requests: set[str] = set()
        self.failed_requests: set[str] = set()
        # 事件缓冲区只做 append/copy-clear 两种操作，锁覆盖的临界区非常短。
        self.kv_event_lock = threading.Lock()
        self.kv_events: list[BlockStored] = []
        # 线程内未捕获异常存放在这里；非 None 即表示消费者已死，后续提交必须被拒绝。
        self._fatal_error: BaseException | None = None
        # 降级开关：一旦对应方向失败就置位，提示上层不要再发起同类操作。
        self.save_disabled = threading.Event()
        self.load_disabled = threading.Event()

    def _mark_failed_requests(self, requests: list[ReqMeta]) -> None:
        # 失败请求的 KV 已不可信，先关掉 can_save，防止它被后续保存逻辑再次使用。
        logger.error("Memcache transfer failed for requests=%s", [request.req_id for request in requests])
        for request in requests:
            request.can_save = False
        # 多 group（混合 cache）只能整体上报失败；单 group 走更细的 block 失效。
        with self.done_task_lock:
            self.failed_requests.update(request.req_id for request in requests if len(request.block_ids_by_group) > 1)
        # 置位 save_disabled，让上层停止继续提交保存任务。
        self.save_disabled.set()
        self._invalidate_failed_request_blocks(requests)

    def _invalidate_failed_request_blocks(self, requests: list[ReqMeta]) -> None:
        # 单 group 请求按 block 粒度失效；block_id 0 是 null block，不属于任何真实缓存。
        with self._invalid_block_ids_lock:
            self._invalid_block_ids.update(
                block_id
                for request in requests
                if len(request.block_ids_by_group) == 1
                for group in request.block_ids_by_group
                for block_id in group
                if block_id > 0
            )

    def get_and_clear_failed_requests(self) -> set[str]:
        # 读-清一体：同一个失败只会被上报一次，避免重复触发重试。
        with self.done_task_lock:
            failed = self.failed_requests.copy()
            self.failed_requests.clear()
        return failed

    def _get_block_size(self, kv_cache_group_id: int = 0) -> int:
        # block_size 允许逐组不同；组号越界时回退到第 0 组，保持旧单组行为。
        if isinstance(self.block_size, list):
            if kv_cache_group_id >= len(self.block_size):
                return self.block_size[0]
            return self.block_size[kv_cache_group_id]
        return self.block_size

    def add_request(self, request: Any) -> None:
        # 提交与 fatal 迁移共用同一把锁，杜绝“队列已 drain 又有新任务入队”的窗口。
        with self._request_submit_lock:
            # 已停止：静默丢弃，调用方通过 finished 集合或上层超时兜底。
            if self._stopping.is_set():
                return
            # 消费者已死：交给子类做失败簿记，绝不能让任务悬空在无人处理的队列里。
            if self._fatal_error is not None:
                self._reject_failed_submission(request)
                return
            self.request_queue.put(request)

    def stop(self) -> None:
        # None 是停止哨兵；只有线程存活时才需要它来唤醒阻塞的 get()。
        with self._request_submit_lock:
            if not self._stopping.is_set():
                self._stopping.set()
                if self.is_alive():
                    self.request_queue.put(None)

    def _wait_for_event(
        self,
        event: threading.Event | AttentionLoadGate,
        failure_checker: Callable[[], None] | None = None,
    ) -> bool:
        # 分片轮询而非无限 wait，才能周期性响应 stop() 与致命错误。
        while not self._stopping.is_set():
            # 事件已就绪且期间没有收到停止信号，才认为是真正等到。
            if event.wait(timeout=_TRANSFER_SHUTDOWN_POLL_S):
                return not self._stopping.is_set()
            # 每轮都查一次失败，避免等待方在消费者死亡后永久阻塞。
            if failure_checker is not None:
                failure_checker()
        return False

    def get_and_clear_finished_requests(
        self,
        req_ids: set[str] | None = None,
    ) -> set[str]:
        """
        Get and clear the requests that have been completed.
        Returns:
            A set of request IDs that have been completed.
        """
        # 消费完成标记必须在同一临界区内完成，否则两个调用方会重复拿到同一条。
        with self.done_task_lock:
            if req_ids is None:
                finished_requests = self.finished_requests.copy()
                self.finished_requests.clear()
            else:
                # 只取交集：不在调用方关注列表里的完成标记继续留在集合中。
                finished_requests = self.finished_requests & req_ids
                self.finished_requests -= finished_requests
        return finished_requests

    def discard_finished_requests(self, req_ids: set[str]) -> None:
        # 只丢弃不返回：请求被抢占/取消后清掉陈旧完成标记，防止误唤醒。
        with self.done_task_lock:
            self.finished_requests -= req_ids

    def raise_if_failed(self) -> None:
        # 用 from 保留原始异常链，等待方能看到真正的根因而不是笼统的线程失败。
        if self._fatal_error is not None:
            raise RuntimeError(f"{self.name} failed during asynchronous transfer") from self._fatal_error

    def set_finished_request(self, req_id):
        # 只登记“结束”，是否失败由 failed_requests 单独表达，读取方二选一判断。
        with self.done_task_lock:
            self.finished_requests.add(req_id)

    def _batch_copy(self, gvas: np.ndarray, addrs: np.ndarray, sizes: np.ndarray, direction: int) -> int:
        # 空批次直接返回成功，避免把空数组交给底层 C 接口触发未定义行为。
        if len(gvas) == 0:
            return 0

        # direction: 0/SMEMB_COPY_L2G = save (write), 1/SMEMB_COPY_G2L = load (read)
        # 日志里用可读的方向名，排查时不必回翻常量定义。
        dir_name = "save(L2G)" if direction == 0 else "load(G2L)" if direction == 1 else f"dir{direction}"
        # 一次性 tolist，避免底层逐元素回调 numpy 造成的额外开销。
        gva_list, size_list = gvas.tolist(), sizes.tolist()
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[KVPOOL] batch_copy %s gvas=%d total_bytes=%d", dir_name, len(gvas), sizes.sum())
            logger.debug("[KVPOOL] batch_copy %s gvas=%s sizes=%s", dir_name, gva_list, size_list)
        # 底层 store 句柄必须在 set_device 之后才可用，这里断言防止未初始化就拷贝。
        assert self.m_store.store is not None
        res = self.m_store.store.batch_copy(gva_list, addrs.tolist(), size_list, direction)
        # 返回码非 0 只记录不抛出，由调用方决定是否整体判失败并重试。
        if res != 0:
            logger.error("[KVPOOL] batch_copy %s FAILED res=%d", dir_name, res)
        return res

    @staticmethod
    def _normalize_transfer_ranges(
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_offsets: list[list[int]],
    ) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
        """Validate range metadata and omit zero-sized segments."""
        # 三个区间列表都要与 keys 等长，否则无法把某一行元数据归属到具体 key。
        if not (len(all_buffers) == len(all_sizes) == len(all_offsets) == len(keys)):
            raise ValueError("Layerwise range metadata must contain one buffer/size/offset row per key")
        # 第一遍只做校验并记录是否存在 0 长度片段，决定后续是否需要重建列表。
        has_zero_size = False
        for buffers, sizes, offsets in zip(all_buffers, all_sizes, all_offsets, strict=True):
            # 行内三个列表必须等长，任何错位都会让地址与长度不匹配。
            if not (len(buffers) == len(sizes) == len(offsets)):
                raise ValueError("Layerwise range rows must align buffers, sizes, and offsets")
            if sizes:
                smallest = min(sizes)
                # 负数表示元数据已损坏，直接拒绝而不是向下裁剪成 0。
                if smallest < 0:
                    raise ValueError(f"Layerwise range size must be non-negative, got {smallest}")
                if smallest == 0:
                    has_zero_size = True
        # 没有 0 长度片段时直接返回原对象，避免热路径上多做一次复制。
        if not has_zero_size:
            return all_buffers, all_sizes, all_offsets

        # 有 0 长度片段时逐行重建，只保留 size>0 的项，三个平行列表同步裁剪。
        normalized_buffers: list[list[int]] = []
        normalized_sizes: list[list[int]] = []
        normalized_offsets: list[list[int]] = []
        for buffers, sizes, offsets in zip(all_buffers, all_sizes, all_offsets, strict=True):
            # 记录保留项的下标，保证 buffer/size/offset 三者仍一一对应。
            nonempty = [index for index, size in enumerate(sizes) if size > 0]
            normalized_buffers.append([buffers[index] for index in nonempty])
            normalized_sizes.append([sizes[index] for index in nonempty])
            normalized_offsets.append([offsets[index] for index in nonempty])
        return normalized_buffers, normalized_sizes, normalized_offsets

    def _set_os_thread_name(self) -> None:
        # 仅在 Linux 生效（libc.so.6）；其他平台加载失败会落到 except 静默跳过。
        try:
            libc = ctypes.CDLL("libc.so.6")
            # Linux task comm is limited to 15 visible bytes plus NUL.
            libc.prctl(15, self.name[:15].encode(), 0, 0, 0)
        except Exception:
            pass

    def _initialize_for_transfer(self) -> bool:
        # 顺序有意义：先命名线程便于排查，再绑定设备，最后才置 ready 让 worker 提交。
        self._set_os_thread_name()
        self.m_store.set_device()
        self.ready_event.set()
        return True

    # 【阅读提示】线程主循环：先初始化后端（set_device + ready_event），
    # 然后阻塞取队列；None 是停止哨兵。任何 _handle_request 异常都会记录
    # _fatal_error、尽力清理当前请求并退出线程，让等待方通过 raise_if_failed 感知。
    def run(self):
        """Run the thread to handle KV cache transfer requests."""
        # 初始化失败时直接退出；子类会把异常写进 ready_event，让等待方也能感知。
        if not self._initialize_for_transfer():
            return
        # 单消费者循环：每个分支必须恰好 task_done 一次，否则 unfinished_tasks 会泄漏。
        while True:
            request_data = None
            try:
                # 阻塞取任务；None 是 stop() 放入的唯一停止哨兵。
                request_data = self.request_queue.get()
                # 收到哨兵或已要求停止：先确认出队，再决定退出或继续 drain。
                if request_data is None or self._stopping.is_set():
                    self.request_queue.task_done()
                    if request_data is None:
                        return
                    continue
                self._handle_request(request_data)
            except Exception as e:
                # 在提交锁内置 fatal：保证失败转移与新请求入队互斥，不会留下孤儿任务。
                with self._request_submit_lock:
                    self._fatal_error = e
                    try:
                        # 尽力为当前请求和残留队列补完簿记，清理失败也不能掩盖原始异常。
                        self._handle_request_exception(request_data)
                    except Exception:
                        logger.exception("Failed to clean up KV transfer request after an unexpected dispatch error")
                logger.error(
                    "Error in KVCacheTransferThread(%s). type=%s, error=%s. Check thread state and request processing.",
                    self.name,
                    type(e).__name__,
                    e,
                )
                # 线程就此终止；后续提交会看到 _fatal_error 并被拒绝。
                return

    # 【阅读提示】模板方法：基类空实现，发送/接收线程分别覆写为
    # “存一批 ReqMeta”与“取一个 ReqMeta”。
    def _handle_request(self, req_meta: Any):
        pass

    def _handle_request_exception(self, request_data: Any):
        """Allow subclasses to complete queue/request bookkeeping on errors."""
        pass

    def _reject_failed_submission(self, request_data: Any) -> None:
        # 默认只记日志；接收线程覆写后会把被拒请求补记成“已完成且失败”。
        logger.error("Reject KV transfer submission to failed thread %s: %s", self.name, self._fatal_error)

    def lookup(
        self,
        keys: list[str],
    ) -> list[bool]:
        """
        Check the existence of all keys from the cache engine.
        :return: A bool list where True means the key exists in store.
        """
        try:
            # exists 返回逐 key 的 0/1；这里归一化成 bool，避免调用方关心具体编码。
            res = self.m_store.exists(keys)  # type: ignore[assignment]
            exists_list = [False] * len(keys)
            for index, value in enumerate(res):  # type: ignore[arg-type]
                exists_list[index] = value == 1
            return exists_list
        except Exception as e:
            # 查询失败按“全部不存在”处理：宁可多写一次，也不能误判命中导致丢 KV。
            logger.error(
                "Remote connection failed in lookup. type=%s, error=%s. Check network and remote store.",
                type(e).__name__,
                e,
            )
            return [False] * len(keys)

    def _get_missing_indices(self, keys: list[str], require_exists_check: bool = False) -> list[int]:
        """Filter existing keys unless the backend can do so during put.

        Callers that need the exact newly stored key set, such as KV event
        publishers, can force connector-side filtering.
        """
        # 后端 put 自带去重能力时跳过 lookup，省掉一次全量 exists 网络往返。
        if not require_exists_check and not self.m_store.requires_exists_before_put:
            return list(range(len(keys)))
        # 需要精确“本次新写入”集合（如发 KV 事件）时，必须由连接器自己过滤。
        exists_states = self.lookup(keys)
        return [index for index, exists in enumerate(exists_states) if not exists]

    def update_kv_event(self, event: list[BlockStored]) -> None:
        # 发送线程只追加事件；锁只保护 extend 这一步，避免与取走操作交错。
        with self.kv_event_lock:
            self.kv_events.extend(event)

    def get_kv_events(self) -> list[BlockStored]:
        # 整批 copy 后清空，保证同一事件不会被重复上报给 scheduler。
        with self.kv_event_lock:
            events = self.kv_events.copy()
            self.kv_events.clear()
        return events

    @staticmethod
    def _skip_null_blocks(req_meta: ReqMeta, group_id: int, cache_role: str = "kv") -> bool:
        # 只有 kv 角色受 null-block 跳过开关影响；state/mamba 组保持原行为。
        if cache_role != "kv":
            return False
        # 该开关按组给出，组号越界或列表为空时一律视为不跳过。
        skip_flags = req_meta.skip_null_blocks_by_group
        return group_id < len(skip_flags) and skip_flags[group_id] if skip_flags else False

    def _prepare_value(
        self,
        start: int,
        end: int,
        block_ids: list[int],
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        block_id: int | None = None,
    ):
        try:
            # 首选带 group/cache_role 的新签名，才能正确处理混合 cache 与 state 组。
            return self.token_database.prepare_value(
                start,
                end,
                block_ids,
                kv_cache_group_id=kv_cache_group_id,
                cache_role=cache_role,
                block_id=block_id,
            )
        except TypeError:
            # 老版本 token_database 不接受扩展参数，退回最基础的三参数签名。
            return self.token_database.prepare_value(start, end, block_ids)

    def _decode_adaptor_prefill_pp(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
    ):
        try:
            # 新签名会把一个逻辑 key 按 Prefill PP 分区展开成多个物理 key。
            return self.token_database.decode_adaptor_prefill_pp(
                keys,
                addrs,
                sizes,
                kv_cache_group_id=kv_cache_group_id,
                cache_role=cache_role,
            )
        except TypeError:
            # 兼容旧实现：不支持 group/cache_role 时退回三参数版本。
            return self.token_database.decode_adaptor_prefill_pp(keys, addrs, sizes)


# 【阅读提示】一次异步 save batch 的 FIFO 栅栏：wait_for_save 把请求与它依次入队，
# 线程按序处理，遇到栅栏即 set done，wait_for_previous_save 据此确认上一批已写完。
class KVCacheStoreBatch:
    """FIFO fence for a batch of asynchronous KV store requests."""

    def __init__(self) -> None:
        # 只有处理到栅栏位置（即前面的请求都已处理完）才 set，等待方据此判断整批结束。
        self.done = threading.Event()


class _WholeBlockKVTransferThread(KVTransferThread):
    """Report startup failure to the whole-block worker waiting on readiness."""

    def _initialize_for_transfer(self) -> bool:
        try:
            return super()._initialize_for_transfer()
        except BaseException as error:
            # 记录失败并照样 set ready_event，否则 worker 会永远阻塞在初始化等待上。
            self._fatal_error = error
            self.ready_event.set()
            return False


# 【阅读提示】整块保存线程：按 group 生成 key、按 store_mask/PCP-TP shard 过滤、
# 跳过 null block 与已存在 key，执行 put 并生成 BlockStored 事件。
# _saved_offsets 是请求级持久水位，成功后推进；失败只记 retry token ids 供下次补齐。
class KVCacheStoreSendingThread(_WholeBlockKVTransferThread):
    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        pcp_rank: int = 0,
        pcp_size: int = 1,
        dcp_size: int = 1,
        put_step: int = 1,
        kv_role: str = "kv_producer",
        ready_event: threading.Event | None = None,
        group_uses_align_state: list[bool] | None = None,
        enable_kv_event: bool = False,
        worker: Any = None,
        sharded_mamba_group_ids: set[int] | None = None,
        host_memory_group_ids: frozenset[int] = frozenset(),
    ):
        super().__init__(
            m_store,
            token_database,
            block_size,
            tp_rank,
            dcp_size,
            ready_event,
            name="KVCacheSendingThread",
        )
        self.host_memory_group_ids = host_memory_group_ids
        # PCP 在 TP 之上再切一层 context 并行；shard 序号由 pcp_rank 与 tp_rank 共同决定。
        self.pcp_rank = pcp_rank
        self.pcp_size = pcp_size
        # put_step>1 时按 KV head 副本轮转分配逻辑块，避免每个 TP rank 都写全量。
        self.put_step = put_step
        self.kv_role = kv_role
        # Request ids can be reused after preemption, so track each queued
        # store generation independently.
        # req_id -> 在途 store_job_id 集合；set 表示同一请求可能有多个代际并存。
        self.stored_requests: dict[str, set[int]] = {}
        # 本地代际 id 从 -1 递减：与 scheduler 下发的非负 id 天然不冲突。
        self._next_local_store_job_id = -1
        # align-state（Mamba）组的槽位会被重新变有效，不能用 save 水位跳过。
        self.group_uses_align_state = group_uses_align_state or []
        # sharded Mamba 组按 head 分片，每个 TP/PCP rank 必须写自己那一份。
        self.sharded_mamba_group_ids = sharded_mamba_group_ids or set()
        # KV 事件开关；关闭时连 token_ids 快照都不复制，省掉 Decode 热路径开销。
        self.enable_kv_event = enable_kv_event
        # completed_events: event_id -> 完成写入的工作者计数，供 scheduler quorum 释放 block。
        self.completed_events_lock = threading.Lock()
        self.completed_events: dict[int, int] = {}
        self.worker = worker
        # Request-local durable high-water marks. They are advanced only after
        # the backend store succeeds, so a failed range is retried on the next
        # Decode boundary instead of being lost when scheduler metadata moves
        # forward. Keeping this on the worker also avoids rescanning the full
        # prefix on every successful Decode save.
        # req_id -> 已成功写入的 token 数（单调递增），失败区间不会被跳过。
        self._saved_offsets: dict[str, int] = {}
        # Token suffix retained only after a failed store. This lets a retry
        # publish correct KV events without copying the full request history on
        # the normal Decode path.
        # req_id -> (起始 token 偏移, 失败区间 token_ids)，仅在需要重发 KV 事件时保留。
        self._retry_token_ids: dict[str, tuple[int, list[int]]] = {}

    def lookup_store_keys(self, keys: list[str], kv_cache_group_id: int = 0) -> list[bool] | None:
        """Return existence in the logical Decode-key domain.

        A Decode consumer may expand one logical block into one key per
        Prefill PP rank. The block is reusable only when every expanded key is
        present; checking only ``@pp_rank:0`` would turn a partial PUT into a
        false hit and permanently skip the missing partitions on retry.
        Return None after logging malformed results; callers must fail the job.
        """
        # 只有 consumer 且有多个 Prefill PP 分区时才需要展开；其他情况退化为普通查询。
        partitions = getattr(self.token_database, "partitions", None)
        if self.kv_role != "kv_consumer" or not keys or partitions is None or len(partitions) <= 1:
            return [bool(value) for value in self.lookup(keys)]

        # 用空 buffer 借用 key 展开能力：PP 适配器只关心 key，不看地址内容。
        empty_buffers: list[list[int]] = [[] for _ in keys]
        expanded_keys, _, _ = self._decode_adaptor_prefill_pp(
            keys,
            empty_buffers,
            empty_buffers,
            kv_cache_group_id=kv_cache_group_id,
        )
        # 展开后条数必须能被逻辑 key 数整除，否则无法把物理 key 归回逻辑块。
        if len(expanded_keys) % len(keys) != 0:
            logger.error(
                "Prefill-PP key adaptor expanded %s logical keys to an invalid count %s", len(keys), len(expanded_keys)
            )
            return None
        # 每个逻辑块对应几个物理 key，就等于本端看到的 Prefill PP 分区数。
        partitions_per_key = len(expanded_keys) // len(keys)
        if partitions_per_key == 0:
            logger.error("Prefill-PP key adaptor returned no store keys")
            return None
        expanded_exists = self.lookup(expanded_keys)
        # 返回条数不符说明后端协议异常；此时无法安全判断命中，交给调用方判失败。
        if len(expanded_exists) != len(expanded_keys):
            logger.error(
                "KV store returned %s lookup results for %s Prefill-PP keys", len(expanded_exists), len(expanded_keys)
            )
            return None
        # 逻辑块可用 ⇔ 它展开出的所有分区 key 都存在，防止半写状态被误判为命中。
        return [
            all(expanded_exists[start : start + partitions_per_key])
            for start in range(0, len(expanded_exists), partitions_per_key)
        ]

    def add_stored_request(self, req_meta: ReqMeta) -> None:
        # 注册新 job 与清旧完成标记必须原子，否则同一 req_id 的完成状态会串代际。
        with self.done_task_lock:
            # scheduler 未分配 store_job_id 时本地补一个负数 id，保证代际仍可区分。
            if req_meta.store_job_id is None:
                req_meta.store_job_id = self._next_local_store_job_id
                self._next_local_store_job_id -= 1
            # 新代际开始后旧的完成标记已失效，先移除再登记。
            self.finished_requests.discard(req_meta.req_id)
            self.stored_requests.setdefault(req_meta.req_id, set()).add(req_meta.store_job_id)

    def add_save_batch(self, requests: list[ReqMeta]) -> KVCacheStoreBatch:
        """Queue requests followed by a fence that completes after the batch."""
        save_batch = KVCacheStoreBatch()
        # The lock makes registration, queue publication, and the transition
        # to a fatal state mutually exclusive. A failed consumer therefore
        # either drains this complete batch or rejects it before registration.
        # 登记、入队与 fatal 迁移互斥：消费者要么完整 drain 本批，要么整批拒绝。
        with self._request_submit_lock:
            # 已停止：直接放行栅栏，避免 wait_for_previous_save 永久阻塞。
            if self._stopping.is_set():
                save_batch.done.set()
                return save_batch
            if self._fatal_error is not None:
                logger.error("Reject KV save batch to failed thread %s: %s", self.name, self._fatal_error)
                # No source KV is read, but completion must release Scheduler pins.
                # Reject without registering jobs, advancing offsets, or emitting BlockStored.
                # 未真正写池，但必须计数完成：scheduler 靠它释放被 pin 的 block。
                with self.completed_events_lock:
                    for request in requests:
                        if request.event_id is not None:
                            self.completed_events[request.event_id] = self.completed_events.get(request.event_id, 0) + 1
                save_batch.done.set()
                return save_batch
            # 先登记全部请求，确保消费者看到请求时 stored_requests 已就绪。
            for request in requests:
                self.add_stored_request(request)
            # 请求在前、栅栏在后：FIFO 保证栅栏被处理时本批请求都已处理完。
            for request in requests:
                self.request_queue.put(request)
            self.request_queue.put(save_batch)
        return save_batch

    def is_live_store_job(self, req_meta: ReqMeta) -> bool:
        # 判断这个代际是否仍在册：被抢占或已完成的 job 不应再推进任何状态。
        with self.done_task_lock:
            return req_meta.store_job_id in self.stored_requests.get(req_meta.req_id, ())

    def is_stored_request(self, req_id: str) -> bool:
        # 只要该 req_id 还有任一在途代际，就认为它处于保存中。
        with self.done_task_lock:
            return bool(self.stored_requests.get(req_id))

    def get_stored_request_count(self, req_id: str) -> int | None:
        # None 表示从未登记过该请求；0 不会出现（空集合会被 del）。
        with self.done_task_lock:
            jobs = self.stored_requests.get(req_id)
            return None if jobs is None else len(jobs)

    def get_stored_requests_snapshot(self) -> dict[str, int]:
        # 只读快照：外部统计不应持有内部集合引用。
        with self.done_task_lock:
            return {req_id: len(jobs) for req_id, jobs in self.stored_requests.items()}

    def finish_store_job(self, req_meta: ReqMeta) -> int | None:
        # 只有 job 仍在册才注销；返回剩余在途数，0 表示该 req_id 已彻底结束。
        with self.done_task_lock:
            jobs = self.stored_requests.get(req_meta.req_id)
            if jobs is None or req_meta.store_job_id not in jobs:
                return None
            jobs.remove(req_meta.store_job_id)
            remaining = len(jobs)
            if remaining == 0:
                del self.stored_requests[req_meta.req_id]
            return remaining

    def delete_finished_stored_request(self, req_id: str):
        # 请求被抢占/结束后强制清账，丢弃它残留的所有在途代际。
        with self.done_task_lock:
            self.stored_requests.pop(req_id, None)

    def get_saved_offset(self, req_id: str) -> int:
        # 未记录过水位视为 0：Decode-only 模式首次保存要检查完整前缀是否缺失。
        with self.done_task_lock:
            return self._saved_offsets.get(req_id, 0)

    def record_saved_offset(self, req_meta: ReqMeta, token_len: int) -> None:
        # 只有 job 仍有效才推进；取 max 防止乱序完成让水位回退。
        with self.done_task_lock:
            if req_meta.store_job_id in self.stored_requests.get(req_meta.req_id, ()):
                self._saved_offsets[req_meta.req_id] = max(self._saved_offsets.get(req_meta.req_id, 0), token_len)

    def reset_saved_request(self, req_id: str) -> None:
        # req_id 复用时必须同时清掉水位与重试 token，否则会把上一代进度带过来。
        with self.done_task_lock:
            self._saved_offsets.pop(req_id, None)
            self._retry_token_ids.pop(req_id, None)

    def get_event_token_ids(self, req_meta: ReqMeta, start: int, end: int) -> list[int] | None:
        # 元数据未携带 token_ids 时返回 None，表示“无从得知”而非“该区间为空”。
        if req_meta.token_ids is None:
            return None
        token_ids_start = req_meta.save_start_token
        token_ids = req_meta.token_ids
        with self.done_task_lock:
            # job 已失效时返回空列表，避免用旧代际的 token 生成事件。
            if req_meta.store_job_id not in self.stored_requests.get(req_meta.req_id, ()):
                return []
            # 若存在失败重试缓存且与本次首尾相接，把它拼到前面组成连续窗口。
            retry = self._retry_token_ids.get(req_meta.req_id)
            if retry is not None:
                retry_start, retry_ids = retry
                if retry_start + len(retry_ids) == token_ids_start:
                    token_ids_start = retry_start
                    token_ids = retry_ids + token_ids
        token_ids_end = token_ids_start + len(token_ids)
        # 请求区间必须完整落在已知窗口内，否则无法给出正确 token_ids。
        if start < token_ids_start or end > token_ids_end:
            return []
        # 用绝对偏移减去窗口起点，切出 [start,end) 对应的那一段。
        return token_ids[start - token_ids_start : end - token_ids_start]

    def _remember_retry_token_ids(self, req_meta: ReqMeta) -> None:
        # 未开启 KV 事件或没有 token_ids 时无需保留，失败重试也不发事件。
        if not self.enable_kv_event or req_meta.token_ids is None:
            return
        token_ids_start = req_meta.save_start_token
        token_ids = req_meta.token_ids.copy()
        with self.done_task_lock:
            # job 失效后不再维护重试窗口，避免替已放弃的请求占内存。
            if req_meta.store_job_id not in self.stored_requests.get(req_meta.req_id, ()):
                return
            # 与上次失败区间首尾相接才拼接，否则直接用本次窗口覆盖。
            retry = self._retry_token_ids.get(req_meta.req_id)
            if retry is not None:
                retry_start, retry_ids = retry
                if retry_start + len(retry_ids) == token_ids_start:
                    token_ids_start = retry_start
                    token_ids = retry_ids + token_ids
            self._retry_token_ids[req_meta.req_id] = (token_ids_start, token_ids)

    def _clear_retry_token_ids(self, req_meta: ReqMeta) -> None:
        # 保存成功后清空重试窗口，下一段从干净状态重新累积。
        with self.done_task_lock:
            if req_meta.store_job_id in self.stored_requests.get(req_meta.req_id, ()):
                self._retry_token_ids.pop(req_meta.req_id, None)

    def get_completed_events(self):
        # 空时返回 None（而不是空 dict），调用方据此跳过不必要的 RPC。
        with self.completed_events_lock:
            if not self.completed_events:
                return None
            completed_events = self.completed_events.copy()
            self.completed_events.clear()
        return completed_events

    def _handle_request_exception(self, request_data: Any):
        # 统一的失败收尾：ReqMeta 注销代际并计一次完成；栅栏则直接放行。
        def finish_failed_request(failed_request: Any) -> None:
            if isinstance(failed_request, ReqMeta):
                # 剩余为 0 表示这是该 req_id 最后一个在途代际，可以上报“已结束”。
                remaining = self.finish_store_job(failed_request)
                if remaining == 0:
                    self.set_finished_request(failed_request.req_id)
                # 无论成功失败都要为 event 计数一次，否则 scheduler quorum 永远等不齐。
                if remaining is not None and failed_request.event_id is not None:
                    with self.completed_events_lock:
                        self.completed_events[failed_request.event_id] = (
                            self.completed_events.get(failed_request.event_id, 0) + 1
                        )
            elif isinstance(failed_request, KVCacheStoreBatch):
                # Complete the batch fence even after a fatal dispatch error.
                # Request fences observe _fatal_error before allowing block reuse.
                # 栅栏必须放行；等待方会先检查 _fatal_error，再决定是否复用 block。
                failed_request.done.set()

        # run() holds _request_submit_lock, and this thread is the only consumer.
        # unfinished_tasks counts queued items plus the current item if unacknowledged.
        # Equal counts mean the current item was already acknowledged; do not repeat it.
        # qsize 只是队列快照；差值用于判断“当前项是否尚未 task_done”。
        queued_request_count = self.request_queue.qsize()
        current_needs_ack = self.request_queue.unfinished_tasks > queued_request_count
        # 先处理当前项：它可能已在 _handle_request 的 finally 里 ack 过，避免重复计数。
        if request_data is not None:
            finish_failed_request(request_data)
            if current_needs_ack:
                self.request_queue.task_done()
        # Acknowledge each dequeued item exactly once, including batch fences.
        # 再 drain 队列剩余项：每一项都要补完簿记并恰好 ack 一次，防止 unfinished_tasks 泄漏。
        for _ in range(queued_request_count):
            try:
                queued_request = self.request_queue.get_nowait()
            except queue.Empty:
                # qsize 与实际可取的条数可能短暂不一致，取空即止。
                break
            finish_failed_request(queued_request)
            self.request_queue.task_done()

    def _handle_request(self, req_meta: ReqMeta | KVCacheStoreBatch):
        # 栅栏对象无需访问后端：放行等待方并确认出队即可。
        if isinstance(req_meta, KVCacheStoreBatch):
            req_meta.done.set()
            self.request_queue.task_done()
            return

        # tp_mismatch：peer 与本端 TP 布局不同，交给 worker 做跨 rank 的 strided 存取。
        if self.worker is not None and getattr(self.worker, "tp_mismatch", False):
            req_id = req_meta.req_id
            # 只有仍在册的代际才允许推进水位/完成状态。
            tracked_request = self.is_live_store_job(req_meta)
            try:
                # worker 返回 True 才算真正写成功；None/False 都按“结果未知”处理。
                succeeded = self.worker._store_kv_tp_mismatch(req_meta)
                if tracked_request:
                    if succeeded is True:
                        self.record_saved_offset(req_meta, req_meta.token_len_chunk)
                        self._clear_retry_token_ids(req_meta)
                    else:
                        # 失败保留 token 窗口，下次重试时才能补发正确的 KV 事件。
                        self._remember_retry_token_ids(req_meta)
            except Exception:
                # 异常等同于失败：保留重试窗口并记录完整堆栈。
                self._remember_retry_token_ids(req_meta)
                logger.exception("Failed to store KV cache for TP-mismatch request %s", req_id)
            finally:
                # 无论走哪条分支都要注销代际、必要时上报完成，并释放队列计数。
                remaining = self.finish_store_job(req_meta) if tracked_request else None
                if tracked_request and remaining == 0:
                    self.set_finished_request(req_id)
                if req_meta.event_id is not None:
                    with self.completed_events_lock:
                        # 每个 worker 对同一 event 只贡献 1，跨 worker 的累加在 aggregate 完成。
                        self.completed_events[req_meta.event_id] = 1
                self.request_queue.task_done()
            return

        req_id = req_meta.req_id
        tracked_request = False
        try:
            # 已被抢占/清理的 job 直接跳过，不再读写任何状态。
            tracked_request = self.is_live_store_job(req_meta)
            if not tracked_request:
                return
            # Only explicit success may advance the saved offset; failures return False.
            # 只有显式 True 才推进水位，None/False 都视为未完成，留给下个边界重试。
            succeeded = self._handle_stored_request(req_meta)
            if succeeded is True:
                self.record_saved_offset(req_meta, req_meta.token_len_chunk)
                self._clear_retry_token_ids(req_meta)
            else:
                self._remember_retry_token_ids(req_meta)
        except Exception:
            # 异常不向上抛给 run()：本请求失败但线程继续服务后续请求。
            self._remember_retry_token_ids(req_meta)
            logger.exception("Failed to store KV cache for request %s", req_id)
        finally:
            # 注销代际并上报完成，保证 scheduler 侧不会因个别请求失败而一直等待。
            remaining = self.finish_store_job(req_meta) if tracked_request else None
            if tracked_request and remaining == 0:
                self.set_finished_request(req_id)
            if req_meta.event_id is not None:
                with self.completed_events_lock:
                    self.completed_events[req_meta.event_id] = 1
            self.request_queue.task_done()

    def _store_boundary_puts(self, req_meta: ReqMeta) -> bool:
        """Store complete pages/checkpoints under their exact boundary keys."""
        current_event = req_meta.current_event
        # A boundary value is a complete physical page/checkpoint, keyed by
        # its logical hash boundary. Never slice a head-major page by bytes.
        # 边界值必须是整页快照：先等本 step 的计算事件，再取整页地址。
        if current_event is not None:
            current_event.synchronize()
        boundary_values = {}
        assert req_meta.boundary_puts is not None
        for group, block, boundary in req_meta.boundary_puts:
            # 边界必须是 hash 粒度的正整数倍，否则无法定位到已提交的 hash 下标。
            if block <= 0 or boundary <= 0 or boundary % self.token_database.hash_block_size:
                raise ValueError("Invalid Core boundary-state handoff")
            # boundary 是 token 数；除以 hash 粒度再减 1 得到 block_hashes 下标。
            index = boundary // self.token_database.hash_block_size - 1
            if index >= len(req_meta.block_hashes):
                raise ValueError("Boundary state has no committed hash")
            # key 用逻辑 hash 边界，value 却是整页字节：两者粒度刻意不同。
            key = self.token_database._get_key_prefix(group) + block_hash_to_str(req_meta.block_hashes[index])
            page = self._get_block_size(group)
            # 取该物理 block 的整页描述符，不做任何字节裁剪。
            addrs, sizes, _ = self._prepare_value(0, page, [], kv_cache_group_id=group, block_id=block)
            if not addrs or len(addrs) != len(sizes):
                raise ValueError("Boundary state has no transferable buffers")
            # 同一 key 重复出现时后者覆盖前者：内容相同，无需重复写。
            boundary_values[key] = (addrs, sizes)
        keys = list(boundary_values)
        missing_indices = self._get_missing_indices(keys)
        # 全部已存在：视为成功，省掉一次全量 put。
        if not missing_indices:
            return True
        # 只对缺失 key 提交 put，三个平行列表按同一顺序裁剪。
        keys = [keys[index] for index in missing_indices]
        adds = [boundary_values[key][0] for key in keys]
        sizes = [boundary_values[key][1] for key in keys]
        result = self.m_store.put(keys, adds, sizes)
        # 批量返回时要逐条确认；任意一条失败都整体判失败，交由上层重试。
        if isinstance(result, list):
            if len(result) != len(keys) or not all(result):
                return False
        elif result is False:
            return False
        return True

    def _build_cpu_stored_events(
        self,
        req_meta: ReqMeta,
        group_id: int,
        token_len: int,
        stored_ranges: list[tuple[int, int]],
    ) -> list[BlockStored]:
        """Build one event per complete grain covered by these stored ranges.

        A grain is included only when one range covers it fully, so a TP shard
        cannot advertise another worker's unfinished blocks. Parent hashes stay
        on the global chain. ``block_size`` is this group's store grain, the
        same span as ``token_ids``. ``group_idx`` selects the replication
        factor the scheduler uses to wait for the other writers of this block.
        """
        group_block_size = self._get_block_size(group_id)
        # 不足一个存储粒度不可能形成完整块，直接不发布任何事件。
        if group_block_size <= 0 or token_len < group_block_size:
            return []
        # 组粒度可能粗于 hash 粒度，get_block_hashes 会按倍数懒合并成组级 hash。
        hash_block_size = getattr(self.token_database, "hash_block_size", group_block_size)
        try:
            grouped_hashes = get_block_hashes(
                req_meta.block_hashes,
                group_block_size,
                hash_block_size,
            )
        except AssertionError:
            # 粒度不整除说明配置不一致；宁可少发事件，也不能发出错误的 hash。
            return []
        # 事件里的 hash 必须是可序列化形式（hex str 或 bytes）。
        all_hashes = [maybe_convert_block_hash(block_hash) for block_hash in grouped_hashes]
        # 用“已提交 hash 数”和“实际 token 数”的较小值设上限，避免索引不到父 hash。
        num_blocks = min(token_len // group_block_size, len(all_hashes))
        # 只有被某一 stored_range 完整覆盖的块才算本轮成功，避免为别的分片背书。
        stored_blocks = {
            block_idx
            for start, end in stored_ranges
            for block_idx in range(
                max(0, (start + group_block_size - 1) // group_block_size),
                min(end // group_block_size, num_blocks),
            )
        }
        stored_events: list[BlockStored] = []
        for block_idx in sorted(stored_blocks):
            start = block_idx * group_block_size
            end = start + group_block_size
            stored_event = BlockStored(
                block_hashes=[all_hashes[block_idx]],
                # parent 取全局链上前一个 hash，保证跨进程拼接时链不断裂。
                parent_block_hash=all_hashes[block_idx - 1] if block_idx > 0 else None,
                # token_ids 只截取本块区间；None 表示元数据未携带 token 快照。
                token_ids=self.get_event_token_ids(req_meta, start, end),
                # block_size 是组的存储粒度，与 token_ids 的跨度一致。
                block_size=group_block_size,
                lora_id=None,
                medium="cpu",
                lora_name=None,
                # group_idx 让 scheduler 按复制因子等待该块的其他写入者。
                group_idx=group_id,
            )
            stored_events.append(stored_event)
            logger.debug("Built kv cache event '%s'", stored_event)
        return stored_events

    def _record_cpu_store_events(
        self,
        req_meta: ReqMeta,
        group_id: int,
        token_len: int,
        stored_ranges: list[tuple[int, int]],
    ) -> None:
        """Queue events for the complete grains in these stored ranges."""
        # 未开启 KV 事件或没有成功区间时直接返回，避免无谓构造 BlockStored。
        if not self.enable_kv_event or not stored_ranges:
            return
        stored_events = self._build_cpu_stored_events(
            req_meta,
            group_id,
            token_len,
            stored_ranges,
        )
        # 构造结果可能为空（如粒度不整除），只在非空时才追加到事件队列。
        if stored_events:
            self.update_kv_event(stored_events)

    def _tp_replicas(self, group_id: int) -> int:
        """Number of TP replicas used to distribute this group's block writes.

        ``put_step`` splits blocks across KV-head replicas. DCP and align-state
        Mamba groups keep every TP rank on the same blocks. KVPP forces
        ``put_step`` to 1, so each worker keeps the same logical blocks.
        """
        # align-state 组的状态不是按 head 复制的，分片写会让状态不完整。
        align_state_group = group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]
        # DCP>1 时各 rank 已经按 context 切分，不能再按 head 轮转，否则块会被漏写。
        if self.dcp_size > 1 or align_state_group:
            return 1
        return self.put_step

    # 【阅读提示】保存单条请求的核心：先处理 boundary_puts，再逐 group 生成
    # 待存 key（受 store_mask、saved offset、null block、分片规则约束），
    # 过滤已存在 key 后批量 put；部分失败只对完整存成功的逻辑块发事件并返回 False。
    def _handle_stored_request(self, req_meta: ReqMeta) -> bool:
        """Store missing KV chunks; log validation/PUT failures and return False."""
        # 调度已判定不可保存（如被抢占）时直接失败，避免写入已失效的 KV。
        if req_meta.can_save is False:
            return False
        token_len = req_meta.token_len_chunk
        req_id = req_meta.req_id
        current_event = req_meta.current_event
        # boundary 快照优先落盘：失败则整条请求判失败，避免发布不完整的前缀证明。
        if req_meta.boundary_puts and not self._store_boundary_puts(req_meta):
            return False
        try:
            # store_mask 按对齐后的 token 长度给出每组可达块；未对齐时降级为不过滤。
            store_masks = self.token_database.store_mask(token_len, req_meta.num_prompt_tokens)
        except AssertionError as exc:
            logger.debug("Skip AscendStore store mask for unaligned request %s: %s", req_id, exc)
            store_masks = None
        load_spec = req_meta.load_spec
        # 池中已命中的区间无需回写：skip_start 是 vLLM 已缓存长度，skip_end 是池命中长度。
        skip_start = load_spec.vllm_cached_tokens if load_spec is not None else 0
        skip_end = (
            (
                load_spec.kvpool_store_skip_tokens
                if load_spec.kvpool_store_skip_tokens is not None
                else load_spec.kvpool_cached_tokens
            )
            if load_spec is not None
            else 0
        )
        # worker 侧持久水位，可能落后于 ReqMeta.save_start_token，用于补齐缺失祖先。
        save_start_token = self.get_saved_offset(req_id)

        def should_skip(start: int, end: int, group_save_start: int) -> bool:
            # This is the worker's durable high-water mark and intentionally
            # may lag ReqMeta.save_start_token. In Decode-only mode the first
            # job therefore checks the complete prefix and can restore missing
            # ancestors of the new Decode block. After a successful store it
            # advances, avoiding a full-prefix lookup on later boundaries.
            # 已在水位以下的块无需再查；这是“跳过”的主判据。
            if end <= group_save_start:
                return True
            # 落在池命中区间内的块同样跳过，避免把刚读到的内容再写一遍。
            return skip_end > skip_start and start >= skip_start and end <= skip_end

        # 只投影到本进程真正注册过 buffer 的组，避免索引越界。
        group_ids = self.token_database.project_group_ids(req_meta.kv_cache_group_ids or [0])
        for group_id in group_ids:
            group_block_size = self._get_block_size(group_id)

            # 该组 mask 为空（全 False）表示整组不可达，直接跳过。
            group_store_mask = (
                store_masks[group_id] if store_masks is not None and group_id < len(store_masks) else None
            )
            if group_store_mask is not None and not group_store_mask:
                continue

            # 四个平行列表按 chunk 顺序累积 start/end/key/block_id，后面同步裁剪。
            starts: list[int] = []
            ends: list[int] = []
            keys: list[str] = []
            key_block_ids: list[int] = []
            block_ids = req_meta.block_ids_by_group[group_id]
            skip_null_blocks = self._skip_null_blocks(req_meta, group_id)
            align_state_group = group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]
            # Align-state slots below the saved extent can become valid later.
            # align-state 组的旧槽位可能重新变有效，因此从 0 开始扫描而不是从水位开始。
            save_start = 0 if align_state_group else save_start_token

            def chunk_filter(
                start: int,
                group_block_size=group_block_size,
                save_start=save_start,
            ) -> bool:
                # 把“水位 + 命中区间”的跳过规则包装成 chunk 级谓词。
                return not should_skip(start, start + group_block_size, save_start)

            tp_replicas = self._tp_replicas(group_id)
            # PCP=2, TP=4, KV heads=2, tp_replicas=2:
            # PCP  TP (KV 0 / KV 1)  shard_rank  filtered candidates
            #  0        0 / 2            0      0, 4, ...
            #  0        1 / 3            1      1, 5, ...
            #  1        0 / 2            2      2, 6, ...
            #  1        1 / 3            3      3, 7, ...
            # shard_rank 在 PCP×TP 两维上展开，各 rank 写互不重叠的块。
            if group_id in self.sharded_mamba_group_ids:
                # Each TP/PCP rank saves its own head shard for every candidate checkpoint.
                # Mamba head 分片：每个 rank 都必须保存候选 checkpoint 的全部块，不做轮转。
                shard_rank, shard_size = 0, 1
            else:
                # 普通 KV：PCP 提供高位、TP 在 tp_replicas 内提供低位，构成全局分片序号。
                shard_rank = self.pcp_rank * tp_replicas + self.tp_rank % tp_replicas
                shard_size = self.pcp_size * tp_replicas
            iterator = self.token_database.process_token_key_strings_with_block_ids(
                token_len,
                req_meta.block_hashes,
                block_ids,
                kv_cache_group_id=group_id,
                skip_null_blocks=skip_null_blocks,
                chunk_filter=chunk_filter,
                shard_rank=shard_rank,
                shard_size=shard_size,
                chunk_mask=group_store_mask,
            )
            for start, end, key, _block_hash, block_id in iterator:
                # SWA may have freed an older block before this asynchronous
                # save runs. Its slot is then the null block (id 0), whose
                # address must never be published under the old key.
                # null block 的地址没有意义，写到旧 key 下会污染池。
                if block_id <= 0:
                    continue
                starts.append(start)
                ends.append(end)
                keys.append(key)
                key_block_ids.append(block_id)

            # 该组没有候选块：继续下一组。
            if not keys:
                continue
            partitions = getattr(self.token_database, "partitions", None)
            if self.kv_role == "kv_consumer" and partitions is not None and len(partitions) > 1:
                # Decode consumers split one logical block across Prefill PP
                # ranks. A partial prior PUT must be retried, so require every
                # partition key to exist before skipping the logical block.
                # 所有 PP 分区都存在才算命中，否则半写块会被永久跳过。
                exists_states = self.lookup_store_keys(keys, kv_cache_group_id=group_id)
                if exists_states is None:
                    # 查询结果格式异常时无法安全判断，整体判失败交由上层重试。
                    return False
                missing_indices = [index for index, exists in enumerate(exists_states) if not exists]
            else:
                # 需要精确事件时强制 exists 过滤；否则交给后端 put 自行去重。
                missing_indices = self._get_missing_indices(keys, require_exists_check=self.enable_kv_event)
            # 整组都已存在：不 put、不发事件，直接看下一组。
            if not missing_indices:
                continue
            # 四个平行列表必须按同一组下标裁剪，保持 key 与地址/block 的一一对应。
            starts = [starts[index] for index in missing_indices]
            ends = [ends[index] for index in missing_indices]
            keys = [keys[index] for index in missing_indices]
            key_block_ids = [key_block_ids[index] for index in missing_indices]

            logger.debug(
                "Storing KV cache for %d out of %d blocks for request %s in group %d",
                len(keys),
                token_len // group_block_size,
                req_id,
                group_id,
            )
            addrs = []
            sizes = []
            logger.debug(
                "KV pool put request=%s group=%d token_len=%d keys=%d sample_keys=%s",
                req_id,
                group_id,
                token_len,
                len(keys),
                keys[:3],
            )
            # stored_ranges 只记录真正拿到地址、即将提交 put 的区间，用于事后发事件。
            stored_ranges: list[tuple[int, int]] = []
            prepared_keys: list[str] = []
            prepared_addrs: list[list[int]] = []
            prepared_sizes: list[list[int]] = []
            for index, start in enumerate(starts):
                # 用 chunk 自身的 block_id 取地址，避免 start 反推出的块号与分片不一致。
                addr, size, _ = self._prepare_value(
                    start,
                    ends[index],
                    block_ids,
                    kv_cache_group_id=group_id,
                    block_id=key_block_ids[index],
                )
                if not addr or not size:
                    # 本 rank 不持有这段数据（地址为空）在分片模式下是正常情况，跳过即可。
                    pp_rank = (
                        self.token_database.metadata[group_id].pp_rank
                        if group_id < len(self.token_database.metadata)
                        else "unknown"
                    )
                    logger.warning(
                        "Skipping KV pool key without local descriptors: request=%s group=%d pp_rank=%s key=%s",
                        req_id,
                        group_id,
                        pp_rank,
                        keys[index],
                    )
                    continue
                stored_ranges.append((start, ends[index]))
                prepared_keys.append(keys[index])
                prepared_addrs.append(addr)
                prepared_sizes.append(size)

            # 用“有地址的条目”替换候选列表，后续 put 与事件都以它为准。
            keys = prepared_keys
            addrs = prepared_addrs
            sizes = prepared_sizes
            if not keys:
                continue

            logical_key_count = len(keys)
            if self.kv_role == "kv_consumer":
                # Decode 侧把每个逻辑块展开成每个 Prefill PP rank 一个物理 key。
                keys, addrs, sizes = self._decode_adaptor_prefill_pp(
                    keys,
                    addrs,
                    sizes,
                    kv_cache_group_id=group_id,
                )
            # 展开后必须是逻辑 key 数的整数倍，否则无法把物理结果映射回逻辑块。
            if not keys or len(keys) % logical_key_count != 0:
                logger.error(
                    "Invalid PP key expansion for request %s: logical=%d physical=%d",
                    req_id,
                    logical_key_count,
                    len(keys),
                )
                return False
            if current_event is not None:
                # 首次真正 put 前等本 step 计算完成；之后同请求的各组共享这一次同步。
                current_event.synchronize()
                # This request's readiness event covers all subsequent group PUTs.
                current_event = None
            put_result: bool | list[bool] | None
            if self.host_memory_group_ids:
                # 逐组选择 HOST/DEVICE 介质；None 表示后端没返回批量状态，按失败处理。
                memory_location = (
                    MemoryLocation.HOST if group_id in self.host_memory_group_ids else MemoryLocation.DEVICE
                )
                put_result = self.m_store.put(keys, addrs, sizes, memory_location=memory_location)
                if put_result is None:
                    logger.error("KV store returned no bulk PUT status for request %s", req_id)
                    return False
            else:
                put_result = self.m_store.put(keys, addrs, sizes)
            if isinstance(put_result, list):
                # 返回条数不符属于协议错误，直接失败而不是猜测映射关系。
                if len(put_result) != len(keys):
                    logger.error("KV store backend returned %s results for %s keys", len(put_result), len(keys))
                    return False
                if not all(put_result):
                    # PP expansion keeps each logical key's physical keys
                    # contiguous. Publish only fully stored logical blocks.
                    # 物理 key 按逻辑块连续排列，整段成功才为这个逻辑块发事件。
                    physical_keys_per_logical = len(put_result) // logical_key_count
                    successful_ranges = [
                        stored_range
                        for index, stored_range in enumerate(stored_ranges)
                        if all(put_result[index * physical_keys_per_logical : (index + 1) * physical_keys_per_logical])
                    ]
                    self._record_cpu_store_events(req_meta, group_id, token_len, successful_ranges)
                    logger.error("KV store backend partially failed to put request %s", req_id)
                    return False
            elif put_result is False:
                logger.error("KV store backend failed to put request %s", req_id)
                return False
            # 整组全部成功：所有候选区间都可以发布 BlockStored 事件。
            self._record_cpu_store_events(req_meta, group_id, token_len, stored_ranges)
        return True


# 【阅读提示】整块加载线程：把 ReqMeta 展开为 key/addr/size，
# tp_mismatch 时交给 worker 的 strided 读取；普通路径按 load_mask 与尾部边界过滤，
# 批量 get 后把失败 block 记入 invalid 集合，并 set_finished_request 通知 scheduler。
class KVCacheStoreRecvingThread(_WholeBlockKVTransferThread):
    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        dcp_size: int = 1,
        ready_event: threading.Event | None = None,
        invalid_block_ids: set[int] | None = None,
        invalid_block_ids_lock: threading.Lock | None = None,
        worker: Any = None,
        record_operation: Callable[[str, float, int], None] | None = None,
        host_memory_group_ids: frozenset[int] = frozenset(),
    ):
        super().__init__(
            m_store,
            token_database,
            block_size,
            tp_rank,
            dcp_size,
            ready_event,
            name="KVCacheStoreRecvingThread",
        )
        self.host_memory_group_ids = host_memory_group_ids
        # invalid block 集合与外部共享；锁也由外部注入，保证多个视图用的是同一把锁。
        self._invalid_block_ids = invalid_block_ids if invalid_block_ids is not None else set()
        self._invalid_block_ids_lock = invalid_block_ids_lock or threading.Lock()
        self.worker = worker
        # 性能回调可选；为 None 时热路径完全跳过计时，避免额外的 perf_counter 开销。
        self._record_operation_cb = record_operation

    def _handle_request_exception(self, request_data: ReqMeta) -> None:
        # run() holds the submission lock, and _handle_request already
        # acknowledged the current item in its finally block.
        # 当前项已在 _handle_request 的 finally 里 ack 过，这里只需收集队列剩余项。
        failed = [request_data]
        while True:
            try:
                queued = self.request_queue.get_nowait()
            except queue.Empty:
                break
            # None 是停止哨兵而非请求，不登记为失败。
            if queued is not None:
                failed.append(queued)
            self.request_queue.task_done()
        # 统一置为“已完成且失败”，避免 scheduler 侧一直等待这些加载请求。
        self._finish_failed_receives(failed)

    def _reject_failed_submission(self, request_data: ReqMeta) -> None:
        super()._reject_failed_submission(request_data)
        # fatal 之后被拒绝的加载也要回一个结束状态，否则请求会永远停在 loading。
        self._finish_failed_receives([request_data])

    def _finish_failed_receives(self, requests: list[ReqMeta]) -> None:
        logger.error("KV pool receive failed for requests=%s", [request.req_id for request in requests])
        # 加载失败的 KV 不可信：禁止后续 save，并置位降级开关。
        for request in requests:
            request.can_save = False
        self.save_disabled.set()
        self._invalidate_failed_request_blocks(requests)
        # Publish failure and receive completion together for scheduler polling.
        # 失败与完成在同一把锁内发布，轮询方不会看到“已完成但无失败”的中间态。
        with self.done_task_lock:
            # 多 group 请求只能整体上报失败；单 group 走 block 级 invalid 集合。
            self.failed_requests.update(request.req_id for request in requests if len(request.block_ids_by_group) > 1)
            self.finished_requests.update(request.req_id for request in requests)

    def get_and_clear_receive_results(
        self, loading_req_ids: set[str], preempted_req_ids: set[str]
    ) -> tuple[set[str], set[str]]:
        """Consume each completed receive with its failure status under the same lock."""
        # 抢占清理与结果消费必须原子：被抢占请求的旧结果既不算成功也不算失败。
        with self.done_task_lock:
            # 先剔除已抢占的 id，防止它们污染新一轮加载的统计。
            self.finished_requests.difference_update(preempted_req_ids)
            self.failed_requests.difference_update(preempted_req_ids)
            # 只返回仍在 loading 中的完成项；failed 取其与 finished 的交集。
            finished = self.finished_requests & loading_req_ids
            failed = self.failed_requests & finished
            # 边读边清，保证同一结果不会被下一个调度步重复消费。
            self.finished_requests.difference_update(finished)
            self.failed_requests.difference_update(failed)
        return finished, failed

    # 【阅读提示】加载单条请求：按 group 展开 key 并绑定目标地址，
    # 以 tp_rank 旋转起点分摊并发；混合请求/严格后端要求整体成功，
    # 否则只登记失败 block。无论成功失败都在 finally 里 task_done。
    def _handle_request(self, req_meta: ReqMeta):
        try:
            load_spec = req_meta.load_spec
            req_id = req_meta.req_id
            # 没有 load spec 说明元数据不完整；直接标记完成，防止请求卡在 loading。
            if load_spec is None:
                logger.error("KV pool async recv request %s has no load spec; skip load.", req_id)
                self.set_finished_request(req_id)
                return

            token_len = load_spec.token_len
            if self.worker is not None and getattr(self.worker, "tp_mismatch", False):
                # tp_mismatch：vLLM 命中长度先向下对齐到块，再交给 worker 做跨 rank 读取。
                group_block_size = self._get_block_size(0)
                mask_num = load_spec.vllm_cached_tokens // group_block_size * group_block_size
                loaded = self.worker._load_kv_tp_mismatch(
                    req_meta.block_hashes,
                    req_meta.block_ids_by_group[0],
                    token_len,
                    mask_num,
                )
                # 只有显式 False 才算失败；None/True 均按成功处理（vLLM 既有语义）。
                if loaded is False:
                    self._finish_failed_receives([req_meta])
                else:
                    self.set_finished_request(req_id)
                return

            # 四个平行列表按 key 维度累积，最后一次性提交给后端做批量 get。
            addr_list = []
            size_list = []
            key_list = []
            block_id_list: list[int] = []
            # 只有需要区分 HOST/DEVICE 时才建介质列表；否则保持 None 走无介质快路径。
            memory_locations: list[MemoryLocation] | None = [] if self.host_memory_group_ids else None
            group_ids = self.token_database.project_group_ids(req_meta.kv_cache_group_ids or [0])
            # load_mask 逐组给出允许读取的块；tail_boundaries 指定组尾页应对齐的 hash 边界。
            load_masks = self.token_database.load_mask(req_meta.block_hashes, token_len)
            tail_boundaries = {boundary.group_id: boundary.num_tokens for boundary in load_spec.tail_key_boundaries}
            for group_id in group_ids:
                block_ids = req_meta.block_ids_by_group[group_id]
                group_block_size = self._get_block_size(group_id)
                # vLLM 已缓存长度向下对齐后作为读取起点下限，避免重读未命中部分。
                mask_num = load_spec.vllm_cached_tokens // group_block_size * group_block_size

                def chunk_filter(start: int, group_id=group_id) -> bool:
                    # 块级掩码：start 所在块是否允许读（稀疏保留/边界限制）。
                    return self.token_database.mask_allows_chunk(load_masks, group_id, start)

                token_iter = self.token_database.process_token_key_strings_with_block_ids(
                    token_len,
                    req_meta.block_hashes,
                    block_ids,
                    mask_num,
                    kv_cache_group_id=group_id,
                    skip_null_blocks=self._skip_null_blocks(req_meta, group_id),
                    chunk_filter=chunk_filter,
                    tail_key_boundary=tail_boundaries.get(group_id),
                )
                for start, end, key, _block_hash, block_id in token_iter:
                    # 解析本地目标地址；未显式传入 block_id 时由 _prepare_value 回填。
                    addr, size, block_id = self._prepare_value(
                        start,
                        end,
                        block_ids,
                        kv_cache_group_id=group_id,
                        block_id=block_id,
                    )
                    key_list.append(key)
                    addr_list.append(addr)
                    size_list.append(size)
                    block_id_list.append(block_id)
                    # 介质列表与 key 同序追加，后面才能按 key 分桶下发。
                    if memory_locations is not None:
                        memory_locations.append(
                            MemoryLocation.HOST if group_id in self.host_memory_group_ids else MemoryLocation.DEVICE
                        )
            # 掩码过滤后没有可读块：视为本次加载完成（不是失败）。
            if not key_list:
                self.set_finished_request(req_id)
                return
            # With explicit memory locations, rotate keys within each group and restore input order.
            # Otherwise rotate the whole batch together with its block IDs.
            # 无介质列表时整体轮转，四个列表必须同步旋转才能保持配对。
            rotation = self.tp_rank % len(key_list)
            if memory_locations is None and rotation:
                key_list = key_list[rotation:] + key_list[:rotation]
                addr_list = addr_list[rotation:] + addr_list[:rotation]
                size_list = size_list[rotation:] + size_list[:rotation]
                block_id_list = block_id_list[rotation:] + block_id_list[:rotation]
            logger.debug(
                "KV pool async recv calls backend get request=%s token_len=%d groups=%s keys=%d sample_keys=%s",
                req_id,
                token_len,
                group_ids,
                len(key_list),
                key_list[:3],
            )
            # 只在启用统计时读取时间戳，避免热路径上多一次系统调用。
            load_get_start = time.perf_counter() if self._record_operation_cb is not None else 0.0
            if memory_locations is None:
                # 快路径：整批一次 get，由后端自行决定介质。
                ret = self.m_store.get(key_list, addr_list, size_list)
            else:
                # 混合介质：按 DEVICE/HOST 分桶后分别批量 get，并还原输入顺序。
                ret = get_bulk_by_memory_location(
                    self.m_store,
                    key_list,
                    addr_list,
                    size_list,
                    tp_rank=self.tp_rank,
                    memory_locations=memory_locations,
                )
            # 回调上报本次 get 的耗时与 key 数，用于观测池读性能。
            if self._record_operation_cb is not None:
                self._record_operation_cb(
                    "load_get",
                    time.perf_counter() - load_get_start,
                    len(key_list),
                )
            # A hybrid request must acknowledge a failed import as a unit.
            # 混合请求/严格后端要求整体成功：任一条失败即整条请求失败。
            if (
                memory_locations is not None
                or len(req_meta.block_ids_by_group) > 1
                or getattr(self.m_store, "strict_get_results", False) is True
            ):
                if ret is None or len(ret) != len(key_list) or any(r != 0 for r in ret):
                    self._finish_failed_receives([req_meta])
                    return
            elif ret is None or any(r != 0 for r in ret):
                # 非严格模式：只把失败 key 对应的 block 标 invalid，其余位置仍可继续用。
                # ret 为 None 时用全 1 码表示“每个位置都失败”。
                missing_block_ids = record_failed_blocks(block_id_list, ret if ret is not None else [1] * len(key_list))
                with self._invalid_block_ids_lock:
                    self._invalid_block_ids.update(missing_block_ids)
            logger.debug(
                "KV pool async recv backend get returned request=%s token_len=%d groups=%s keys=%d",
                req_id,
                token_len,
                group_ids,
                len(key_list),
            )
            self.set_finished_request(req_id)
        finally:
            # 保证每条出队请求恰好 ack 一次，异常路径也不例外，否则队列计数泄漏。
            self.request_queue.task_done()


def record_failed_blocks(
    block_ids: list[int],
    ret_codes: list[int],
) -> set[int]:
    # 返回码非 0 即该 key 读取失败；按 block 粒度收集，供调度侧整块重新计算。
    failed_blocks: set[int] = set()
    for block_id, code in zip(block_ids, ret_codes):
        if code != 0:
            failed_blocks.add(block_id)
    # 只打一条聚合日志，避免逐块刷屏拖慢失败路径。
    if failed_blocks:
        logger.error(
            "Failed to load blocks. failed_count=%d, failed_blocks=%s. Check block availability and memory state.",
            len(failed_blocks),
            failed_blocks,
        )
    return failed_blocks
