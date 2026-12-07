# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared utilities for Mooncake KV transfer connectors."""

# =============================================================================
# 【源码阅读导读】Mooncake V2 工具
#
# 文件职责：
#   提供 ZMQ 工具、metaserver HTTP 客户端、block hash/端口等辅助函数。
#
# 在整体链路中的位置：
#   Push 的 /v1/metaserver 调用、scheduler 元数据服务、P/D 控制面都使用。
#
# 阅读顺序 / 关键类：
#   1. MooncakeMetaserverClient；
#   2. ZMQ send/recv 封装；
#   3. hash/端口/路径工具。
#
# 关键概念：
#   - metaserver：proxy 的目的地元数据入口；
#   - 连接失败可重试，响应失败不能重放（P 可能已分发）。
#
# 注意：
#   - HTTP 线程池与 P 完成耦合，是当前已知限制。
# =============================================================================

# 标准库：HTTP 线程池/队列/哈希/上下文管理；OrderedDict 用于有界 LRU-ish 映射
import contextlib
import hashlib
import queue
import struct
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, cast

# 第三方：httpx 调 metaserver；numpy 做 block 连续性向量化判断；zmq 承载控制面
import httpx
import numpy as np
import numpy.typing as npt
import torch
import zmq
from vllm import envs
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_socket

# 本仓库：注册区间数据结构、tensor 存储键，以及 KV cache tensor 的层名展开
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    RegisterRegions,
    tensor_storage_key,
)
from vllm_ascend.utils import get_kv_cache_tensor_layers

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


# model runner 会按该粒度多分配一个对齐单位；注册时从对齐后的起点开始，避免把填充区算进去
KV_CACHE_BUFFER_ALIGNMENT = 2 * 1024 * 1024


class MooncakeMetaserverClient:
    """Submit D metadata in the background and surface failures to the scheduler."""

    def __init__(self) -> None:
        # The metaserver responds after P finishes, not when it accepts D's
        # metadata. Allow the request lifetime for that response.
        # 读超时用“请求生命周期”而非短连接超时：metaserver 要等 P 完成才回包
        self.client = httpx.Client(
            timeout=httpx.Timeout(
                envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                connect=envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT,
            )
        )
        # Each D DP engine has its own pool: at most 32 metaserver POSTs can
        # run concurrently, and each occupies a thread until P finishes.
        # TODO: decouple metadata acceptance from P completion. A multi-prompt
        # batch can exhaust this pool while the proxy waits for its remaining
        # queued metadata, causing all involved POSTs to wait until timeout.
        # 32 个线程 = 单 DP engine 内最多 32 个在途 POST；每个都阻塞到 P 完成，故是硬上限
        self.executor = ThreadPoolExecutor(max_workers=32, thread_name_prefix="MooncakeMetaserver")
        # 完成/失败结果经 SimpleQueue 回传；回调可能在任意线程执行，队列本身线程安全
        self._results: queue.SimpleQueue = queue.SimpleQueue()

    def submit(self, request_id: str, url: str | None, message: dict[str, Any]) -> None:
        try:
            # URL 必须是字符串：上游可能因配置缺失传 None
            if not isinstance(url, str):
                raise ValueError("Metaserver URL is missing or is not a string")
            parsed_url = httpx.URL(url)
            # 必须是带 host 的绝对 http(s) 地址，拒绝相对路径/空 host
            if parsed_url.scheme not in ("http", "https") or not parsed_url.host:
                raise ValueError("Metaserver requires an absolute HTTP(S) URL")
        except (TypeError, ValueError, httpx.InvalidURL) as error:
            # 参数错误时请求根本没发出，第三个元素 True 表示“可排除已分发”，D 可安全放弃
            self._results.put((request_id, error, True))
            return

        # submit() can enqueue work before starting a thread raises. Gate the
        # HTTP call so a rejected submission can never publish D block addresses.
        # 用事件做闸门：只有确认任务已被线程池接收，才允许闭包真正发 HTTP
        submitted = threading.Event()
        accepted = False

        def send() -> None:
            # 阻塞到 submit 侧给出结论（accepted 已定），再决定是否发请求
            submitted.wait()
            if accepted:
                self._access_metaserver(url, message)

        try:
            future = self.executor.submit(send)
        except RuntimeError as error:
            # 线程池已 shutdown：任务未入队，同样可判定“未分发”
            self._results.put((request_id, error, True))
        else:
            accepted = True
            # 回调在 worker 线程执行，把异常统一汇入结果队列
            future.add_done_callback(lambda result: self._on_done(request_id, result))
        finally:
            # 无论成功失败都放行闸门，避免 worker 线程永久阻塞
            submitted.set()

    def _access_metaserver(self, url: str, message: dict[str, Any]) -> None:
        # Only connection establishment is retried: a lost response may follow
        # a successful P dispatch, so do not replay the request after a timeout.
        # 仅对“连不上”重试 3 次；读到超时/5xx 可能是 P 已分发后响应丢失，重放会重复调度
        for attempt in range(3):
            try:
                response = self.client.post(url, json=message)
                # 4xx/5xx 抛 HTTPStatusError，不在此重试（语义上请求已到达 metaserver）
                response.raise_for_status()
                return
            except (httpx.ConnectError, httpx.ConnectTimeout):
                # 最后一次仍连不上则向上抛，由 _on_done 归类
                if attempt == 2:
                    raise

    def _on_done(self, request_id: str, future: Future) -> None:
        # 取消的任务没有异常可报；只有真实异常才入队
        if not future.cancelled() and (error := future.exception()) is not None:
            # 连接类失败可证明请求没送达；其他异常（含读超时）按“可能已分发”处理
            not_dispatched = isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout))
            self._results.put((request_id, error, not_dispatched))

    def get_failed_requests(self) -> dict[str, bool]:
        """Return failed D requests and whether P dispatch can be ruled out."""
        failed_requests: dict[str, bool] = {}
        # 非阻塞排空结果队列：调用方按 step 轮询，不能在这里等待
        while True:
            try:
                request_id, error, not_dispatched = self._results.get_nowait()
            except queue.Empty:
                return failed_requests
            logger.error("Mooncake metaserver dispatch failed for %s: %s", request_id, error)
            # Preserve uncertainty if more than one failure was recorded.
            # 同一 request 多次失败时取 AND：只有所有失败都能排除分发，才敢说“未分发”
            failed_requests[request_id] = failed_requests.get(request_id, True) and not_dispatched

    def shutdown(self) -> None:
        try:
            # 等待在途 POST（P 可能仍在跑），并取消尚未开始的任务，避免进程退出挂住
            self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            # 无论线程池如何退出都关闭 HTTP 连接池
            self.client.close()


@contextlib.contextmanager
def zmq_ctx(socket_type: Any, addr: str) -> Iterator[Any]:
    """Create a Mooncake ROUTER or REQ socket and clean up its context."""
    # 只支持两种控制面模式：ROUTER 做服务端，REQ 做客户端；其他类型静默行为不可控
    if socket_type not in (zmq.ROUTER, zmq.REQ):  # type: ignore[attr-defined]
        raise ValueError(f"Unexpected socket type: {socket_type}")

    context: Any | None = None
    try:
        context = zmq.Context()  # type: ignore[attr-defined]
        yield make_zmq_socket(
            ctx=context,
            path=addr,
            socket_type=socket_type,
            bind=socket_type == zmq.ROUTER,  # type: ignore[attr-defined]
        )
    finally:
        # linger=0：不等待未发完的消息，保证容器/进程能快速退出
        if context is not None:
            context.destroy(linger=0)


def as_kv_cache_tensors(cache_or_caches: Any) -> tuple[torch.Tensor, ...]:
    """Normalize one layer's KV cache into a tuple of tensors."""
    # 单 tensor 统一包成 1 元组，调用方无需分支处理
    if isinstance(cache_or_caches, torch.Tensor):
        return (cache_or_caches,)
    # list/tuple 必须全部是 tensor，否则视为配置错误，避免把 None/占位符当缓存
    if isinstance(cache_or_caches, (list, tuple)) and all(isinstance(cache, torch.Tensor) for cache in cache_or_caches):
        return tuple(cache_or_caches)
    raise TypeError(
        f"A layer KV cache must be a tensor or a list/tuple of tensors, but got {type(cache_or_caches).__name__}."
    )


def _get_storage_nbytes(tensor: torch.Tensor) -> int:
    """Return the byte size of the allocation backing tensor."""
    # 优先 untyped_storage：老版本 torch 无此接口，逐级回退到 storage()/nbytes
    try:
        return tensor.untyped_storage().nbytes()
    except Exception:
        try:
            return tensor.storage().nbytes()
        except Exception:
            return tensor.nbytes


def _get_tensor_span_nbytes(tensor: torch.Tensor) -> int:
    """Return the physical byte span touched by a strided tensor view."""
    # 空 tensor 不占地址空间
    if tensor.numel() == 0:
        return 0
    # 跨度 = 首元素 + 各维 (size-1)*stride*element_size 之和；
    # 对非连续 view（如压缩器 scale 紧跟 K）比 numel*element_size 更准确
    return tensor.element_size() + sum(
        (size - 1) * stride * tensor.element_size() for size, stride in zip(tensor.shape, tensor.stride())
    )


def collect_configured_register_regions(
    kv_cache_config: "KVCacheConfig",
    kv_caches: dict[str, Any],
) -> RegisterRegions:
    """Collect one registration range per configured backing storage."""
    # 存储基址 -> 已合并的 [start, end) 字节区间；同一块底层分配只注册一次
    ranges_by_storage: dict[int, tuple[int, int]] = {}
    # 统计实际参与注册的 tensor_config 数，仅用于日志/诊断
    configured_tensor_count = 0

    def merge_storage_range(
        storage_key: int,
        register_start: int,
        register_end: int,
    ) -> None:
        # 同一 storage 上多个 layer/tensor 的视图可能重叠：取并集区间，避免重复注册
        previous_range = ranges_by_storage.get(storage_key)
        if previous_range is None:
            ranges_by_storage[storage_key] = (register_start, register_end)
        else:
            ranges_by_storage[storage_key] = (
                min(previous_range[0], register_start),
                max(previous_range[1], register_end),
            )

    # 遍历配置中的每个 KV cache tensor（一个 config 可能覆盖多层）
    for tensor_config in kv_cache_config.kv_cache_tensors:
        # 展开该 config 对应的层名；空表示该配置未启用（如仅占位）
        layer_names = get_kv_cache_tensor_layers(tensor_config)
        if not layer_names:
            continue

        # 收集所有非空 tensor；空 tensor 不占存储，注册它会污染地址区间
        cache_tensors: list[torch.Tensor] = []
        for layer_name in layer_names:
            cache_tensors.extend(cache for cache in as_kv_cache_tensors(kv_caches.get(layer_name)) if cache.numel() > 0)

        # 同一个 storage 可能被多个逻辑层/多个 tensor 视图共享，需要按基址归组
        caches_by_storage: dict[int, list[torch.Tensor]] = {}
        for cache in cache_tensors:
            storage_key = tensor_storage_key(cache)
            caches_by_storage.setdefault(storage_key, []).append(cache)

        if len(caches_by_storage) == 1:
            # The model runner over-allocates by one alignment unit and returns
            # views into the aligned suffix of that raw storage. ``offset`` is
            # relative to the standardized backing, not necessarily to the
            # first logical view (for example, compressor scale follows K in a
            # padded page), so recover the backing from the storage boundary.
            # 单一 storage：优先按“对齐起点 + 配置 size”注册标准化 backing
            storage_key, storage_caches = next(iter(caches_by_storage.items()))
            storage_end = storage_key + _get_storage_nbytes(storage_caches[0])
            # 向上取整到对齐边界；多分配的一个对齐单位不会被注册
            aligned_start = (
                (storage_key + KV_CACHE_BUFFER_ALIGNMENT - 1) // KV_CACHE_BUFFER_ALIGNMENT * KV_CACHE_BUFFER_ALIGNMENT
            )
            # 配置声明的容量从 aligned_start 起算
            configured_end = aligned_start + tensor_config.size
            # 每个视图的实际跨度都必须落在 [aligned_start, configured_end) 内，否则配置不可信
            views_fit_configured_range = all(
                aligned_start <= cache.data_ptr()
                and cache.data_ptr() + _get_tensor_span_nbytes(cache) <= configured_end
                for cache in storage_caches
            )
            if configured_end <= storage_end and views_fit_configured_range:
                merge_storage_range(
                    storage_key,
                    aligned_start,
                    configured_end,
                )
            else:
                # Cache types that allocate components independently do not
                # expose the standardized shared backing. Register the actual
                # allocation range instead.
                # 回退：按视图真实起点到 storage 末尾注册，宁大勿漏
                register_start = min(cache.data_ptr() for cache in storage_caches)
                if storage_end <= register_start:
                    raise ValueError(f"Invalid KV cache storage range: start={register_start}, end={storage_end}.")
                merge_storage_range(storage_key, register_start, storage_end)
        else:
            # Some cache types initialize component tensors independently.
            # The config size cannot be applied to every storage, so register
            # the actual range of each allocation.
            # 多 storage：无法把同一个 config.size 套到每块分配上，逐块按真实区间注册
            for storage_key, storage_caches in caches_by_storage.items():
                register_start = min(cache.data_ptr() for cache in storage_caches)
                # 末尾取各视图 backend 的最大结束地址（storage_key + 该块字节数）
                register_end = max(storage_key + _get_storage_nbytes(cache) for cache in storage_caches)
                if register_end <= register_start:
                    raise ValueError(f"Invalid KV cache storage range: start={register_start}, end={register_end}.")
                merge_storage_range(storage_key, register_start, register_end)

        configured_tensor_count += 1

    # 一个可注册的 tensor 都没有，说明配置或 kv_caches 传错，尽早失败
    if not ranges_by_storage:
        raise ValueError("KV cache config contains no registerable tensors.")

    # RegisterRegions 用并列的 ptrs/lengths 表达区间，length = end - start
    ptrs = [region[0] for region in ranges_by_storage.values()]
    lengths = [region[1] - region[0] for region in ranges_by_storage.values()]
    return RegisterRegions(
        ptrs=ptrs,
        lengths=lengths,
        logical_tensor_count=configured_tensor_count,
        logical_total_bytes=sum(lengths),
    )


_KT = TypeVar("_KT")
_VT = TypeVar("_VT")


@dataclass
class SizedDict(OrderedDict[_KT, _VT]):
    """Insertion-ordered mapping with a bounded number of entries."""

    def __init__(self, max_size: int = 16000, *args: Any, **kwargs: Any) -> None:
        # 上限默认 16000 条：防止按 request_id 累积的映射无界增长
        self.max_size = max_size
        super().__init__(*args, **kwargs)

    def __setitem__(self, key: _KT, value: _VT) -> None:
        super().__setitem__(key, value)
        # 超限时淘汰最早插入的键（FIFO，不是 LRU：读取不刷新顺序）
        if len(self) > self.max_size:
            self.popitem(last=False)

    def __getitem__(self, key: _KT) -> _VT:
        try:
            return super().__getitem__(key)
        except KeyError:
            # 缺失键自动写入空 dict 并返回：便于调用方直接做 map[k][k2] 两级索引
            value = cast(_VT, {})
            self[key] = value
            return value


def worker_rank_to_dcp_rank(worker_rank: int, pcp_size: int, dcp_size: int) -> int:
    """Return a Mooncake worker's rank within its vLLM DCP group."""
    # vLLM sorts each DCP group by ascending global rank (https://github.com/vllm-project/vllm/pull/64534).
    #     group_ranks = [sorted(x.tolist()) for x in group_ranks]
    # PCP varies fastest in Mooncake worker IDs and TP varies fastest in global rank order.
    # 先取在 DCP group 内的槽位：worker id 的增量在 group 内以 dcp_size 回绕
    worker_rank_in_group = worker_rank % dcp_size
    # worker id 中 PCP 变化最快，故对 pcp_size 取商/余数拆出 TP 与 PCP
    tp_rank_in_group, pcp_rank_in_group = divmod(worker_rank_in_group, pcp_size)
    # 每个 PCP 副本覆盖的 TP rank 数（DCP 组被 PCP 均分）
    tp_size_in_group = dcp_size // pcp_size
    # 转成 global rank 的排序：TP 最快变化，因此 PCP 占高位
    return pcp_rank_in_group * tp_size_in_group + tp_rank_in_group


def group_concurrent_contiguous(
    src: list[int],
    dst: list[int],
    src_block_stride: int = 1,
    dst_block_stride: int = 1,
    block_len: int = 1,
) -> tuple[list[list[int]], list[list[int]]]:
    """Group block ids that are contiguous in both id space and memory."""
    # 用 int64 数组做差：block id 可能很大，避免 Python int 逐元素循环
    src_indices: npt.NDArray[np.int64] = np.array(src, dtype=np.int64)
    dst_indices: npt.NDArray[np.int64] = np.array(dst, dtype=np.int64)

    # 空输入没有可分组内容
    if src_indices.size == 0:
        return [], []

    # 相邻 block 在 id 上差 1 且 stride 等于 block_len 时，物理地址也连续（可合并成一次传输）
    src_byte_contiguous = np.diff(src_indices) * src_block_stride == block_len
    dst_byte_contiguous = np.diff(dst_indices) * dst_block_stride == block_len
    # 任一侧断裂即切开；+1 把“断点下标”转成 split 的切分位置
    brk = np.where(~(src_byte_contiguous & dst_byte_contiguous))[0] + 1
    # 两侧用同一组切分点，保证 src/dst 分组一一配对
    src_groups = np.split(src_indices, brk)
    dst_groups = np.split(dst_indices, brk)

    # 转回 Python list，便于后续按元素拼地址参数
    src_groups = [g.tolist() for g in src_groups]
    dst_groups = [g.tolist() for g in dst_groups]

    return src_groups, dst_groups


def split_if_not_byte_contiguous(
    src_groups: list[list[int]],
    dst_groups: list[list[int]],
    src_block_stride: int,
    dst_block_stride: int,
    block_len: int,
) -> tuple[list[list[int]], list[list[int]]]:
    # stride 恰等于 block_len 时，任意相邻 block 都紧邻，已是最大合并粒度，无需拆分
    if src_block_stride == block_len and dst_block_stride == block_len:
        return src_groups, dst_groups

    # 否则先展平再按“双侧同时连续”重新分组；不能只在单侧判断，否则地址会错配
    src = [bid for group in src_groups for bid in group]
    dst = [bid for group in dst_groups for bid in group]
    return group_concurrent_contiguous(
        src,
        dst,
        src_block_stride=src_block_stride,
        dst_block_stride=dst_block_stride,
        block_len=block_len,
    )


def string_to_int64_hash(input_str):
    """
    Hash the string using SHA-256 and convert it into an int64 integer.
    """
    # SHA-256 摘要固定 32 字节；只取前 8 字节，空间换碰撞率（64bit 空间）
    hashed_bytes = hashlib.sha256(input_str.encode("utf-8")).digest()
    trunked_bytes = hashed_bytes[:8]
    # 小端解析成 uint64；返回值虽名为 int64，实际取值范围是 [0, 2^64)
    uint64_value = struct.unpack("<Q", trunked_bytes)[0]
    return uint64_value


def ensure_zmq_send(
    socket: zmq.Socket,  # type: ignore
    data: bytes,
    path: str,
    max_retries: int = 3,
):
    # 控制面短连接可能瞬时 EAGAIN/中断：重试 3 次，每次间隔 100ms
    retries_left = max_retries
    while True:
        try:
            socket.send(data)
            return
        except zmq.ZMQError as e:  # type: ignore
            retries_left -= 1
            if retries_left > 0:
                logger.warning("Send failed. error=%s, attempts_left=%d. ", e, retries_left)
                time.sleep(0.1)
            else:
                logger.error("Send failed after all retries. error=%s. ", e)
                # 耗尽重试后转成带对端路径的运行时错误，便于定位是哪个 endpoint
                raise RuntimeError(f"Failed to send data to {path} after {max_retries} retries: {e}")


def ensure_zmq_recv(
    socket: zmq.Socket,  # type: ignore
    path: str,
    max_retries: int = 3,
) -> bytes:
    # 与 send 对称的重试策略；注意重试期间可能已有半包，调用方需保证协议可重入
    retries_left = max_retries
    while True:
        try:
            return socket.recv()
        except zmq.ZMQError as e:  # type: ignore
            retries_left -= 1
            if retries_left > 0:
                logger.warning("Receive failed. error=%s, attempts_left=%d. ", e, retries_left)
                time.sleep(0.1)
            else:
                logger.error("Receive failed after all retries. source=%s, error=%s. ", path, e)
                raise RuntimeError(f"Failed to receive data after {max_retries} retries: {e}")


__all__ = [
    "SizedDict",
    "as_kv_cache_tensors",
    "collect_configured_register_regions",
    "ensure_zmq_recv",
    "ensure_zmq_send",
    "group_concurrent_contiguous",
    "split_if_not_byte_contiguous",
    "string_to_int64_hash",
    "worker_rank_to_dcp_rank",
    "zmq_ctx",
]
