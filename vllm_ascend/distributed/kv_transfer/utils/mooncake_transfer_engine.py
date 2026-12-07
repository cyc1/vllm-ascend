# =============================================================================
# 【源码阅读导读】Mooncake TransferEngine 的进程级单例与批量读写封装
#
# 文件职责：
#   1) GlobalTE：懒加载并持有唯一的 mooncake.engine.TransferEngine，负责
#      initialize / register_memory / unregister_memory / disconnect_all_peers；
#   2) 模块级函数：把“地址、目标地址、长度”三列 uint64 数组封装成同步批量写/读，
#      并在新旧 Mooncake 版本之间做 API 兼容（array API vs list API）。
#
# 在整体链路中的位置：
#   P2P（Mooncake Pull/Push）、池化（AscendStore）、D2RH 等连接器在 worker 侧
#   注册 KV 地址后，都通过 global_te 取得引擎并调用 batch_transfer_sync_*。
#   与 memfabric_transfer_engine.py 并列：二者是不同传输后端的同构封装，
#   但 Mooncake 用 "P2PHANDSHAKE" + ascend 协议初始化，MemFabric 用 store_url + role。
#
# 阅读顺序 / 关键类：
#   1. _resolve_batch_arrays_fn / _batch_transfer_sync —— 版本兼容的批量接口
#   2. GlobalTE.get_transfer_engine —— 双检锁单例 + 失败后禁止重试
#   3. GlobalTE.register_buffer / unregister_buffer / reregister_buffer —— 注册状态机
#   4. global_te —— 全进程共享实例
#
# 关键概念：
#   - double-checked locking：先无锁判空，再加锁二次判断，减少热路径锁竞争；
#   - _initialization_attempted：Mooncake 0.3.11 初始化失败会泄漏 native 资源，
#     故失败后直接禁止重试，要求重启进程；
#   - supports_write_arrays / supports_read_arrays：是否支持 >= v0.3.14 的数组 API；
#   - _unregistered_ptrs：记录已注销但仍保留在 registered_buffers 中的指针，
#     使“注销到一半失败”后可以精确恢复。
#
# 注意：
#   - 注册是“每进程一次”，重复调用直接返回，不会重复注册；
#   - Ascend 上 unregister_memory 会顺带断开 peer 连接，因此重注册语义要谨慎；
#   - 传输列必须是连续一维 native uint64，否则 validate_uint64_transfer_columns 会抛错。
# =============================================================================

# 延迟求值类型注解：让 npt.NDArray[...] 之类的注解不在运行时求值，
# 避免旧 Python/旧 numpy 组合在 import 阶段报错。
from __future__ import annotations

# inspect 用于“静态探测”引擎是否真的声明了某个方法，
# 避免 __getattr__ 动态合成的假 callable 骗过能力探测。
import inspect
# 模块级单例与注册状态机需要线程锁保护。
import threading
# Callable/Any 仅用于类型标注。
from collections.abc import Callable
from typing import Any

# 传输描述符使用 numpy uint64 数组承载地址/长度，避免 Python list 的装箱开销。
import numpy as np
import numpy.typing as npt
# vLLM 统一日志器：能力降级、版本兼容信息都通过它输出。
from vllm.logger import logger

# 校验三列描述符（src/dst/length）必须是连续一维 uint64，且长度一致。
from vllm_ascend.distributed.kv_transfer.utils.utils import validate_uint64_transfer_columns


def _resolve_batch_arrays_fn(engine: Any, method_name: str) -> Callable[..., int] | None:
    """Return Mooncake's array-transfer API when explicitly exposed and callable (>= v0.3.14)."""
    # 先用 inspect.getattr_static 做静态探测：只认类/实例上真实存在的方法，
    # 不触发 __getattr__，因此 Mock/动态代理不会伪造出可调用的数组接口。
    if inspect.getattr_static(engine, method_name, None) is None:
        # 静态层面没有该方法：明确返回 None，调用方走 list API 回退。
        return None
    # 静态存在后再真正 getattr，拿到绑定方法。
    array_fn = getattr(engine, method_name, None)
    # 只有确实是 callable 才认为支持；否则同样返回 None。
    return array_fn if callable(array_fn) else None


def _batch_transfer_sync(
    engine: Any,
    session_id: str,
    src_addrs: npt.NDArray[np.uint64],
    dst_addrs: npt.NDArray[np.uint64],
    lengths: npt.NDArray[np.uint64],
    method_name: str,
) -> int:
    # 空描述符直接返回 0：没有要传输的区间，避免调用 native 引擎。
    # validate_uint64_transfer_columns 同时校验 dtype/连续性/维度/三列长度一致。
    if validate_uint64_transfer_columns(src_addrs, dst_addrs, lengths) == 0:
        # 0 表示“成功且没有工作量”，与 Mooncake 的返回码语义保持一致。
        return 0
    # 先尝试 >= v0.3.14 的 *_arrays 接口：直接传 numpy 数组，避免 tolist() 复制。
    array_fn = _resolve_batch_arrays_fn(engine, f"{method_name}_arrays")
    # 数组接口存在：直接调用，返回 Mooncake 的 ret_value（0 成功，负数失败）。
    if array_fn is not None:
        return array_fn(session_id, src_addrs, dst_addrs, lengths)
    # 旧版回退：把三列 numpy 数组转成 Python list，再调用同名 list 接口。
    # 这里的 tolist() 是兼容成本，新版本会走上面的数组路径。
    return getattr(engine, method_name)(session_id, src_addrs.tolist(), dst_addrs.tolist(), lengths.tolist())


def batch_transfer_sync_write(
    engine: Any,
    session_id: str,
    src_addrs: npt.NDArray[np.uint64],
    dst_addrs: npt.NDArray[np.uint64],
    lengths: npt.NDArray[np.uint64],
) -> int:
    """Submit contiguous uint64 write descriptors, falling back to list API on < v0.3.14."""
    # 写方向：把 src 指向的本地 KV 写到 dst 指向的远端 KV。
    return _batch_transfer_sync(engine, session_id, src_addrs, dst_addrs, lengths, "batch_transfer_sync_write")


def batch_transfer_sync_read(
    engine: Any,
    session_id: str,
    src_addrs: npt.NDArray[np.uint64],
    dst_addrs: npt.NDArray[np.uint64],
    lengths: npt.NDArray[np.uint64],
) -> int:
    """Submit contiguous uint64 read descriptors, falling back to list API on < v0.3.14."""
    # 读方向：从 src 指向的远端 KV 读到 dst 指向的本地 KV。
    # 注意 read 的语义是“以本地为目的地”，所以调用方传入的 src_addrs 是远端地址。
    return _batch_transfer_sync(engine, session_id, src_addrs, dst_addrs, lengths, "batch_transfer_sync_read")


class GlobalTE:
    def __init__(self):
        # 真正的 Mooncake TransferEngine；None 表示尚未初始化。
        self.transfer_engine = None
        # 是否已经尝试过初始化：一旦失败，禁止重试，避免 native 资源泄漏。
        self._initialization_attempted = False
        # 能力位：当前安装的 Mooncake 是否暴露 *_arrays 数组接口。
        self.supports_write_arrays: bool = False
        self.supports_read_arrays: bool = False
        # 本进程成功注册过的 (ptr, size) 列表；非空即视为“注册完成”。
        self.registered_buffers: list[tuple[int, int]] = []
        # Buffers unregistered since the last full (re)registration, so a
        # failure part-way through either direction can be resumed.
        # 已注销的指针集合：用于 unregister 中途失败后的精确 reregister。
        self._unregistered_ptrs: set[int] = set()
        # 引擎初始化用双检锁；注册/注销/重注册共用一把注册锁。
        self.transfer_engine_lock = threading.Lock()
        self.register_buffer_lock = threading.Lock()

    def get_transfer_engine(self, hostname: str, device_name: str | None):
        # 【阅读提示】双检锁懒加载：
        # - 外层无锁快速返回已建好的引擎；
        # - 内层再次判空后，若此前已尝试过（_initialization_attempted）直接报错，
        #   因为旧版 Mooncake 初始化失败会泄漏传输资源，只能重启进程；
        # - 成功 initialize 后探测是否支持 *_arrays 数组 API，并记录能力位。
        # 快路径：绝大多数调用会直接命中已初始化的引擎，不进入锁。
        if self.transfer_engine is None:
            # 慢路径：只有一个线程能进入初始化临界区。
            with self.transfer_engine_lock:
                # Double-Checked Locking
                # 二次判空：可能在上锁期间被其它线程初始化完成。
                if self.transfer_engine is None:
                    # 之前已尝试过且失败：Mooncake 0.3.11 会泄漏 native 资源，
                    # 因此这里直接要求重启进程，而不是再次 initialize。
                    if self._initialization_attempted:
                        raise RuntimeError(
                            "TransferEngine initialization previously failed. "
                            "Restart the process before retrying to avoid leaking native resources."
                        )
                    # 延迟导入：只有真正启用 Mooncake 传输时才要求安装 mooncake 包。
                    try:
                        from mooncake.engine import TransferEngine  # type: ignore
                    except ImportError as e:
                        # 把安装错误包装成可操作的提示，保留原始异常链。
                        raise ImportError(
                            "Please install mooncake by following the instructions at "
                            "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "  # noqa: E501
                            "to run vLLM with MooncakeConnector."
                        ) from e
                    # Mooncake 0.3.11.post1 leaks transport resources on failed
                    # initialization (kvcache-ai/Mooncake#2332). Mark the attempt
                    # before native construction, including exceptions. Revisit
                    # retries once the minimum supported version includes that
                    # fix and repeated-failure resource cleanup is verified.
                    # 在 native 构造之前就置位：即使 TransferEngine() 或 initialize() 抛异常，
                    # 下一次调用也不会重试，避免重复泄漏。
                    self._initialization_attempted = True
                    # 构造 native 引擎对象（此时还没有 initialize）。
                    engine = TransferEngine()
                    # Ascend 协议不使用 device_name；None 统一转成空串。
                    device_name = device_name if device_name is not None else ""
                    # 初始化：P2PHANDSHAKE 表示用点对点握手发现 peer，ascend 指定 Ascend 传输协议。
                    # 返回值 0 表示成功，非 0 表示 native 初始化失败。
                    ret_value = engine.initialize(hostname, "P2PHANDSHAKE", "ascend", device_name)
                    # 初始化失败：同样要求重启进程，避免 native 资源处于半初始化状态。
                    if ret_value != 0:
                        raise RuntimeError(
                            f"TransferEngine initialization failed with ret_value: {ret_value}. "
                            "Restart the process before retrying."
                        )
                    # 探测写方向是否支持数组接口（>= v0.3.14）。
                    self.supports_write_arrays = (
                        _resolve_batch_arrays_fn(engine, "batch_transfer_sync_write_arrays") is not None
                    )
                    # 探测读方向是否支持数组接口（>= v0.3.14）。
                    self.supports_read_arrays = (
                        _resolve_batch_arrays_fn(engine, "batch_transfer_sync_read_arrays") is not None
                    )
                    # 收集缺失的数组接口，用于输出一次性能力降级日志。
                    missing_array_apis = [
                        name
                        for name, supported in (
                            ("batch_transfer_sync_write_arrays", self.supports_write_arrays),
                            ("batch_transfer_sync_read_arrays", self.supports_read_arrays),
                        )
                        if not supported
                    ]
                    # 有缺失就明确提示：当前会回退到 list API，升级 Mooncake 可消除该开销。
                    if missing_array_apis:
                        logger.info(
                            "Mooncake Transfer Engine does not expose callable %s; falling back to "
                            "the list API. Install mooncake-transfer-engine v0.3.14 or newer "
                            "to use the array API.",
                            ", ".join(missing_array_apis),
                        )
                    # 最后发布引擎引用；此后的读线程无需再加锁。
                    self.transfer_engine = engine
        # 快路径/初始化完成后的统一返回点。
        return self.transfer_engine

    def register_buffer(self, ptrs: list[int], sizes: list[int]):
        # 【阅读提示】首次注册会逐段调用 register_memory；registered_buffers 非空即视为
        # “本进程已注册完成”，后续调用直接返回。被 unregister_buffer 释放的段
        # 必须走 reregister_buffer 恢复，不会在这里被二次注册。
        # 注册/注销/重注册共享同一把锁，保证注册状态机串行。
        with self.register_buffer_lock:
            # 注册前必须已经有可用的 TransferEngine。
            assert self.transfer_engine is not None, "Transfer engine must be initialized"
            # Register once per process. Once recorded, buffers dropped by
            # unregister_buffer() come back through reregister_buffer(), so a
            # stray call here cannot register a still-registered buffer twice.
            # 已经注册过任意区间就直接返回：本类只支持“每进程一次”的全量注册。
            if self.registered_buffers:
                return
            # 逐段注册：每个 (ptr, size) 对应一段连续的 KV 内存区间。
            for ptr, size in zip(ptrs, sizes):
                # 调用 Mooncake native 注册接口，把这段虚拟地址暴露给传输引擎。
                ret_value = self.transfer_engine.register_memory(ptr, size)
                # 任意一段失败都直接抛错：避免留下“部分注册”的不可用状态。
                if ret_value != 0:
                    raise RuntimeError("Mooncake memory registration failed.")
            # 全部成功后才记录，作为“注册完成”的幂等标记。
            self.registered_buffers = list(zip(ptrs, sizes))

    def unregister_buffer(self):
        # 注销同样串行，避免与注册/重注册交错。
        with self.register_buffer_lock:
            # 所有已记录区间都已注销：幂等返回。
            if len(self._unregistered_ptrs) == len(self.registered_buffers):
                return
            # 注销前必须已经有可用的 TransferEngine。
            assert self.transfer_engine is not None, "Transfer engine must be initialized"

            # Record each buffer as it goes, so that after a failure part-way
            # reregister_buffer() restores exactly the ones this call dropped.
            # Ascend Direct unregister_memory also disconnects peers.
            # 逐段注销：每成功一段就记入 _unregistered_ptrs；
            # 如果中途失败，reregister_buffer() 只会恢复“这次真正注销掉”的段。
            for ptr, _ in self.registered_buffers:
                # 已经注销过的段跳过，保证重复调用幂等。
                if ptr in self._unregistered_ptrs:
                    continue
                # 调用 native 注销接口；Ascend 上它还会断开相关 peer 连接。
                ret_value = self.transfer_engine.unregister_memory(ptr)
                # 注销失败：立即抛错，保留已成功的注销记录，便于后续恢复。
                if ret_value != 0:
                    raise RuntimeError(f"Mooncake memory unregistration failed for ptr={ptr:#x}, ret_value={ret_value}")
                # 记录成功注销的指针。
                self._unregistered_ptrs.add(ptr)

    def reregister_buffer(self):
        # 重注册与注册/注销共享同一把锁。
        with self.register_buffer_lock:
            # 没有任何已注销段：无需恢复，幂等返回。
            if not self._unregistered_ptrs:
                return
            # 重注册前必须已经有可用的 TransferEngine。
            assert self.transfer_engine is not None, "Transfer engine must be initialized"

            # 按 registered_buffers 的原始顺序恢复，只处理确实被注销的段。
            for ptr, size in self.registered_buffers:
                # 未注销的段保持原状，跳过。
                if ptr not in self._unregistered_ptrs:
                    continue
                # 用原始 size 重新注册该段地址。
                ret_value = self.transfer_engine.register_memory(ptr, size)
                # 重注册失败：保留 _unregistered_ptrs 中的记录，允许下次继续尝试。
                if ret_value != 0:
                    raise RuntimeError(
                        f"Mooncake memory re-registration failed for ptr={ptr:#x}, ret_value={ret_value}"
                    )
                # 成功后从待恢复集合中移除。
                self._unregistered_ptrs.discard(ptr)

    def disconnect_all_peers(self) -> None:
        # 断开 peer 连接也要与注册状态机串行，避免与传输/注册竞争。
        with self.register_buffer_lock:
            # 引擎尚未初始化：没有 peer 可断开，直接返回。
            if self.transfer_engine is None:
                return
            # 调用 native 接口断开所有已建立的 Ascend Direct peer 连接。
            ret = self.transfer_engine.disconnect_all_peers()
            # 非 0 返回码视为失败，抛出带返回码的异常。
            if ret != 0:
                raise RuntimeError(f"Mooncake peer disconnection failed with ret_value: {ret}")


# 模块级单例：全进程共享同一个 TransferEngine 与注册状态。
global_te = GlobalTE()
