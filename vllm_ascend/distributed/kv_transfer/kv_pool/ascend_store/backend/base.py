# =============================================================================
# 【源码阅读导读】AscendStore 存储后端抽象
#
# 文件职责：
#   定义 Backend 抽象类：exists / put / get / register_buffer，
#   以及 layerwise 需要的 batch_alloc / lease / session 等批量接口。
#
# 在整体链路中的位置：
#   AscendStoreConnector 选择 backend 后，Scheduler/Worker 只依赖本抽象；
#   Mooncake/Memcache/Yuanrong 分别实现具体的数据面。
#
# 阅读顺序 / 关键类：
#   1. Backend：基础 exists/put/get/register_buffer；
#   2. batch_*：GVA/租约/可读性等扩展能力；
#   3. layerwise session API：batch_put_start/copy/commit/revoke；
#   4. parse_qos_from_extra_config / BufferDescriptor。
#
# 关键概念：
#   - requires_exists_before_put：put 前是否需要先查重；
#   - strict_get_results：get 是否要求每个 key 都成功；
#   - layerwise_data_plane：block_key 或 gva。
#
# 注意：
#   - 新增后端时先实现基础 exists/put/get，再按需实现批量接口；
#   - 未实现的批量接口会抛 NotImplementedError，由 connector 做能力判断。
# =============================================================================

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from numbers import Integral
from typing import Any

import torch
from vllm.config import ParallelConfig
from vllm.platforms import current_platform
from vllm.platforms.interface import set_assigned_physical_gpu_ids

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor, MemoryLocation

# QoS 取值 0..7，数值越大传输优先级越高；超过 4 视为需要确认的高优先级配置，启动时告警。
# QoS range supported by the pooled KV store backends. A larger value
# means a higher transfer priority.
QOS_VALUE_MIN = 0
QOS_VALUE_MAX = 7
QOS_WARNING_THRESHOLD = 4


def parse_qos_from_extra_config(extra_config: dict[str, Any] | None) -> int | None:
    """Parse and validate the ``qos_priority`` field of kv_connector_extra_config.

    Returns None when the field is absent; otherwise the QoS integer in
    [QOS_VALUE_MIN, QOS_VALUE_MAX]. Only integers are supported; an invalid
    value fails fast with a clear error instead of an obscure failure inside
    the store backends.
    """
    # 未显式配置 qos_priority 时返回 None，表示沿用环境变量或后端默认值，不做覆盖。
    if not extra_config or "qos_priority" not in extra_config:
        return None
    qos = extra_config["qos_priority"]
    # 显式排除 bool（Python 中 True 是 int 子类），并强制整数范围，让错误在配置期暴露。
    if isinstance(qos, bool) or not isinstance(qos, int) or not (QOS_VALUE_MIN <= qos <= QOS_VALUE_MAX):
        raise ValueError(
            f"Invalid qos_priority {qos!r} in kv_connector_extra_config: "
            f"QoS must be an integer in [{QOS_VALUE_MIN}, {QOS_VALUE_MAX}]."
        )
    return qos


class BatchResultShapeError(RuntimeError):
    """Raised when a backend returns malformed per-key batch results."""


def require_aligned_batch_results(
    operation: str,
    keys: list[str],
    results: Iterable[int] | None,
) -> list[int]:
    """Return integer results after validating one result per input key."""
    # None 视为空结果并统一物化为 list，避免后端返回生成器/张量时后续多遍遍历失效。
    try:
        raw_values = list(results) if results is not None else []
    except (TypeError, ValueError) as exc:
        raise BatchResultShapeError(f"{operation} returned non-integer batch results") from exc
    # 拒绝 bool 与非整数：批量接口的返回码必须是可比较的 int，否则视为后端契约违约。
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in raw_values):
        raise BatchResultShapeError(f"{operation} returned non-integer batch results")
    values = [int(value) for value in raw_values]
    # 结果数必须与请求 key 一一对应，否则调用方无法把失败定位到具体 key。
    if len(values) != len(keys):
        raise BatchResultShapeError(f"{operation} returned {len(values)} results for {len(keys)} keys")
    return values


def get_scheduler_device_id(parallel_config: ParallelConfig) -> int:
    """Resolve a scheduler's device without creating an NPU context."""
    # 调度进程不跑模型，但要在正确的可见卡上建 store 客户端；优先按外部指定的物理卡解析。
    assigned_ids = parallel_config.assigned_physical_gpu_ids
    if assigned_ids is not None:
        # 先登记物理卡映射，再把逻辑 0 换算成可见设备号，避免设备上下文落到错误的卡。
        set_assigned_physical_gpu_ids(assigned_ids)
        return current_platform.logical_device_id_to_visible_device_id(0)
    # 未指定物理卡时复用当前进程已设置的 NPU 设备。
    return torch.npu.current_device()


def set_scheduler_device(parallel_config: ParallelConfig) -> None:
    # 把解析出的设备号真正绑定到当前进程，后续 store/传输引擎都基于它初始化。
    torch.npu.set_device(get_scheduler_device_id(parallel_config))


class Backend(ABC):
    # 所有后端共享的最小契约：store 是底层客户端句柄，可能延迟创建（懒初始化）。
    store: Any | None = None
    # layerwise 数据面类型："block_key" 按层 key 传输，"gva" 直接按全局虚拟地址拷贝，None 表示不支持。
    layerwise_data_plane: str | None = None
    # 默认 put 前先查重：多数远程 store 不能安全覆盖写；置 False 表示重复写是幂等的。
    # Whether the connector must filter existing keys before calling put().
    requires_exists_before_put: bool = True
    # 默认 get 允许部分成功；置 True 时任一 key 失败即整体失败，调用方据此回退重算。
    strict_get_results: bool = False

    @classmethod
    def validate_hisparse_colocated_config(cls) -> None:
        """Opt in to whole-block transfer of both DDR and device buffers."""
        # 默认拒绝 HiSparse 混合 Host/Device 整块搬运；只有具备该能力的后端覆盖此方法。
        # 用抛错而非静默降级，保证配置错误在启动期就暴露。
        raise ValueError(f"{cls.__name__} does not support mixed Host/Device bulk transfers")

    # 构造由各后端实现；lazy_init 用于设备/传输引擎尚未就绪、必须推迟建连的场景。
    @abstractmethod
    def __init__(self, parallel_config: ParallelConfig, lazy_init: bool = False):
        pass

    # 调度侧默认就是普通客户端；只读、不贡献内存的后端会覆盖此方法。
    @classmethod
    def create_scheduler_client(cls, parallel_config: ParallelConfig):
        return cls(parallel_config)

    def close(self) -> None:
        """Release backend resources after all store operations have stopped."""
        # 默认无资源可释放；子类在数据面停止后关闭 store、后台线程与已注册内存。
        return None

    def ensure_initialized(self) -> None:
        """Initialize the store if this backend supports lazy initialization."""
        # 懒初始化钩子：默认空操作，connector 在首次数据面调用前触发。
        return None

    # The connector and scheduler need these capabilities before a store client exists.
    # 这些能力必须在 store 客户端创建前就可用，所以设计成 classmethod 而非实例方法。
    @classmethod
    def bind_layerwise_keys(
        cls,
        *,
        vllm_config: Any,
        kv_cache_config: Any,
        model_name: str,
        use_hybrid: bool,
        grouped_block_size: list[int],
    ) -> Any:
        # 默认不支持 block-key layerwise；支持的后端返回 LayerwiseKeyBuilder 供调度/worker 编码 key。
        raise NotImplementedError(f"{cls.__name__} does not support layerwise keys")

    @classmethod
    def fence_drains_recv(cls) -> bool:
        # 发送侧 fence 是否要等待接收队列排空；默认不等待。
        return False

    @classmethod
    def send_fence_backlog(cls) -> int:
        # fence 之后仍允许在途的发送批次数；0 表示严格排空，不留尾巴。
        return 0

    @abstractmethod
    def set_device(self):
        # 显式绑定设备，保证注册与后续拷贝都落在同一张卡的地址空间。
        pass

    @abstractmethod
    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        """Register typed ranges; Host buffers require checked registration."""
        # 注册可被远端直接读写的区间：Device 走 GVA，Host 必须先做地址/长度校验再暴露给 DMA。
        pass

    @abstractmethod
    def exists(self, keys: list[str]) -> list[int]:
        # 返回与 keys 等长的 0/1 列表：1 表示对象已存在且元数据可见。
        pass

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        # 默认把批量查重退化成 exists；有原生批量接口的后端覆盖它以减少 RPC。
        return self.exists(keys)

    def batch_is_readable(self, keys: list[str]) -> list[bool]:
        """Return whether each key is committed and readable.

        Layerwise backends may use different metadata and data planes to
        determine readiness, so each supporting backend owns this mapping.
        """
        # 与 exists 的区别：readable 额外要求数据已 commit，可安全读取；后端自行映射元数据面。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_is_readable")

    def batch_get_key_info(self, keys: list[str]):
        # 查询对象长度/分片等元信息，供调度侧估算命中；默认不支持。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_get_key_info")

    def batch_alloc(self, keys: list[str], sizes: list[int], lease_ttl_ms: int = 0) -> list[int]:
        # GVA 数据面：为每个 key 分配目标区间并返回地址（<=0 表示失败或冲突）；lease_ttl_ms 是写租约时长。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_alloc")

    def batch_add_lease(self, keys: list[str], lease_ttl_ms: int = 0) -> list[int]:
        # 为已存在对象加/续租约，防止读取期间被淘汰；逐 key 返回码 0 表示成功。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_add_lease")

    def batch_remove_lease(self, keys: list[str]) -> int:
        # 释放租约，返回单个聚合状态码（0 成功），不逐 key 返回。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_remove_lease")

    def batch_write_finish(self, keys: list[str], results: list[int]) -> list[int]:
        # 写完成提交：results 为每 key 的写入结果，0 表示发布成功，负值表示失败并可能触发删除。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_write_finish")

    def validate_layerwise_support(self) -> None:
        # 启动前的能力探测：不支持时尽早失败，而不是等首个请求到达才报错。
        raise NotImplementedError(f"{type(self).__name__} does not support block-key layerwise transfer")

    def batch_put_start(self, keys: list[str], sizes: list[int]) -> list[int]:
        # 开启写会话并按 sizes 预留空间，逐 key 返回状态（0 成功）；之后才能 copy。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_put_start")

    def batch_copy_put(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_dst_offsets: list[list[int]],
    ) -> list[int]:
        # 三层列表按 key 展开：buffers 是本地源区间、sizes 是长度、dst_offsets 是会话内目标偏移。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_copy_put")

    def batch_commit(self, keys: list[str]) -> list[int]:
        # 提交写会话，使数据对读端可见；未 commit 的对象在元数据面仍不可读。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_commit")

    def batch_revoke(self, keys: list[str]) -> list[int]:
        # 撤销写会话并释放预留；失败路径必须调用，否则租约/空间泄漏到 TTL 到期。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_revoke")

    def batch_get_start(self, keys: list[str]) -> list[int]:
        # 开启读会话（通常顺带加读租约），把源对象钉住，防止读过程中被淘汰。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_get_start")

    def batch_copy_get(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_src_offsets: list[list[int]],
    ) -> list[int]:
        # 方向与 put 相反：从会话源区间读入本地 buffers，src_offsets 是对象内偏移。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_copy_get")

    def batch_get_end(self, keys: list[str]) -> int:
        # 结束读会话并释放租约，返回单个聚合状态码而非逐 key 结果。
        raise NotImplementedError(f"{type(self).__name__} does not support batch_get_end")

    # 数据方向：本地 Device/Host 缓冲区 -> 远端 store；返回 False/逐 key False 表示可检测的失败。
    @abstractmethod
    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ) -> bool | list[bool] | None:
        """Store a batch, returning False for a detected backend failure.

        A per-key boolean list preserves partial-success information. ``None``
        remains valid for legacy backends that report failures by raising.
        ``memory_location`` identifies the local source buffers for this batch.
        ``None`` uses the original backend path and its result conventions.
        """
        pass

    # 数据方向：远端 store -> 本地缓冲区；逐 key 返回状态（0 成功），None 保留旧后端用异常报错的语义。
    @abstractmethod
    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ):
        """Read a batch into local buffers at the given memory location.

        Returns one status per key (zero on success). ``None`` for
        ``memory_location`` uses the original backend path.
        """
        pass
