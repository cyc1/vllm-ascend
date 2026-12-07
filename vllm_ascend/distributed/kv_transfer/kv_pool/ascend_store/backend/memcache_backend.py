# Standard
# =============================================================================
# 【源码阅读导读】Memcache / MemFabric 后端
#
# 文件职责：
#   封装 Memcache Hybrid 的 GVA 数据面：Host/Device buffer、
#   batch_alloc/add_lease/remove_lease/write_finish、严格 get 结果。
#
# 在整体链路中的位置：
#   用于 A3 HCCS、layerwise gva、Host/Device 混合传输等场景。
#
# 阅读顺序 / 关键类：
#   1. GVA 注册：_get_registered / Host/Device 区分；
#   2. batch_alloc -> batch_add_lease -> batch_copy_put -> write_finish；
#   3. batch_get_start -> copy -> get_end；
#   4. layerwise_data_plane = gva。
#
# 关键概念：
#   - GVA：全局虚拟地址，写端申请、读端按地址取；
#   - lease：防止对象在读写期间被驱逐；
#   - strict_get_results：部分失败要显式报告。
#
# 注意：
#   - Host 内存注册需要 checked registration；
#   - Memcache 版本/驱动错误要在启动期暴露。
# =============================================================================

import hashlib
import json
import os
import threading
import time
from copy import copy
from enum import Enum
from typing import Any

import torch
from vllm.config import ParallelConfig
from vllm.config.utils import hash_config
from vllm.distributed.utils import get_pp_indices
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    QOS_VALUE_MAX,
    QOS_VALUE_MIN,
    QOS_WARNING_THRESHOLD,
    Backend,
    BatchResultShapeError,
    get_scheduler_device_id,
    parse_qos_from_extra_config,
    require_aligned_batch_results,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import LayerwiseKeyBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    BufferDescriptor,
    MemoryLocation,
    buffer_arrays,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    get_sharded_mamba_group_ids,
    infer_group_block_sizes,
)

# MemFabric 本地配置文件中查询传输协议（device_sdma / host_tcp）的键名
_MEMCACHE_PROTOCOL_KEY = "ock.mmc.local_service.protocol"
# PCP/DCP 布局 namespace 前缀；布局规则一旦变化就升版本，旧对象自然失去命中
_PCP_DCP_KEY_NAMESPACE = "memcache-cp-v2"


# 【阅读提示】为 PCP/DCP 分片布局生成跨进程一致的 namespace：
# 把模型/缓存/并行/PP 分区等可复现字段一起 hash，使 scheduler 与每个 PP stage
# 得到同一个 key 空间；绝不能混入 worker 本地层归属，否则两侧会算出不同 key。
def _cp_layout_namespace(vllm_config: Any, kv_cache_config: Any, block_sizes: list[int]) -> str:
    """Bind one identity shared by the scheduler and every projected PP stage."""
    # 取出三份配置只读使用，不修改 vllm_config 原对象
    parallel = vllm_config.parallel_config
    model = vllm_config.model_config
    cache = copy(vllm_config.cache_config)
    # Core can rewrite CacheConfig.block_size after workers are spawned.
    # Use the resolved group specs, never worker-local layer membership.
    # 拷贝后按 resolved group 归一 block_size：EngineCore 派生 worker 后会改成组最小值
    cache.block_size = min(infer_group_block_sizes(cache.block_size, kv_cache_config.kv_cache_groups))
    # 每个 PP stage 的 [start, end) 层区间，走 vLLM 分区 API 以兼容 VLLM_PP_LAYER_PARTITION
    partitions = [
        get_pp_indices(model.get_total_num_hidden_layers(), stage, parallel.pipeline_parallel_size)
        for stage in range(parallel.pipeline_parallel_size)
    ]
    # 可选项：不存在时统一记为 None，保证两侧 hash 输入结构一致
    speculative = vllm_config.speculative_config
    load_config = getattr(vllm_config, "load_config", None)
    revision = getattr(model, "revision", None)
    # 只收录表示稳定、各进程都能算出的字段；任何运行时/本地状态都不能进来
    identity = (
        str(model.model),
        str(getattr(revision, "resolved", revision)),
        str(getattr(model, "code_revision", None)),
        hash_config(model),
        hash_config(cache),
        hash_config(speculative) if speculative is not None else None,
        hash_config(load_config) if load_config is not None else None,
        parallel.tensor_parallel_size,
        parallel.prefill_context_parallel_size,
        parallel.decode_context_parallel_size,
        parallel.cp_kv_cache_interleave_size,
        partitions,
        block_sizes,
    )
    # sort_keys 后 JSON 序列化再 sha256：消除 dict 顺序差异，得到稳定 digest
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    # namespace 只由 digest 构成，长度固定，可安全拼进 object key
    return f"{_PCP_DCP_KEY_NAMESPACE}:{digest}"


# 【阅读提示】读取 MMC_LOCAL_CONFIG_PATH 指向的 ini 文件中的传输协议：
# device_sdma 走懒初始化、host_tcp 用于 HiSparse 同机部署；解析时跳过注释行，
# reject_duplicates=True 时对重复键报错，否则保持 first-match 语义。
def _get_memcache_protocol(*, reject_duplicates: bool = False) -> str | None:
    # 未设置路径直接报错：宁可启动失败，也不猜测默认传输方式
    config_path = os.getenv("MMC_LOCAL_CONFIG_PATH")
    if not config_path:
        raise ValueError("The environment variable 'MMC_LOCAL_CONFIG_PATH' is not set.")
    protocol = None
    with open(config_path, encoding="utf-8") as config_file:
        for line in config_file:
            # 跳过空行与 shell/python 风格注释，避免把说明文字当成配置
            line = line.strip()
            if not line or line.startswith(("#", ";")):
                continue
            # 只按第一个 '=' 切分，值里允许再出现 '='
            key, separator, value = line.partition("=")
            if separator and key.strip() == _MEMCACHE_PROTOCOL_KEY:
                # 严格模式下重复键说明配置有歧义，直接报错而不是取其一
                if protocol is not None:
                    raise ValueError(f"MMC_LOCAL_CONFIG_PATH contains duplicate {_MEMCACHE_PROTOCOL_KEY} entries.")
                protocol = value.strip()
                if not reject_duplicates:
                    # Keep first-match semantics for regular device_sdma lazy initialization.
                    return protocol
    return protocol


# HiSparse 依赖 host_tcp 才能与 Memcache 同机共享 Host 内存，启动期显式校验
def require_hisparse_host_tcp() -> None:
    protocol = _get_memcache_protocol(reject_duplicates=True)
    if protocol != "host_tcp":
        raise ValueError(
            f"HiSparse with AscendStore requires {_MEMCACHE_PROTOCOL_KEY}=host_tcp "
            f"in MMC_LOCAL_CONFIG_PATH, got {protocol!r}."
        )


# store.init 返回后后台线程尚未完全就绪，短暂等待可避免首批请求偶发失败
MEMCACHE_THREAD_START_WAIT_S = 0.1
# 单次 GET 的 payload 上限：每次 SDK 调用都会持读租约，必须限制单次搬运字节数
_HISPARSE_GET_MAX_BYTES = 256 * 1024 * 1024

# memfabric (hybm) validates the host Ascend driver against its internal
# minimum-version whitelist at store init time. The Innerversion field is read
# from the driver version.info; a missing or empty file (e.g. a container that
# only mounts driver/lib64) makes that check fail with a misleading
# "driver does not support mf" error, so surface the file path explicitly.
# 中文补充：init 失败时把该路径与解析到的版本一起写进报错，便于排查容器漏挂载
ASCEND_DRIVER_VERSION_INFO_PATH = "/usr/local/Ascend/driver/version.info"


# 校验 MF_DEVICE_UB_QOS：非法值会被 MemCache 静默回退到默认 QoS，
# 因此在进程启动期主动失败，避免线上出现"配置没生效但没人知道"的情况。
def _validate_device_ub_qos() -> None:
    """Validate MF_DEVICE_UB_QOS used by the MemCache store transfers.

    Only integers in [QOS_VALUE_MIN, QOS_VALUE_MAX] are supported; MemCache
    silently falls back to its default QoS on invalid values, so fail fast
    with a clear error instead.
    """
    qos_str = os.getenv("MF_DEVICE_UB_QOS")
    # 未配置或空字符串都视为"不启用显式 QoS"，走 MemCache 默认值
    if qos_str is None or not qos_str.strip():
        return
    # 非整数直接报错，不尝试容错解析
    try:
        qos = int(qos_str)
    except ValueError as e:
        raise ValueError(
            f"Invalid MF_DEVICE_UB_QOS value {qos_str!r}: QoS must be an integer in [{QOS_VALUE_MIN}, {QOS_VALUE_MAX}]."
        ) from e
    # 超出 SDK 支持区间同样拒绝，避免传给驱动后行为未定义
    if not (QOS_VALUE_MIN <= qos <= QOS_VALUE_MAX):
        raise ValueError(
            f"Invalid MF_DEVICE_UB_QOS value {qos}: QoS must be an integer in [{QOS_VALUE_MIN}, {QOS_VALUE_MAX}]."
        )
    # 合法但偏高的值只告警：需要交换机/传输后端一起配置才能真正生效
    if qos > QOS_WARNING_THRESHOLD:
        logger.warning(
            "QoS %d in MF_DEVICE_UB_QOS exceeds %d. "
            "Verify that the transfer backend and switch are configured for this priority.",
            qos,
            QOS_WARNING_THRESHOLD,
        )


# 读取驱动 version.info 的 Innerversion（缺失时退回 Version），仅用于诊断日志与报错提示
def _read_driver_innerversion() -> str | None:
    """Read the Ascend driver Innerversion used by memfabric's whitelist check.

    Returns ``None`` when the version file is missing, empty, or lacks both the
    ``Innerversion`` and ``Version`` fields, which is exactly the situation
    that makes memfabric fail with a misleading "driver does not support mf".
    """
    # 文件不存在（典型：容器只挂了 driver/lib64）直接返回 None，由上层报出路径
    if not os.path.isfile(ASCEND_DRIVER_VERSION_INFO_PATH):
        return None
    innerversion = None
    fallback_version = None
    try:
        with open(ASCEND_DRIVER_VERSION_INFO_PATH, encoding="utf-8", errors="replace") as version_file:
            for line in version_file:
                # 逐行解析 key=value，非键值行（标题/空行）忽略
                key, separator, value = line.strip().partition("=")
                if not separator:
                    continue
                key = key.strip()
                # Innerversion 是 memfabric 认可的主字段，Version 只做兜底
                if key == "Innerversion":
                    innerversion = value.strip() or None
                elif key == "Version":
                    fallback_version = value.strip() or None
    except OSError:
        # 读失败不影响启动，交给 memfabric 自己报错，这里只少一条诊断信息
        return None
    return innerversion or fallback_version


# Memcache 拷贝方向：L=本地（设备侧 buffer）、G=全局池（GVA 目标）、H=Host 内存。
# 数值是 SDK 的线格式，不能重排；put 用 L2G/H2G，get 用 G2L/G2H。
class MmcDirect(Enum):
    COPY_L2G = 0  # 本地 -> 全局池（普通写入）
    COPY_G2L = 1  # 全局池 -> 本地（普通读取）
    COPY_G2H = 2  # 全局池 -> Host（Host 侧读，如 HiSparse）
    COPY_H2G = 3  # Host -> 全局池（Host 侧写）


# =========================================================================
# Layerwise key helpers
# =========================================================================
# The generic layers (worker / scheduler / layout) resolve these functions
# through the backend class; the key strings are wire
# formats shared with deployed clusters: a single character of drift turns
# hits into misses after an upgrade.
# tests/ut/distributed/ascend_store/test_backend.py locks the key formats
# with snapshot assertions.


def make_full_key(
    model_name: str,
    group_id: int,
    block_hash_hex: str,
    head_or_tp_rank: int,
    num_groups: int,
    pp_rank: int = 0,
    pp_size: int = 1,
) -> str:
    """Full-block key for the layerwise transfer.

    Single-group models use the PR #11585 format (model@hash@rank) for
    backward compatibility. Multi-group models include group_id
    (model@group_id@hash@rank) to distinguish groups.
    """
    # PP=1 时不带 @pp 后缀；PP>1 才追加，保持与已部署集群的 key 兼容
    pp_tag = f"@pp{pp_rank}" if pp_size > 1 else ""
    # 多组模型必须把 group_id 编进 key，否则不同 group 的同一 block 会互相覆盖
    if num_groups > 1:
        return f"{model_name}@{group_id}{pp_tag}@{block_hash_hex}@{head_or_tp_rank}"
    # 单组模型沿用 model@hash@rank，升级后旧对象仍可命中
    return f"{model_name}{pp_tag}@{block_hash_hex}@{head_or_tp_rank}"


# 把 kv_connector_extra_config 中的 QoS 注入环境变量，供 memfabric 初始化时读取；
# 显式配置优先于环境里已有的值，冲突时告警而不是静默覆盖。
def _inject_device_ub_qos(extra_config: dict[str, Any] | None) -> None:
    """Inject the QoS from kv_connector_extra_config into MF_DEVICE_UB_QOS.

    The QoS is parsed from the connector's extra_config passed by the pool
    worker; the call is a no-op when no QoS is configured. An explicit
    extra-config value overrides a value already present in the environment.
    """
    qos = parse_qos_from_extra_config(extra_config)
    # 未配置 QoS 时什么都不做，不写环境变量
    if qos is None:
        return
    current = os.getenv("MF_DEVICE_UB_QOS")
    # 仅在已有值且确实不同时告警，避免无意义的日志噪音
    if current is not None and current.strip() and current.strip() != str(qos):
        logger.warning(
            "Overriding MF_DEVICE_UB_QOS=%s with qos=%s from kv_connector_extra_config.",
            current.strip(),
            qos,
        )
    os.environ["MF_DEVICE_UB_QOS"] = str(qos)
    logger.info("Injected MF_DEVICE_UB_QOS=%d from kv_connector_extra_config.", qos)


# 【阅读提示】Memcache 后端：GVA 数据面 + 读租约 + 严格 get。
# 写路径 batch_alloc -> 拷贝 -> add_lease/write_finish；读路径按 GVA 批量拷回。
class MemcacheBackend(Backend):
    # layerwise 使用 GVA 平面：全局虚拟地址本身就是对象身份，读端无需再查布局
    layerwise_data_plane = "gva"

    # 【阅读提示】把"模型/组/PP/PCP/DCP 坐标"绑定成 key 构造函数：
    # 单组还是多组、是否需要独立 DCP 对象、是否用 namespace 隔离旧对象都在这里决定。
    @classmethod
    def bind_layerwise_keys(
        cls,
        *,
        vllm_config: Any,
        kv_cache_config: Any,
        model_name: str,
        use_hybrid: bool,
        grouped_block_size: list[int],
    ) -> LayerwiseKeyBuilder:
        # 组数决定 key 中是否要带 group_id
        num_groups = len(grouped_block_size)
        parallel = vllm_config.parallel_config
        pp_size = parallel.pipeline_parallel_size
        # PCP/DCP 在旧配置对象上可能不存在，用 getattr 兼容为 1
        pcp_size = getattr(parallel, "prefill_context_parallel_size", 1)
        dcp_size = getattr(parallel, "decode_context_parallel_size", 1)
        # 只有 Mamba/recurrent 组按 PCP head 分片，其余组不追加 pcp 坐标
        pcp_sharded_group_ids = get_sharded_mamba_group_ids(kv_cache_config)

        # With TP1 and PCP=DCP, distinct KV owners all have head rank zero.
        # Their GVA payloads start at offset zero: use separate objects instead
        # of the shared-region layout used by standalone TP+DCP. Recurrent
        # states already have separate PCP head-shard keys, not DCP token shards.
        # 中文补充：TP1 时各 owner 的 head rank 与载荷偏移都为 0，共享区域会互相覆盖
        separate_dcp_shards = parallel.tensor_parallel_size == 1 and pcp_size == dcp_size and dcp_size > 1
        groups = kv_cache_config.kv_cache_groups if kv_cache_config is not None else None
        raw_block_sizes = infer_group_block_sizes(1, groups)
        # DCP 会改变 state span：归一化结果与 raw*dcp 不一致说明必须按 DCP 布局隔离
        corrected_state_spans = groups is not None and infer_group_block_sizes(1, groups, dcp_size=dcp_size) != [
            size * dcp_size for size in raw_block_sizes
        ]
        # 只有存在上述歧义时才启用 namespace；否则留空以兼容历史 key
        namespace = (
            _cp_layout_namespace(vllm_config, kv_cache_config, grouped_block_size)
            if separate_dcp_shards or corrected_state_spans
            else ""
        )

        # 后端绑定模型名/组数/PP，调用方只需提供组、block hash、head 与 stage
        def make_key(group: int, block_hash: str, head: int, stage: int) -> str:
            return make_full_key(model_name, group, block_hash, head, num_groups, stage, pp_size)

        return LayerwiseKeyBuilder(
            make_key,
            pp_size,
            pcp_size,
            pcp_sharded_group_ids,
            # 非独立分片时把 dcp_size 记为 1，表示 key 不需要 dcp 坐标
            dcp_size=dcp_size if separate_dcp_shards else 1,
            # 只有非 PCP 分片的组才需要独立的 DCP 分片 key
            dcp_sharded_group_ids=set(range(num_groups)) - pcp_sharded_group_ids if separate_dcp_shards else None,
            # Old objects may contain overwritten shards; never reuse them.
            # 旧对象可能含被覆盖的分片，用 namespace 保证它们永不再命中
            namespace=namespace,
        )

    # 【阅读提示】构造期只做环境校验与 store 创建。device_sdma 协议允许懒初始化，
    # 其它协议必须立即建连，避免驱动/配置错误拖到首个请求才暴露。
    def __init__(
        self,
        parallel_config: ParallelConfig,
        device_id: int | None = None,
        init_bm: bool = True,
        lazy_init: bool = False,
        extra_config: dict[str, Any] | None = None,
    ):
        # 先把 QoS 注入环境再校验，保证 memfabric 读到的就是最终值
        _inject_device_ub_qos(extra_config)
        _validate_device_ub_qos()
        # 未显式指定时用当前 NPU；scheduler 客户端会传入元数据设备号
        self.device_id = torch.npu.current_device() if device_id is None else device_id
        self._init_bm = init_bm
        # 仅 device_sdma 支持懒初始化：调度侧先查元数据，首个 put 再真正建 store
        self._lazy_init = lazy_init and _get_memcache_protocol() == "device_sdma"

        self.store: Any | None = None
        self._store_initialized = False
        # 双检锁保护 ensure_initialized 的并发首次初始化
        self._store_init_lock = threading.Lock()
        # register_buffer 可能早于 store 创建，先暂存 (ptrs, sizes, 是否 checked)
        self._pending_buffers: tuple[list[int], list[int], bool] | None = None
        # 已成功 checked 注册的 Host 区间大小，用于重复注册校验与回滚
        self._checked_buffer_sizes: dict[int, int] = {}

        # 非懒初始化路径在构造期直接建 store
        if not self._lazy_init:
            self.store = self._setup_store()
            self._store_initialized = True

    # 关闭 store 并清空注册记录；之后再 ensure_initialized 会重新建连
    def close(self) -> None:
        if self.store is not None:
            self.store.close()
            self.store = None
            self._store_initialized = False
            self._checked_buffer_sizes.clear()

    # 懒初始化入口：首次真正需要数据面时才建 store，并补做挂起的 buffer 注册
    def ensure_initialized(self):
        # 快路径：已初始化直接返回，不抢锁
        if self._store_initialized:
            return

        with self._store_init_lock:
            # 双检：等锁期间可能已被其它线程完成初始化
            if self._store_initialized:
                return

            logger.info("Initializing Memcache store. device_id=%d", self.device_id)
            self.store = self._setup_store()
            self._store_initialized = True
            # store 就绪后补注册此前挂起的 buffer
            self._register_buffers_if_needed()

    # 创建并初始化 memfabric store；失败时给出可操作的诊断信息
    def _setup_store(self):
        # memcache_hybrid 是可选依赖，延迟导入让未启用该后端的部署仍能加载本模块
        try:
            from memcache_hybrid import DistributedObjectStore  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Please install memcache by following the instructions at "
                "https://gitee.com/ascend/memfabric_hybrid "  # noqa: E501
                "to run vLLM with MemcacheConnector."
            ) from e

        # Scheduler clients are metadata-only. Binding them with set_device()
        # creates an otherwise unnecessary EngineCore NPU context.
        # 中文补充：init_bm=False 的调度客户端只查元数据，不应创建 NPU context
        if self._init_bm:
            self.set_device()
        store = DistributedObjectStore()

        # memfabric validates the host driver version during init. Surface the
        # effective version for diagnosis; the init failure below includes the
        # missing-file and mount hints when validation fails.
        # 记录驱动版本，便于区分"版本不受支持"与"version.info 未挂载"
        driver_version = _read_driver_innerversion()
        if driver_version is not None:
            logger.info("Memcache driver Innerversion=%s", driver_version)

        # init 失败分两类：ValueError 是配置问题，其它异常是环境/依赖问题
        try:
            res = store.init(self.device_id, init_bm=self._init_bm)
        except ValueError as e:
            logger.error("Configuration loading failed. error=%s. Check memcache config and environment.", e)
            raise
        except Exception as exc:
            logger.error("Store initialization failed. error=%s. Check memcache setup and dependencies.", exc)
            raise

        # 返回码非 0 多为驱动版本不满足 memfabric 白名单，或 version.info 缺失/为空
        if res != 0:
            raise RuntimeError(
                f"MemCache (hybm) store initialization failed with return code {res}. "
                "A common cause is an Ascend driver version that does not meet "
                "the memfabric minimum requirement, or a missing/empty driver "
                f"version file at {ASCEND_DRIVER_VERSION_INFO_PATH} "
                f"(detected Innerversion: {driver_version or '<unknown>'}). "
                "Ensure the host Ascend driver directory is mounted into the "
                "container (e.g. -v /usr/local/Ascend/driver:/usr/local/Ascend/driver) "
                "and that the installed driver is supported by memfabric."
            )
        # 等 SDK 后台线程就绪，降低首批请求的偶发失败概率
        time.sleep(MEMCACHE_THREAD_START_WAIT_S)
        return store

    # 调度侧客户端只需要元数据查询，不建 BM、不占设备上下文
    @classmethod
    def create_scheduler_client(cls, parallel_config: ParallelConfig):
        return cls(
            parallel_config,
            device_id=get_scheduler_device_id(parallel_config),
            init_bm=False,
        )

    # 显式初始化（非懒初始化后端或外部调用方使用），已建 store 时幂等
    def init_store(self, init_bm: bool = True):
        if self.store is not None:
            return
        self._init_bm = init_bm
        self.store = self._setup_store()
        self._store_initialized = True
        self._register_buffers_if_needed()

    # 把当前进程绑定到目标 NPU，所有 GVA/DMA 操作都依赖这个设备上下文
    def set_device(self):
        torch.npu.set_device(self.device_id)

    # 严格 get：每个 key 的成败都要报告，部分失败不能被当成整体成功
    strict_get_results = True

    # HiSparse 与 AscendStore 同机部署时，必须使用 host_tcp 传输
    @classmethod
    def validate_hisparse_colocated_config(cls) -> None:
        require_hisparse_host_tcp()

    # 【阅读提示】HiSparse 批量 GET：按目标内存位置选拷贝方向（Host 用 G2H、设备用 G2L），
    # 把 key 切成不超过 _HISPARSE_GET_MAX_BYTES 的批次；结果必须与 key 严格对齐。
    def _get_registered(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]], *, memory_location: MemoryLocation
    ) -> list[int] | None:
        # 每个 key 至少对应一段缓冲，三者长度不一致说明调用方元数据有误
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError("MemCache bulk GET requires one buffer list per key")
        # 懒初始化后 store 可能尚未创建，这里就地触发
        self.ensure_initialized()
        assert self.store is not None
        # 目标在 Host 内存走 G2H，在设备侧走 G2L
        direction = MmcDirect.COPY_G2H if memory_location is MemoryLocation.HOST else MmcDirect.COPY_G2L
        result = []
        begin, batch_bytes = 0, 0
        # Both copy directions acquire read leases per SDK call. Bound each
        # call's payload, and send an indivisible oversized key on its own.
        try:
            # end 取到 len(keys) 用于收尾最后一批；单个 key 超限时单独成批
            for end in range(len(keys) + 1):
                key_bytes = sum(sizes[end]) if end < len(keys) else 0
                if end > begin and (end == len(keys) or batch_bytes + key_bytes > _HISPARSE_GET_MAX_BYTES):
                    # 批次结果按 key 对齐，长度不符即视为 SDK 协议错误
                    result.extend(
                        require_aligned_batch_results(
                            "HiSparse Memcache GET",
                            keys[begin:end],
                            self.store.batch_get_into_layers(
                                keys[begin:end], addrs[begin:end], sizes[begin:end], direction.value
                            ),
                        )
                    )
                    begin, batch_bytes = end, 0
                batch_bytes += key_bytes
            return result
        except Exception:
            # 批量失败整体返回 None，由上层按"未命中"处理并记录日志
            logger.exception("MemCache bulk GET failed for %d keys", len(keys))
            return None

    # 先暂存描述符再按需注册：store 未建好时（懒初始化）会推迟到 ensure_initialized
    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        ptrs, sizes = buffer_arrays(buffers)
        # 只要含 Host buffer，就必须走 checked registration（大小校验 + 失败回滚）
        self._pending_buffers = (ptrs, sizes, any(buffer.memory_location is MemoryLocation.HOST for buffer in buffers))
        self._register_buffers_if_needed()

    # 撤销注册；只有 SDK 返回成功且大小与校验表一致时才清理记录
    def unregister_buffer(self, ptrs: list[int], sizes: list[int]):
        # 成对的 ptr/size 才能定位具体注册区间
        if len(ptrs) != len(sizes):
            raise ValueError(f"ptrs and sizes must have the same length: {len(ptrs)} != {len(sizes)}")
        # store 未初始化时没有任何注册记录需要撤销
        if not self._store_initialized:
            return
        assert self.store is not None
        for ptr, size in zip(ptrs, sizes):
            result = self.store.unregister_buffer(ptr, size)
            if result == 0 and self._checked_buffer_sizes.get(ptr) == size:
                del self._checked_buffer_sizes[ptr]

    # 【阅读提示】设备 buffer 走简单注册；Host buffer 走 checked 注册：
    # 同一地址不允许换大小重复注册，失败时只回滚本次新增区间，避免半注册状态。
    def _register_buffers_if_needed(self):
        # 没有待注册区间或 store 尚未就绪：直接返回，等初始化完成后再来
        if self._pending_buffers is None or not self._store_initialized:
            return
        assert self.store is not None
        ptrs, sizes, check_result = self._pending_buffers
        # 纯设备 buffer：SDK 注册幂等，出错由 SDK 抛出，无需本地回滚
        if not check_result:
            for ptr, size in zip(ptrs, sizes):
                self.store.register_buffer(ptr, size)
            self._pending_buffers = None
            return

        # An SDK success can mean the same range was already registered. Keep
        # earlier successful registrations out of this call's rollback set.
        # 只记录本次新注册成功的区间，回滚时不碰之前已注册的
        registered: dict[int, int] = {}
        try:
            for ptr, size in zip(ptrs, sizes, strict=True):
                previous_size = registered.get(ptr, self._checked_buffer_sizes.get(ptr))
                # 同地址同大小视为已注册，直接跳过
                if previous_size == size:
                    continue
                # 同地址不同大小无法安全覆盖，必须失败
                if previous_size is not None:
                    raise RuntimeError(
                        f"HiSparse MemCache buffer registration failed: already registered with size={previous_size}, "
                        f"requested size={size}."
                    )
                result = self.store.register_buffer(ptr, size)
                if result != 0:
                    raise RuntimeError(f"HiSparse MemCache buffer registration failed: size={size}, result={result}.")
                registered[ptr] = size
        except Exception:
            # 逆序回滚本次已注册区间；回滚失败只记日志，保留原始异常
            for ptr, size in reversed(registered.items()):
                try:
                    result = self.store.unregister_buffer(ptr, size)
                    if result != 0:
                        logger.error("HiSparse MemCache buffer rollback failed: size=%s, result=%s", size, result)
                except Exception:
                    logger.exception("HiSparse MemCache buffer rollback failed: size=%s", size)
            raise
        else:
            # 全部成功后才写入校验表
            self._checked_buffer_sizes.update(registered)
        finally:
            # 无论成败都清空挂起状态，避免下次重复注册
            self._pending_buffers = None

    # 存在性查询；懒初始化且 store 未建时直接按"不存在"返回，不触发建链
    def exists(self, keys: list[str]) -> list[int]:
        if self._lazy_init and not self._store_initialized:
            logger.debug(
                "MemcacheBackend.exists called before store initialization; treating %d keys as missing.",
                len(keys),
            )
            return [0] * len(keys)
        assert self.store is not None
        return self.store.batch_is_exist(keys)

    # 查询 key 的 GVA 元数据；未初始化时返回空列表，语义与"全部未命中"一致
    def batch_get_key_info(self, keys: list[str]) -> list[Any] | None:
        if self._lazy_init and not self._store_initialized:
            logger.debug(
                "MemcacheBackend.batch_get_key_info called before store initialization; "
                "returning empty list for %d keys.",
                len(keys),
            )
            return []
        assert self.store is not None
        # The default layerwise query waits for SSD-to-DRAM rewarm.
        # 默认查询会等待 SSD 回温到 DRAM，因此这里直接复用 SDK 的默认语义
        return self.store.batch_get_key_info(keys)

    # 批量拷入一维 buffer（非分层），默认 G2L；返回逐 key 结果码
    def batch_get_into_buffers(
        self,
        keys: list[str],
        addrs: list[int],
        sizes: list[int],
        direction: int = MmcDirect.COPY_G2L.value,
    ) -> list[int] | None:
        # 懒初始化且 store 未建：报错并提示先 put 触发初始化
        if self._lazy_init and not self._store_initialized:
            logger.error(
                "Failed to get %d keys out of %d. Store is not initialized; "
                "call put() first to trigger initialization.",
                len(keys),
                len(keys),
            )
            logger.debug("Failed to get key details. keys=%s", keys)
            return None
        assert self.store is not None
        try:
            res = self.store.batch_get_into(keys, addrs, sizes, direction)
            # 非 0 都是失败码：聚合去重后记录，结果仍原样返回
            failed_codes = [int(value) for value in res if value != 0]
            failed_count = len(failed_codes)
            if failed_count:
                error_codes = sorted(set(failed_codes))
                logger.error(
                    "Failed to get %d keys out of %d. error_codes=%s. Check key existence and memory state.",
                    failed_count,
                    len(keys),
                    error_codes,
                )
                logger.debug("Failed to get key details. keys=%s, result=%s", keys, res)
            return res
        except Exception as e:
            # 异常统一降级为 None，让上层按未命中处理并重试/回源
            logger.error(
                "Failed to get %d keys out of %d. type=%s, error=%s. Check store state and network.",
                len(keys),
                len(keys),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to get key details. keys=%s", keys)
            return None

    # 可读性判断：只有 size>0 且首个 GVA 有效才算命中；元数据异常按 miss 处理
    def batch_is_readable(self, keys: list[str]) -> list[bool]:
        """Map valid MemCache GVA metadata to the common readability contract."""
        if self._lazy_init and not self._store_initialized:
            return [False] * len(keys)
        key_infos = self.batch_get_key_info(keys)
        # 元数据条数与 key 数不一致说明查询失败，整体视为未命中
        if key_infos is None or len(key_infos) != len(keys):
            logger.error(
                "Memcache readability query failed: expected=%d key infos, got=%s; treating as cache misses",
                len(keys),
                len(key_infos) if key_infos is not None else None,
            )
            return [False] * len(keys)
        readable = []
        for key_info in key_infos:
            # 单个 key 无元数据即未命中
            if key_info is None:
                readable.append(False)
                continue
            try:
                size = int(key_info.size())
                gvas = key_info.gva_list()
                # GVA 为 0 不是有效地址，说明对象尚未真正落盘，不能算可读
                readable.append(size > 0 and bool(gvas) and int(gvas[0]) > 0)
            except (AttributeError, IndexError, TypeError, ValueError) as exc:
                # 元数据结构不对属于协议错误，直接抛出而不是静默 miss
                raise BatchResultShapeError("batch_get_key_info returned invalid key metadata") from exc
        return readable

    # GVA 申请：返回每个 key 的全局虚拟地址；0=失败，UINT64_MAX=SSD 已命中无需写。
    # lease_ttl_ms 在分配时一并设置，保证写入期间对象不被驱逐。
    def batch_alloc(self, keys: list[str], sizes: list[int], lease_ttl_ms: int = 0) -> list[int]:
        """Return GVAs, 0 for allocation failures, and UINT64_MAX for SSD hits."""
        # 懒初始化场景由这里触发首次建 store
        self.ensure_initialized()
        assert self.store is not None
        # SDK 调用的第 3 个位置固定传 1，租约 TTL 放在最后一个参数，顺序不能调换
        return self.store.batch_alloc(keys, sizes, 1, lease_ttl_ms)

    # 读前加租约：防止 get 期间对象被淘汰；返回逐 key 结果码
    def batch_add_lease(self, keys: list[str], lease_ttl_ms: int = 0) -> list[int]:
        assert self.store is not None
        return self.store.batch_add_lease(keys, lease_ttl_ms)

    # 释放租约：读写结束后必须调用，否则对象会一直被租约占住
    def batch_remove_lease(self, keys: list[str]) -> int:
        assert self.store is not None
        return self.store.batch_remove_lease(keys)

    # 写入完成通知：SDK 据此把对象转为可读，并逐 key 核对写入结果码
    def batch_write_finish(self, keys: list[str], results: list[int]) -> list[int]:
        assert self.store is not None
        return self.store.batch_write_finish(keys, results)

    # 读取入口：给了 memory_location 走 Host/Device 自适应批次；否则按设备侧 G2L 拷贝。
    # 返回逐 key 结果码（0=成功），异常返回 None 由上层按未命中处理。
    def get(
        self,
        key: list[str],
        addr: list[list[int]],
        size: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ):
        # HiSparse/Host 场景：交给 _get_registered 做方向选择与分片
        if memory_location is not None:
            return self._get_registered(key, addr, size, memory_location=memory_location)
        # 懒初始化且 store 未建：显式报错并提示先用 put 触发初始化
        if self._lazy_init and not self._store_initialized:
            logger.error(
                "Failed to get %d keys out of %d. Store is not initialized; "
                "call put() first to trigger initialization.",
                len(key),
                len(key),
            )
            logger.debug("Failed to get key details. keys=%s", key)
            return
        assert self.store is not None
        try:
            res = self.store.batch_get_into_layers(key, addr, size, MmcDirect.COPY_G2L.value)
            # 非 0 失败码聚合后记录，结果原样返回给调用方逐 key 判断
            failed_codes = [int(value) for value in res if value != 0]
            failed_count = len(failed_codes)
            if failed_count:
                error_codes = sorted(set(failed_codes))
                logger.error(
                    "Failed to get %d keys out of %d. error_codes=%s. Check key existence and memory state.",
                    failed_count,
                    len(key),
                    error_codes,
                )
                logger.debug("Failed to get key details. keys=%s, result=%s", key, res)
            return res
        except Exception as e:
            # SDK 异常统一返回 None，避免把半成功结果当成完整数据
            logger.error(
                "Failed to get %d keys out of %d. type=%s, error=%s. Check store state and network.",
                len(key),
                len(key),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to get key details. keys=%s", key)
            return None

    # 写入入口：Host 源走 H2G，设备源走 L2G；返回逐 key 成功布尔或整体失败 False
    def put(
        self,
        key: list[str],
        addr: list[list[int]],
        size: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ) -> list[bool] | bool:
        # HiSparse 要求 key/addr/size 严格一一对应，长度不符直接拒绝
        if memory_location is not None and not (len(key) == len(addr) == len(size)):
            logger.error("Invalid HiSparse MemCache PUT metadata: expected one address and size per key")
            return False
        # 懒初始化场景由首次 put 触发建 store
        self.ensure_initialized()
        assert self.store is not None
        try:
            direction = MmcDirect.COPY_H2G if memory_location is MemoryLocation.HOST else MmcDirect.COPY_L2G
            res = self.store.batch_put_from_layers(key, addr, size, direction.value)
            # 显式给出内存位置时结果必须与 key 对齐，否则视为协议错误
            if memory_location is not None:
                res = require_aligned_batch_results("HiSparse Memcache PUT", key, res)
            # 失败码聚合记录；返回是否每个 key 都成功
            failed_codes = [int(value) for value in res if value != 0]
            failed_count = len(failed_codes)
            if failed_count:
                error_codes = sorted(set(failed_codes))
                logger.error(
                    "Failed to put %d keys out of %d. error_codes=%s. Check memory and store capacity.",
                    failed_count,
                    len(key),
                    error_codes,
                )
                logger.debug("Failed to put key details. keys=%s, result=%s", key, res)
                # 懒初始化下首个请求失败是已知行为（DSV4 compress），仅告警
                if self._lazy_init:
                    logger.warning("First DSV4(compress) request failure is expected. This is normal behavior.")
            return [int(value) == 0 for value in res]
        except Exception as e:
            # 写入异常无法确认落盘，整体按失败返回，避免上层误以为已保存
            logger.error(
                "Failed to put %d keys out of %d. type=%s, error=%s. Check store state and memory.",
                len(key),
                len(key),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to put key details. keys=%s", key)
            if self._lazy_init:
                logger.warning("First DSV4(compress) request failure is expected. This is normal behavior.")
            return False

    # 单 key 写入（非批量），返回 SDK 结果码；异常返回 None
    def put_from(
        self,
        key: str,
        addr: int,
        size: int,
        direction: int = MmcDirect.COPY_L2G.value,
    ) -> int | None:
        self.ensure_initialized()
        assert self.store is not None
        try:
            res = self.store.put_from(key, addr, size, direction)
            # 非 0 结果码记录后仍返回给调用方
            if res != 0:
                logger.error(
                    "Failed to put key %s. error_code=%s. Check memory and store capacity.",
                    key,
                    res,
                )
            return res
        except Exception as e:
            logger.error(
                "Failed to put key %s. type=%s, error=%s. Check store state and memory.",
                key,
                type(e).__name__,
                e,
            )
            return None
