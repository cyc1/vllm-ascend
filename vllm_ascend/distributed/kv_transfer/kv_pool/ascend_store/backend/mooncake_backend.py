# Standard
# =============================================================================
# 【源码阅读导读】Mooncake Store 后端
#
# 文件职责：
#   封装 MooncakeDistributedStore：初始化/租户/SSD offload、注册 buffer、
#   batch put/get、layerwise block_key 会话。
#
# 在整体链路中的位置：
#   AscendStore 的默认后端；Scheduler 侧只做元数据查询，Worker 侧持有 Store client。
#
# 阅读顺序 / 关键类：
#   1. 构造与 setup：global_segment_size、tenant、SSD offload；
#   2. register_buffer / exists；
#   3. batch_put_from_multi_buffers / batch_get_into_multi_buffers；
#   4. layerwise：batch_put_session_start / copy / commit。
#
# 关键概念：
#   - block_key：layerwise 数据面按层 key 组织；
#   - preferred_segment / prefer_alloc_in_same_node：数据放置策略；
#   - requires_exists_before_put=True：避免重复写。
#
# 注意：
#   - SSD offload 与 SSD prefetch 是独立开关；
#   - setup 的 API 版本差异用能力探测，不要硬编码版本号。
# =============================================================================

import functools
import json
import os
import threading
from dataclasses import dataclass
from typing import Any, NamedTuple

import regex as re
import torch

# Third Party
from mooncake.store import ReplicateConfig  # type: ignore
from vllm.config import ParallelConfig
from vllm.logger import logger
from vllm.utils.network_utils import get_ip

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_layerwise
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    QOS_VALUE_MAX,
    QOS_VALUE_MIN,
    QOS_WARNING_THRESHOLD,
    Backend,
    BatchResultShapeError,
    parse_qos_from_extra_config,
    require_aligned_batch_results,
    set_scheduler_device,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import LayerwiseKeyBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    BufferDescriptor,
    MemoryLocation,
    buffer_arrays,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import get_sharded_mamba_group_ids
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te
from vllm_ascend.distributed.parallel_state import get_global_rank

# 每个贡献内存的 rank 默认提供 1 GiB 全局段；local buffer 供非 fabric/独立 TE 场景中转。
DEFAULT_GLOBAL_SEGMENT_SIZE = 1073741824  # 1.0 GiB
DEFAULT_LOCAL_BUFFER_SIZE = 1073741824  # 1.0 GiB
# 未配置租户时统一落在 default；租户用于隔离不同实例的同名 key。
DEFAULT_TENANT_ID = "default"
# layerwise 会话依赖的客户端方法；启动时逐个探测，缺任一即判定 Mooncake 版本过旧。
MOONCAKE_LAYERWISE_CLIENT_METHODS = (
    "batch_put_session_start",
    "batch_put_from_multi_buffer_ranges",
    "batch_put_session_end",
    "batch_put_session_revoke",
    "batch_get_session_start",
    "batch_get_into_multi_buffer_ranges",
    "batch_get_session_end",
)
# 全量 key 调试图前缀；仅由 kv_pool_range_debug 开关启用，默认不产生日志。
_KVPOOL_RANGE_DEBUG_PREFIX = "[KVPOOL_RANGE_DEBUG]"


def _emit_whole_key_debug_event(direction: str, key_count: int) -> None:
    # 埋点只记录方向与 key 数量，不输出 key 内容：可定位批量规模又避免泄漏缓存 key。
    try:
        # 开关关闭时直接返回，保证热路径没有额外 JSON 序列化开销。
        if not get_ascend_config().kv_pool_range_debug:
            return
        payload = {
            "event": "whole_key",
            "direction": direction,
            "key_count": int(key_count),
        }
        logger.info("%s %s", _KVPOOL_RANGE_DEBUG_PREFIX, json.dumps(payload, separators=(",", ":")))
    except Exception:
        # 调试埋点失败绝不能影响数据面，因此吞掉所有异常。
        pass


@functools.lru_cache(maxsize=1)
def _mooncake_setup_supports_ssd_offload() -> bool:
    """True when installed Mooncake exposes SSD kwargs on setup() (v0.3.11+)."""
    # lru_cache 保证能力探测每进程只做一次，避免反复 inspect 拖慢启动。
    from mooncake.store import MooncakeDistributedStore  # type: ignore

    setup = MooncakeDistributedStore.setup
    try:
        import inspect

        sig = inspect.signature(setup)
        # 优先看真实签名参数，最可靠。
        return "enable_ssd_offload" in sig.parameters
    except (TypeError, ValueError):
        # pybind11 overloaded bindings often reject inspect.signature
        # 重载绑定无法取签名时退化为查文档字符串，仍能判断参数是否存在。
        doc = setup.__doc__ or ""
        return "enable_ssd_offload" in doc


@functools.lru_cache(maxsize=1)
def _mooncake_exist_options_class() -> type | None:
    """Return ``ExistOptions`` when the installed Mooncake exposes it."""
    # ExistOptions 是 SSD prefetch 的开关载体；必须带 prefetch_to_memory 字段才算可用。
    try:
        from mooncake.store import ExistOptions  # type: ignore

        options = ExistOptions()
        if hasattr(options, "prefetch_to_memory"):
            return ExistOptions
    except Exception:
        # 导入或构造失败一律视为该版本不支持，不向上抛错。
        pass
    return None


@functools.lru_cache(maxsize=1)
def _mooncake_supports_exist_prefetch() -> bool:
    """True when is_exist / batch_is_exist accept ``ExistOptions`` (RFC #2213, kvcache-ai/Mooncake#4272)."""
    # 缓存布尔结论，setup 前的多处判断复用同一次探测结果。
    return _mooncake_exist_options_class() is not None


@functools.lru_cache(maxsize=1)
def _mooncake_setup_has_config_dict() -> bool:
    """True when ``setup()`` has the config-dict overload that takes the prefetch keys (kvcache-ai/Mooncake#4272)."""
    # 只有 config-dict 重载才能透传 enable_ssd_prefetch 等新增键，用文档特征判断。
    try:
        from mooncake.store import MooncakeDistributedStore  # type: ignore

        doc = MooncakeDistributedStore.setup.__doc__ or ""
    except Exception:
        return False
    # 文档不是字符串（如自定义描述符）时无法判断，保守视为不支持。
    if not isinstance(doc, str):
        return False
    return "Supported keys:" in doc and "enable_ssd_prefetch" in doc


def _stringify_setup_cfg(cfg: dict[str, object]) -> dict[str, str]:
    # pybind copies every value through py::str; TryParseBool wants true/false.
    # pybind11 会把值转成 py::str，而布尔必须写成小写 true/false 才能被 TryParseBool 识别。
    out: dict[str, str] = {}
    for key, val in cfg.items():
        # 逐项归一化：bool 写字面量，其余保持 str，避免 Python 的 True/False 被误解析。
        if val is True:
            out[key] = "true"
        elif val is False:
            out[key] = "false"
        else:
            out[key] = str(val)
    return out


class SsdPrefetchConf(NamedTuple):
    """Resolved SSD-prefetch configuration, built once at store setup.

    knobs carries only the throttle keys the user set; the master switch is
    written separately on the config-dict path. use_dict_setup means setup
    must take the config-dict overload, so the store owns its TransferEngine.
    """

    # 在 store setup 阶段一次解析完成，之后只读，避免重复做能力探测。
    enabled: bool
    options: Any | None
    knobs: dict[str, object]
    use_dict_setup: bool

    @classmethod
    def disabled(cls) -> "SsdPrefetchConf":
        # 默认关闭构造：不启用 prefetch 的路径直接复用，避免各处手写空值。
        return cls(enabled=False, options=None, knobs={}, use_dict_setup=False)


# 仅这两个限流参数允许从配置透传；其余行为仍由 Mooncake 自身默认值管理。
_SSD_PREFETCH_KNOB_KEYS = ("ssd_prefetch_cooldown_sec", "ssd_prefetch_dedup_ttl_sec")


def _resolve_ssd_prefetch(config: "MooncakeStoreConfig", contribute_memory: bool) -> SsdPrefetchConf:
    """Resolve prefetch for both requesting clients and local SSD holders.

    A requester needs its own prefetch runtime to find and contact remote SSD
    holders, even when it contributes no segment or local SSD storage. Every
    enabled client must use config-dict setup to initialize that runtime.
    """
    # Only local SSD holders receive throttle overrides. Requesting clients
    # without local SSD offload retain Mooncake's per-client defaults.
    # 只有本地 SSD 持有者接收限流覆盖；纯请求端保留 Mooncake 的每客户端默认。
    knobs: dict[str, object] = {}
    if contribute_memory and config.enable_ssd_offload and _mooncake_supports_exist_prefetch():
        for key in _SSD_PREFETCH_KNOB_KEYS:
            # 只复制显式设置（非 None）的键，未设置则沿用 Mooncake 默认（冷却 5s、去重 30s）。
            value = getattr(config, key, None)
            if value is not None:
                knobs[key] = value

    # 请求端也需要 prefetch 运行时来发现远端 SSD 持有者，所以开关独立于是否贡献内存。
    enabled = bool(getattr(config, "enable_ssd_prefetch", False))
    # 客户端不支持 ExistOptions 时降级关闭并告警，而不是让 setup 深处抛晦涩错误。
    if enabled and not _mooncake_supports_exist_prefetch():
        logger.warning(
            "enable_ssd_prefetch is true, but the installed Mooncake does not support ExistOptions on "
            "batch_is_exist / is_exist (kvcache-ai/Mooncake#4272; concept from RFC #2213). Upgrade Mooncake "
            "to a version that implements this feature. Prefetch will be disabled."
        )
        enabled = False
    # 客户端支持但 setup 没有 config-dict 重载，开关同样无处投递，继续降级。
    elif enabled and not _mooncake_setup_has_config_dict():
        logger.warning(
            "enable_ssd_prefetch is true, but the installed Mooncake setup() has no config-dict overload "
            "to receive it (kvcache-ai/Mooncake#4272). Prefetch will be disabled."
        )
        enabled = False

    # The keyword overload takes neither the knobs nor the master switch;
    # anything undeliverable is dropped rather than crashing setup().
    # 有限流键或主开关时必须走 config-dict；关键字重载收不到这些参数。
    use_dict_setup = bool(knobs or enabled) and _mooncake_setup_has_config_dict()
    if knobs and not use_dict_setup:
        # 无法投递的限流键直接丢弃并告警，保证 setup 仍能成功。
        logger.warning(
            "SSD prefetch knobs are set, but the installed Mooncake setup() has no config-dict overload "
            "to receive them (kvcache-ai/Mooncake#4272). The knobs will be ignored."
        )
        knobs = {}

    options = None
    if enabled:
        # 构造 ExistOptions 并打开 prefetch_to_memory；后续 exists 查询会顺带把 SSD 对象预取到内存。
        logger.info("Mooncake SSD prefetch on exist enabled.")
        options_cls = _mooncake_exist_options_class()
        assert options_cls is not None  # guaranteed by the gates above
        options = options_cls()
        options.prefetch_to_memory = True
    return SsdPrefetchConf(enabled=enabled, options=options, knobs=knobs, use_dict_setup=use_dict_setup)


def _ssd_setup_kwargs(config: "MooncakeStoreConfig") -> dict[str, object]:
    """Keyword args for store.setup(); empty on old Mooncake or when SSD is off."""
    # SSD offload 关闭时不加任何参数，保持对旧版 Mooncake 的兼容。
    if not config.enable_ssd_offload:
        return {}
    # 打开却缺 setup 支持时立即失败：静默忽略会让用户误以为数据已落盘。
    if not _mooncake_setup_supports_ssd_offload():
        raise RuntimeError(
            "mooncake.json has enable_ssd_offload=true, but the installed "
            "Mooncake does not support enable_ssd_offload/ssd_offload_path in "
            "MooncakeDistributedStore.setup(). Upgrade Mooncake to v0.3.11 or "
            "later (see Mooncake ssd-offload.md Step 3A), or set "
            "enable_ssd_offload to false."
        )
    # 路径由 _setup_store 按 rank 拆分后再写入，这里只透传开关与路径。
    kwargs: dict[str, object] = {
        "enable_ssd_offload": config.enable_ssd_offload,
        "ssd_offload_path": config.ssd_offload_path,
    }
    return kwargs


def _validate_store_qos() -> None:
    """Validate the store QoS configured via ASCEND_GLOBAL_RESOURCE_CONFIG.

    KV pool transfers go through the Mooncake store, whose HIXL QoS comes from
    the ``store.comm_resource_config.qos`` field. The top-level
    ``comm_resource_config.qos`` belongs to other HIXL users and is not
    validated here. Only integers in [QOS_VALUE_MIN, QOS_VALUE_MAX] are
    supported; an invalid value fails fast with a clear error instead of an
    obscure failure inside the transfer engine.
    """
    # QoS 只认 store.comm_resource_config.qos；顶层同名字段属于其他 HIXL 使用者，不在此校验。
    config_str = os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG")
    # 未配置环境变量则无事可做。
    if not config_str:
        return
    try:
        config = json.loads(config_str)
    except json.JSONDecodeError as e:
        # 非法 JSON 立即报错并给出示例，避免传输阶段才出现难查的异常。
        raise ValueError(
            f"ASCEND_GLOBAL_RESOURCE_CONFIG is not valid JSON: {e}. "
            'Expected e.g. \'{"store": {"comm_resource_config": {"qos": 3}}}\'.'
        ) from e
    # 逐层检查类型：任一层不是 dict 都视为未配置，保持对旧配置的宽松兼容。
    if not isinstance(config, dict):
        return
    store_config = config.get("store")
    if not isinstance(store_config, dict):
        return
    comm_resource_config = store_config.get("comm_resource_config")
    if not isinstance(comm_resource_config, dict) or "qos" not in comm_resource_config:
        return
    qos = comm_resource_config["qos"]
    # bool 是 int 子类必须排除；越界值在启动期失败，而不是落到引擎内部才报错。
    if isinstance(qos, bool) or not isinstance(qos, int) or not (QOS_VALUE_MIN <= qos <= QOS_VALUE_MAX):
        raise ValueError(
            f"Invalid store QoS {qos!r} in ASCEND_GLOBAL_RESOURCE_CONFIG "
            f"(store.comm_resource_config.qos): QoS must be an integer in "
            f"[{QOS_VALUE_MIN}, {QOS_VALUE_MAX}]."
        )
    # 超过告警阈值只提示不阻断：真正是否支持取决于传输后端与交换机配置。
    if qos > QOS_WARNING_THRESHOLD:
        logger.warning(
            "QoS %d in ASCEND_GLOBAL_RESOURCE_CONFIG (store.comm_resource_config.qos) exceeds %d. "
            "Verify that the transfer backend and switch are configured for this priority.",
            qos,
            QOS_WARNING_THRESHOLD,
        )


def _inject_store_qos(extra_config: dict[str, Any] | None) -> None:
    """Inject the QoS from kv_connector_extra_config into the
    ``store.comm_resource_config.qos`` field of ASCEND_GLOBAL_RESOURCE_CONFIG.

    The QoS is parsed from the connector's extra_config passed by the pool
    worker; the call is a no-op when no qos is configured. Merges into the
    existing config so other HIXL fields (protocol_desc, listen_port, ...)
    are preserved. An explicit extra-config value overrides a qos already
    present in the environment.
    """
    # 未在 extra_config 设置 qos 时完全不动环境变量，避免干扰既有配置。
    qos = parse_qos_from_extra_config(extra_config)
    if qos is None:
        return
    # 读取并解析现有 JSON；空白字符串按空对象处理。
    config_str = os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG")
    config: dict[str, Any] = {}
    if config_str is not None and config_str.strip():
        try:
            config = json.loads(config_str)
        except json.JSONDecodeError as e:
            # 非法 JSON 直接报错，避免把坏配置继续传给 Mooncake。
            raise ValueError(
                f"ASCEND_GLOBAL_RESOURCE_CONFIG is not valid JSON: {e}. "
                'Expected e.g. \'{"store": {"comm_resource_config": {"qos": 3}}}\'.'
            ) from e
        # 顶层必须是 JSON 对象，否则后续 setdefault 会破坏其他 HIXL 字段。
        if not isinstance(config, dict):
            raise ValueError(
                "ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object when qos_priority "
                "is set in kv_connector_extra_config."
            )
    # 逐层 setdefault 并校验类型，保留 protocol_desc、listen_port 等已有字段。
    store_config = config.setdefault("store", {})
    if not isinstance(store_config, dict):
        raise ValueError("The 'store' field of ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object.")
    comm_resource_config = store_config.setdefault("comm_resource_config", {})
    if not isinstance(comm_resource_config, dict):
        raise ValueError(
            "The 'store.comm_resource_config' field of ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object."
        )
    # extra_config 显式值优先于环境变量中的 qos；发生覆盖时告警说明来源。
    existing_qos = comm_resource_config.get("qos")
    if existing_qos is not None and existing_qos != qos:
        logger.warning(
            "Overriding store.comm_resource_config.qos=%s from ASCEND_GLOBAL_RESOURCE_CONFIG "
            "with qos=%s from kv_connector_extra_config.",
            existing_qos,
            qos,
        )
    comm_resource_config["qos"] = qos
    # 写回环境变量，因为 Mooncake setup 从这里读取全局资源配置。
    os.environ["ASCEND_GLOBAL_RESOURCE_CONFIG"] = json.dumps(config)
    logger.info(
        "Injected store.comm_resource_config.qos=%d from kv_connector_extra_config into ASCEND_GLOBAL_RESOURCE_CONFIG.",
        qos,
    )


class MooncakeBackend(Backend):
    # Mooncake 的 layerwise 走 block_key 数据面：按层 key 建立会话，而不是直接传 GVA。
    layerwise_data_plane = "block_key"
    # fence 后仍允许 8 个发送批次在途，在排空确定性与流水线吞吐之间折中。
    LAYERWISE_SEND_FENCE_BACKLOG = 8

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
        # key 编码依赖并行拓扑，必须在 store 客户端创建前确定，因此做成 classmethod。
        parallel = vllm_config.parallel_config
        cache_config = getattr(vllm_config, "cache_config", None)

        def parallel_size(name: str) -> int:
            # 容错读取并行度：缺失或非 int 一律按 1，避免 bool/None 参与后续算术。
            value = getattr(parallel, name, 1)
            return value if isinstance(value, int) and not isinstance(value, bool) else 1

        pcp_size = parallel_size("prefill_context_parallel_size")
        dcp_size = parallel_size("decode_context_parallel_size")
        # PCP 与 DCP 对 KV 的切分方式不同，同时开启会让同一 block 的 key 无法唯一映射。
        if pcp_size > 1 and dcp_size > 1:
            raise ValueError(
                "Mooncake block-key layerwise supports PCP or DCP, not both; unsupported "
                f"prefill_context_parallel_size={pcp_size}, decode_context_parallel_size={dcp_size}"
            )
        # DCP 下 KVPP 的按层分片与 block_key 布局冲突，配置阶段直接拒绝。
        if dcp_size > 1 and (getattr(vllm_config, "additional_config", None) or {}).get("enable_kvpp", False):
            raise ValueError("Mooncake layerwise DCP does not support enable_kvpp layer-sharded caches")
        if dcp_size > 1:
            # DCP 需要校验 group 划分与 key 维度，避免跨 rank 的 block 边界重叠。
            mooncake_layerwise.validate_dcp_groups(kv_cache_config)
            model_config = getattr(vllm_config, "model_config", None)
            # MLA 只有 1 个逻辑 KV head；非 MLA 取模型真实 head 总数。
            num_kv_heads = (
                1
                if getattr(model_config, "use_mla", False)
                else int(getattr(model_config, "get_total_num_kv_heads", lambda: 1)())
            )
            tp_size = parallel.tensor_parallel_size
            # put_step 是 TP 内每步可覆盖的 head 数；小于 DCP 说明当前拓扑无法按 block 拼齐。
            put_step = tp_size // num_kv_heads if num_kv_heads < tp_size else 1
            if put_step < dcp_size:
                raise ValueError(
                    "Mooncake layerwise DCP requires put_step >= decode_context_parallel_size; got "
                    f"put_step={put_step}, num_kv_heads={num_kv_heads}, "
                    f"tensor_parallel_size={tp_size}, decode_context_parallel_size={dcp_size}."
                )
            # prefix_match_unit 会改变 block 边界，与 DCP 的 key 布局不兼容。
            if getattr(cache_config, "prefix_match_unit", None) is not None:
                raise ValueError("Mooncake layerwise DCP does not support prefix_match_unit.")
        # PP 需要额外的 stage 校验，确保同一层 key 在各 pipeline stage 间不冲突。
        mooncake_layerwise.validate_pp_groups(kv_cache_config, parallel)
        # 拓扑命名空间隔离不同 TP/PP/CP 布局，防止跨实例误命中。
        namespace = mooncake_layerwise.layerwise_topology_namespace(vllm_config, kv_cache_config)
        pp_size = parallel.pipeline_parallel_size
        pcp_sharded_group_ids = get_sharded_mamba_group_ids(kv_cache_config)
        if pp_size > 1:
            # PP>1 时打印 block size 与分组签名，便于排查各 stage 的 key 不一致。
            logger.info(
                "Mooncake PP namespace=%s rank=%d pp_size=%d config_block_size=%s group_block_sizes=%s",
                namespace,
                parallel.rank,
                pp_size,
                vllm_config.cache_config.block_size,
                [mooncake_layerwise.group_block_size_signature(g) for g in kv_cache_config.kv_cache_groups]
                if kv_cache_config is not None
                else [],
            )
        if use_hybrid:
            # 混合 KV cache 每个 group 的 block size 不同，key 必须带 group 与 head 维度。
            layout = mooncake_layerwise.hybrid_layout_id(
                kv_cache_config, parallel.tensor_parallel_size, namespace=namespace
            )
            # 转成 tuple 固定顺序，供下方闭包按 group 下标取 block size。
            block_sizes = tuple(grouped_block_size)

            def make_key(group: int, block_hash: str, head: int, stage: int) -> str:
                # 按 group 取各自 block size，PP 时附加 stage，保证跨 stage 的 key 唯一。
                return mooncake_layerwise.hybrid_block_key(
                    model_name,
                    layout,
                    group,
                    block_sizes[group],
                    block_hash,
                    head,
                    pp_rank=stage if pp_size > 1 else None,
                )

            return LayerwiseKeyBuilder(make_key, pp_size, pcp_size, pcp_sharded_group_ids, dcp_size)

        def make_single_group_key(group: int, block_hash: str, head: int, stage: int) -> str:
            # 单 group 模型用稳定命名；namespace 隔离拓扑，PP 时附加 stage。
            return mooncake_layerwise.make_block_key(model_name, block_hash, head, namespace=namespace, pp_rank=stage)

        return LayerwiseKeyBuilder(make_single_group_key, pp_size, pcp_size, pcp_sharded_group_ids, dcp_size)

    @classmethod
    def send_fence_backlog(cls) -> int:
        # 覆盖基类默认 0，保留少量在途批次以维持 layerwise 流水线吞吐。
        return cls.LAYERWISE_SEND_FENCE_BACKLOG

    def __init__(
        self,
        parallel_config: ParallelConfig,
        lazy_init: bool = False,
        contribute_memory: bool = True,
        extra_config: dict[str, Any] | None = None,
    ):
        # 配置来自 MOONCAKE_CONFIG_PATH；这里只解析，不建连。
        self.parallel_config = parallel_config
        self.config = MooncakeStoreConfig.load_from_env()
        # 本后端只处理 ascend 协议；其他协议（TCP/RDMA 等）应由对应后端实现。
        if self.config.protocol != "ascend":
            raise NotImplementedError(f"MooncakeBackend does not support protocol {self.config.protocol!r}.")
        # 先把 extra_config 的 QoS 合并进全局配置再校验，保证非法值在构造期暴露。
        _inject_store_qos(extra_config)
        _validate_store_qos()
        # 记录当前 NPU，后续 setup 与 buffer 注册都绑定到这张卡。
        self.device_id = torch.npu.current_device()

        # store 句柄与本地 segment 名在 setup 成功后才有意义。
        self.store: Any | None = None
        self.local_seg: str | None = None
        # fabric mem 是统一内存地址直传模式，仅 800 I/T A3 系列支持。
        self._use_fabric_mem = os.getenv("ASCEND_ENABLE_USE_FABRIC_MEM", "0") == "1"
        # ASCEND_GLOBAL_RESOURCE_CONFIG: dual-protocol / RoCE Store path where the store
        # operates independently of the global transfer engine; setup goes through store
        # and buffers are registered via store.register_buffer() instead of global_te.
        # 配了全局资源配置且未开 fabric mem 时，store 自持传输引擎，buffer 走 store.register_buffer。
        self._use_store_independent_te = bool(os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG")) and not self._use_fabric_mem
        # 只有 fabric mem 才需要延迟到设备就绪后再建 store；其他路径构造期即初始化。
        self._lazy_init = lazy_init and self._use_fabric_mem
        # 调度客户端为 False：不能注册 SSD/全局段，否则会污染容量统计。
        self._contribute_memory = contribute_memory
        # 懒初始化需要幂等，用标志位 + 锁保护并发首调。
        self._store_initialized = False
        self._store_init_lock = threading.Lock()
        self._prefetch_conf = SsdPrefetchConf.disabled()

        # 非懒初始化路径在构造期完成 setup，失败直接把异常抛给调用方。
        if not self._lazy_init:
            self.store = self._setup_store()
            self._store_initialized = True

    def ensure_initialized(self):
        # 快路径无锁返回，避免每次数据面调用都抢锁。
        if self._store_initialized:
            return

        with self._store_init_lock:
            # 双检锁：并发首调只有一个线程真正 setup，其余等待后直接复用。
            if self._store_initialized:
                return

            # 初始化前打印 metadata server，便于定位连不上 master 的问题。
            logger.info("Initializing Mooncake store. metadata_server=%s", self.config.metadata_server)
            self.store = self._setup_store()
            self._store_initialized = True

    def _setup_store(self):
        # mooncake 是可选依赖，缺失时给出明确安装指引而不是裸 ImportError 栈。
        try:
            from mooncake.store import MooncakeDistributedStore  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Please install mooncake by following the instructions at "
                "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "  # noqa: E501
                "to run vLLM with MooncakeConnector."
            ) from e

        # setup 前先绑定设备，确保 TransferEngine 在正确的 NPU 上初始化。
        self.set_device()
        store = MooncakeDistributedStore()
        # 本机 IP 作为 store 客户端标识；多网卡场景由 get_ip 选择。
        local_hostname = get_ip()
        # Resolve prefetch once; everything below reads self._prefetch_conf.
        # prefetch 只解析一次，后续所有 setup 分支统一读 self._prefetch_conf。
        self._prefetch_conf = _resolve_ssd_prefetch(self.config, self._contribute_memory)
        # Scheduler-only clients must not register SSD storage with Mooncake,
        # which would inflate the active client count and reported SSD usage.
        # 调度客户端不注册 SSD：否则会虚增活跃客户端数与 SSD 使用量统计。
        ssd_kwargs = _ssd_setup_kwargs(self.config) if self._contribute_memory else {}
        # Each rank that contributes memory to the pool uses its own SSD
        # directory to avoid bucket file collisions. Key by the globally unique
        # rank so that DP/TP/PP/CP replicas never share a directory (dense and
        # MoE alike); only ranks that contribute memory need an offload dir.
        if ssd_kwargs and ssd_kwargs.get("ssd_offload_path"):
            # 每个贡献内存的 rank 用独立 SSD 目录，避免 bucket 文件互相覆盖。
            global_rank = get_global_rank(self.parallel_config)
            # 按全局 rank 命名，DP/TP/PP/CP 副本都不会共享同一路径。
            rank_path = os.path.join(str(ssd_kwargs["ssd_offload_path"]), f"rank_{global_rank}")
            try:
                os.makedirs(rank_path, exist_ok=True)
            except OSError as e:
                # 目录建不出来后续 SSD 写入必然失败，这里直接终止启动。
                raise RuntimeError(f"Failed to create per-rank SSD offload directory: {rank_path!r} ({e})")
            ssd_kwargs["ssd_offload_path"] = rank_path
        # The config-dict overload (needed to forward knobs) cannot share the
        # global TransferEngine; the keyword path keeps shared-TE mode.
        # config-dict 重载才能透传 prefetch 参数，但无法共享全局 TransferEngine，故按需二选一。
        if self._prefetch_conf.use_dict_setup:
            ret = self._setup_store_config_dict(store, local_hostname, ssd_kwargs)
        else:
            ret = self._setup_store_kwargs(store, local_hostname, ssd_kwargs)

        # setup 返回非 0 表示建连失败（配置或网络问题），记录 ret 与 metadata server 后终止。
        if ret != 0:
            msg = "Initialize mooncake failed."
            logger.error(
                "Initialize mooncake failed. ret=%d, metadata_server=%s. Check mooncake config and network.",
                ret,
                self.config.metadata_server,
            )
            raise RuntimeError(msg)
        # 独立 TE 且偏好本段时，向 store 查询实际 hostname 作为首选 segment，提升本地命中率。
        if self._use_store_independent_te and self._contribute_memory and self.config.preferred_segment:
            get_hostname = getattr(store, "get_hostname", None)
            if get_hostname is not None:
                configured_segment = get_hostname()
                if configured_segment:
                    self.local_seg = configured_segment
                    logger.info("Mooncake preferred segment for store worker: %s", self.local_seg)
        if ssd_kwargs:
            # 只有真正传了 SSD 参数才打印 offload 路径，避免日志误导。
            logger.info(
                "Mooncake SSD offload enabled (Mode A): path=%s",
                ssd_kwargs["ssd_offload_path"],
            )
        logger.info("Mooncake tenant_id=%s", self.config.tenant_id)
        return store

    def _setup_store_config_dict(
        self,
        store: Any,
        local_hostname: str,
        ssd_kwargs: dict[str, object],
    ) -> int:
        """setup(config) path. The store owns its TransferEngine."""
        # dict 路径下 store 自建 TransferEngine，本地段名直接使用 hostname。
        self.local_seg = local_hostname
        # Buffer sizing matches the keyword path: a local buffer only when this
        # process contributes memory outside fabric-mem / store-independent-TE mode.
        # buffer 大小与关键字路径一致：只有贡献内存且非 fabric/独立 TE 时才分配 local buffer。
        setup_cfg: dict[str, object] = {
            "local_hostname": local_hostname,
            "metadata_server": self.config.metadata_server,
            "global_segment_size": self.config.global_segment_size if self._contribute_memory else 0,
            "local_buffer_size": (
                self.config.local_buffer_size
                if self._contribute_memory and not self._use_fabric_mem and not self._use_store_independent_te
                else 0
            ),
            "protocol": self.config.protocol,
            "rdma_devices": self.config.device_name or "",
            "master_server_addr": self.config.master_server_address,
        }
        # 非默认租户才显式传入，降低旧版本不认识该键的风险。
        if self.config.tenant_id != DEFAULT_TENANT_ID:
            setup_cfg["tenant_id"] = self.config.tenant_id
        # SSD 开关与路径必须成对写入；路径已在 _setup_store 中按 rank 拆分。
        if ssd_kwargs:
            setup_cfg["enable_ssd_offload"] = True
            setup_cfg["ssd_offload_path"] = ssd_kwargs["ssd_offload_path"]
        # 先合并限流键，再单独写主开关，避免 knobs 中的同名键覆盖 enable_ssd_prefetch。
        setup_cfg.update(self._prefetch_conf.knobs)
        if self._prefetch_conf.enabled:
            setup_cfg["enable_ssd_prefetch"] = True
        # pybind 需要纯字符串字典，统一转换后再调用 setup。
        cfg_str = _stringify_setup_cfg(setup_cfg)
        logger.info(
            "Mooncake store.setup(config) enable_ssd_prefetch=%s",
            cfg_str.get("enable_ssd_prefetch", "false"),
        )
        # 返回码交给 _setup_store 统一判断。
        return store.setup(cfg_str)

    def _setup_store_kwargs(
        self,
        store: Any,
        local_hostname: str,
        ssd_kwargs: dict[str, object],
    ) -> int:
        # 关键字重载只能收显式参数；prefetch 中无法投递的键已在解析阶段丢弃。
        setup_kwargs = dict(ssd_kwargs)
        setup_kwargs.update(self._prefetch_conf.knobs)
        # 非默认租户才传入，避免旧客户端收到不认识的参数。
        if self.config.tenant_id != DEFAULT_TENANT_ID:
            setup_kwargs["tenant_id"] = self.config.tenant_id
        # Scheduler clients only query the master. rpc_only skips TransferEngine
        # init, so this process does not AdxlEngine::Initialize on the replica's
        # first NPU. A shared or store-owned ascend engine stays alive across
        # worker sleep and exhausts HCCL streams during training.
        # 调度客户端用 rpc_only：跳过 TransferEngine 初始化，避免在副本首张 NPU 上建 AdxlEngine。
        # 共享或 store 自持的 ascend 引擎在 worker sleep 期间不释放，会耗尽 HCCL stream。
        if not self._contribute_memory:
            self.local_seg = local_hostname
            return store.setup(
                local_hostname=self.local_seg,
                metadata_server=self.config.metadata_server,
                global_segment_size=0,
                local_buffer_size=0,
                protocol="rpc_only",
                rdma_devices="",
                master_server_addr=self.config.master_server_address,
                **setup_kwargs,
            )
        # ASCEND_ENABLE_USE_FABRIC_MEM: Enable unified memory address direct transmission scheme
        # and only can be used for 800 I/T A3 series.
        # Required supporting hardware versions are as follows:
        # ASCEND_GLOBAL_RESOURCE_CONFIG takes the same store-independent-TE setup path as fabric-mem.
        # 仅当既非 fabric mem 也非 store 独立 TE 时，才走全局 TransferEngine 的普通路径。
        if not self._use_fabric_mem and not self._use_store_independent_te:
            # 普通模式复用全局 TransferEngine，用其 RPC 端口拼出 local segment 名，实现同机共享。
            transfer_engine = global_te.get_transfer_engine(local_hostname, device_name=None)
            self.local_seg = local_hostname + ":" + str(transfer_engine.get_rpc_port())
            # 把引擎句柄交给 store，数据面与全局 TE 共用同一套注册内存。
            return store.setup(
                local_hostname=self.local_seg,
                metadata_server=self.config.metadata_server,
                global_segment_size=self.config.global_segment_size if self._contribute_memory else 0,
                local_buffer_size=self.config.local_buffer_size if self._contribute_memory else 0,
                protocol=self.config.protocol,
                rdma_devices=self.config.device_name,
                master_server_addr=self.config.master_server_address,
                engine=transfer_engine.get_engine(),
                **setup_kwargs,
            )
        # fabric/独立 TE 路径只需 hostname；local buffer 必须为 0，由统一地址模型直接寻址。
        self.local_seg = local_hostname
        return store.setup(
            local_hostname=self.local_seg,
            metadata_server=self.config.metadata_server,
            global_segment_size=self.config.global_segment_size if self._contribute_memory else 0,
            local_buffer_size=0,
            protocol=self.config.protocol,
            rdma_devices=self.config.device_name,
            master_server_addr=self.config.master_server_address,
            **setup_kwargs,
        )

    @classmethod
    def create_scheduler_client(cls, parallel_config: ParallelConfig):
        # 调度客户端只查元数据：先绑定设备，再以 contribute_memory=False 构造。
        set_scheduler_device(parallel_config)
        return cls(parallel_config, contribute_memory=False)

    def set_device(self):
        # 从保存的设备号恢复上下文，适配多线程/多进程切换。
        torch.npu.set_device(self.device_id)

    @classmethod
    def validate_hisparse_colocated_config(cls) -> None:
        # Closing the client after the SDK reports a timeout cannot protect a
        # pool allocation that the master has already made available for reuse.
        # HiSparse 与 Mooncake 同机部署禁用：超时 PUT 可能覆盖他人池对象（Mooncake#4491）。
        raise ValueError(
            "HiSparse with Mooncake is disabled because a timed-out PUT can overwrite another pool object "
            "(kvcache-ai/Mooncake#4491). Set backend=memcache and configure the host_tcp protocol."
        )

    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        # Host 池区间不能交给 Mooncake：其 DMA 只接受 Device 地址，误传会越界写。
        if any(buffer.memory_location is MemoryLocation.HOST for buffer in buffers):
            raise ValueError("Mooncake does not support Host pool buffers")
        # 描述符只在 SDK 边界展开成地址/长度两个平行数组。
        ptrs, sizes = buffer_arrays(buffers)
        # store 自持引擎或 dict setup 时，buffer 必须注册到 store 自己的引擎。
        if self._use_store_independent_te or self._prefetch_conf.use_dict_setup:
            assert self.store is not None
            for ptr, size in zip(ptrs, sizes):
                # 逐个注册并检查返回码；失败只记录不抛，避免单个坏区间拖垮整个启动。
                ret = self.store.register_buffer(ptr, size)
                if ret != 0:
                    logger.error(
                        "Failed to register buffer via store: ptr=%s, length=%s, ret=%s",
                        ptr,
                        size,
                        ret,
                    )
        # fabric mem 无需 global_te 注册，因此条件排除它；剩余普通模式走全局 TE。
        elif not self._use_fabric_mem:
            # 普通模式注册到全局 TransferEngine；先确保引擎已按本机 IP 初始化。
            local_hostname = get_ip()
            global_te.get_transfer_engine(local_hostname, device_name=None)
            # 批量注册，减少逐区间调用开销。
            global_te.register_buffer(ptrs, sizes)

    def exists(self, keys: list[str]) -> list[int]:
        # 懒初始化尚未触发时不能建连，按“全部缺失”返回，让上层走正常保存路径。
        if self._lazy_init and not self._store_initialized:
            logger.debug(
                "MooncakeBackend.exists called before store initialization; treating %d keys as missing.",
                len(keys),
            )
            return [0] * len(keys)
        # 到这里 store 已初始化；断言明确不变量，避免静默访问 None。
        assert self.store is not None
        # 开启 prefetch 时传 ExistOptions，查询同时把 SSD 对象预取到内存。
        if self._prefetch_conf.enabled and self._prefetch_conf.options is not None:
            return self.store.batch_is_exist(keys, self._prefetch_conf.options)
        # 否则走原生批量查询，返回逐 key 的 0/1。
        return self.store.batch_is_exist(keys)

    def remove_all(self) -> None:
        """Delete every object on the Mooncake master. The client stays open."""
        # store 未初始化时没有对象可删，直接返回。
        if not self._store_initialized or self.store is None:
            return
        # force=True 删除 master 上所有对象；负返回值表示失败，必须上抛。
        removed_count = self.store.remove_all(force=True)
        if removed_count < 0:
            raise RuntimeError(f"Mooncake remove_all failed with code {removed_count}")

    def batch_is_readable(self, keys: list[str]) -> list[bool]:
        """Map committed Mooncake objects to the common readability contract."""
        # Mooncake 中已 commit 的对象即 exists=1，因此直接把 exists 结果映射为可读性。
        states = require_aligned_batch_results("batch_is_exist", keys, self.batch_is_exist(keys))
        # 只接受 0/1；其他状态说明客户端返回了非预期协议，按契约错误处理。
        if any(state not in (0, 1) for state in states):
            raise BatchResultShapeError("batch_is_exist returned states other than 0 or 1")
        return [state == 1 for state in states]

    def _build_replicate_config(self) -> ReplicateConfig:
        # 每个 put/会话复用同一份副本配置，决定数据落在哪个 segment 以及是否同节点优先。
        config = ReplicateConfig()
        # 配置了 preferred_segment 时优先写本 rank 的段，减少跨节点流量。
        if self.config.preferred_segment:
            config.preferred_segment = self.local_seg
        # 同节点优先分配可降低时延，最终仍受 master 放置策略约束。
        config.prefer_alloc_in_same_node = self.config.prefer_alloc_in_same_node
        return config

    def validate_layerwise_support(self) -> None:
        """Fail before serving traffic when the installed client is too old."""
        # 先确保 store 已建连，否则无法探测客户端方法。
        self.ensure_initialized()
        # 逐个检查 layerwise 会话方法是否存在且可调用；缺一个就说明客户端版本过旧。
        missing_methods = [
            method_name
            for method_name in MOONCAKE_LAYERWISE_CLIENT_METHODS
            if self.store is None or not callable(getattr(self.store, method_name, None))
        ]
        if missing_methods:
            # 启动期失败优于运行中首个请求才报 AttributeError。
            raise RuntimeError(
                "Mooncake layerwise requires a client containing the session/range APIs "
                "from Mooncake PR #2881. Missing methods: " + ", ".join(missing_methods)
            )

    def _call_layerwise_batch(self, operation: str, keys: list[str], *args: object) -> list[int]:
        # 所有 layerwise 会话接口共用：确保初始化、方法存在，并统一校验返回码形状。
        self.ensure_initialized()
        # 懒初始化失败时 store 可能仍为 None，这里给出明确错误。
        if self.store is None:
            raise RuntimeError(f"Mooncake store is unavailable for {operation}")
        method = getattr(self.store, operation, None)
        # 客户端缺方法时直接报错，避免调用到 None。
        if not callable(method):
            raise RuntimeError(f"Mooncake client does not support {operation}")
        # 返回结果必须是每 key 一个 int，否则调用方无法继续。
        return require_aligned_batch_results(operation, keys, method(*args))

    def batch_put_start(self, keys: list[str], sizes: list[int]) -> list[int]:
        # 开启写会话：keys 为会话 key，sizes 为每 key 预留字节数，config 决定副本放置。
        return self._call_layerwise_batch(
            "batch_put_session_start",
            keys,
            keys,
            sizes,
            self._build_replicate_config(),
        )

    def batch_copy_put(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_dst_offsets: list[list[int]],
    ) -> list[int]:
        # 在已开启的写会话内拷贝：三层列表按 key 对齐，dst_offsets 是会话内偏移。
        return self._call_layerwise_batch(
            "batch_put_from_multi_buffer_ranges",
            keys,
            keys,
            all_buffers,
            all_sizes,
            all_dst_offsets,
        )

    def batch_commit(self, keys: list[str]) -> list[int]:
        # 提交写会话使对象可读；逐 key 状态 0 表示发布成功。
        return self._call_layerwise_batch("batch_put_session_end", keys, keys)

    def batch_revoke(self, keys: list[str]) -> list[int]:
        # 撤销未提交的会话并释放预留，失败路径必须调用，避免资源泄漏。
        return self._call_layerwise_batch("batch_put_session_revoke", keys, keys)

    def batch_get_start(self, keys: list[str]) -> list[int]:
        # 开启读会话并加读租约，锁定源对象防止读取过程中被淘汰。
        return self._call_layerwise_batch("batch_get_session_start", keys, keys)

    def batch_copy_get(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_src_offsets: list[list[int]],
    ) -> list[int]:
        # 与 put 相反：从会话源区间读入本地 buffers，src_offsets 是对象内偏移。
        return self._call_layerwise_batch(
            "batch_get_into_multi_buffer_ranges",
            keys,
            keys,
            all_buffers,
            all_sizes,
            all_src_offsets,
        )

    def batch_get_end(self, keys: list[str]) -> int:
        # 结束读会话并释放租约，返回单个聚合状态码而非逐 key 结果。
        self.ensure_initialized()
        if self.store is None:
            raise RuntimeError("Mooncake store is unavailable for batch_get_session_end")
        method = getattr(self.store, "batch_get_session_end", None)
        if not callable(method):
            raise RuntimeError("Mooncake client does not support batch_get_session_end")
        return int(method(keys))

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ) -> list[bool] | bool:
        # Host 源区间不支持：Mooncake 的批量写只接受 Device 地址。
        if memory_location is MemoryLocation.HOST:
            raise ValueError("Mooncake does not support Host pool transfers")
        # 懒初始化后端在首次 put 时才建 store，因此这里必须先确保初始化。
        self.ensure_initialized()
        assert self.store is not None
        try:
            # 复用副本配置，避免每个 key 重复构造。
            config = self._build_replicate_config()
            _emit_whole_key_debug_event("put", len(keys))
            # 一次批量写多个 key；返回逐 key 返回码，负值表示该 key 失败。
            res = self.store.batch_put_from_multi_buffers(keys, addrs, sizes, config)
            # 只把负返回码当失败；0 或正值都视为成功，正值含义由客户端定义。
            failed_codes = [int(value) for value in res if value < 0]
            failed_count = len(failed_codes)
            if failed_count:
                # 记录去重后的错误码，便于区分容量不足、key 冲突等失败原因。
                error_codes = sorted(set(failed_codes))
                logger.error(
                    "Failed to put %d keys out of %d. error_codes=%s. Check memory and store capacity.",
                    failed_count,
                    len(keys),
                    error_codes,
                )
                logger.debug("Failed to put key details. keys=%s, result=%s", keys, res)
                # 懒初始化下首个请求失败是已知现象（store 刚建连），降低告警噪音。
                if self._lazy_init:
                    logger.warning("First DSV4(compress) request failure is expected. This is normal behavior.")
            # 归一化为逐 key bool，保留部分成功信息供上层决定是否重试。
            return [int(value) >= 0 for value in res]
        except Exception as e:
            # 异常按整批失败处理：无法判断哪些 key 成功，返回单个 False 让上层整体重试。
            logger.error(
                "Failed to put %d keys out of %d. type=%s, error=%s. Check store state and memory.",
                len(keys),
                len(keys),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to put key details. keys=%s", keys)
            if self._lazy_init:
                logger.warning("First DSV4(compress) request failure is expected. This is normal behavior.")
            return False

    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ):
        # Host 目标区间不支持，原因同 put。
        if memory_location is MemoryLocation.HOST:
            raise ValueError("Mooncake does not support Host pool transfers")
        # 未初始化说明还没有 put 触发建连，此时读必然 miss；直接返回 None 而非空列表。
        if self._lazy_init and not self._store_initialized:
            logger.error(
                "Failed to get %d keys out of %d. Store is not initialized; "
                "call put() first to trigger initialization.",
                len(keys),
                len(keys),
            )
            logger.debug("Failed to get key details. keys=%s", keys)
            return
        # 走到这里 store 必然已初始化。
        assert self.store is not None
        # 只打印前 3 个 key，便于定位 miss 又不输出全量 key。
        logger.debug(
            "MooncakeBackend.get enter keys=%d sample_keys=%s",
            len(keys),
            keys[:3],
        )
        try:
            _emit_whole_key_debug_event("get", len(keys))
            # 批量读入本地缓冲区；返回逐 key 状态，负值表示失败。
            res = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
            # 物化为列表，后续需要就地归一化。
            res_list = list(res)
            # 统一收集负返回码用于日志。
            failed_codes = [int(value) for value in res_list if value < 0]
            failed_count = len(failed_codes)
            error_codes = sorted(set(failed_codes))
            if failed_count:
                logger.error(
                    "Failed to get %d keys out of %d. error_codes=%s. Check key existence and memory state.",
                    failed_count,
                    len(keys),
                    error_codes,
                )
                logger.debug("Failed to get key details. keys=%s, result=%s", keys, res_list)
            # Mooncake 成功时可能返回正字节数；对外只保留 0=成功、负值=失败，便于上层比较。
            for i, value in enumerate(res_list):
                if value > 0:
                    res_list[i] = 0
            return res_list
        except Exception as e:
            # 异常返回 None，表示无法给出逐 key 结果，由上层按整体失败处理。
            logger.error(
                "Failed to get %d keys out of %d. type=%s, error=%s. Check store state and network.",
                len(keys),
                len(keys),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to get key details. keys=%s", keys)
            return None


# mooncake.json 的强类型视图；环境变量可覆盖 master 地址与全局段大小。
@dataclass
class MooncakeStoreConfig:
    metadata_server: str
    global_segment_size: int | str
    local_buffer_size: int
    protocol: str
    device_name: str
    master_server_address: str
    preferred_segment: bool
    prefer_alloc_in_same_node: bool
    # SSD offload / prefetch 默认关闭，避免无意落盘或预取影响时延。
    enable_ssd_offload: bool = False
    ssd_offload_path: str = ""
    tenant_id: str = DEFAULT_TENANT_ID
    enable_ssd_prefetch: bool = False
    # None means "not set in mooncake.json". Omit the knob from setup() so
    # Mooncake keeps its own default (cooldown 5s, dedup 30s).
    # None 表示配置文件未设置：setup 时省略该键，沿用 Mooncake 默认值。
    ssd_prefetch_cooldown_sec: int | None = None
    ssd_prefetch_dedup_ttl_sec: int | None = None

    def __post_init__(self) -> None:
        # 未开启 SSD offload 时无需校验路径。
        if not self.enable_ssd_offload:
            return
        # 开启后路径必须非空，否则各 rank 会写到当前目录互相踩踏。
        if not self.ssd_offload_path:
            raise ValueError(
                "enable_ssd_offload is true but ssd_offload_path is empty. Set ssd_offload_path in mooncake.json."
            )
        # 绝对路径避免不同工作目录下解析出不同位置。
        if not os.path.isabs(self.ssd_offload_path):
            raise ValueError(f"ssd_offload_path must be an absolute path, got: {self.ssd_offload_path!r}")

    @staticmethod
    def from_file(file_path: str) -> "MooncakeStoreConfig":
        # 读取并解析 JSON；字段缺失时由下面各项的默认值兜底。
        with open(file_path) as file:
            config = json.load(file)
        # 环境变量优先于文件：容器/编排常通过 MOONCAKE_MASTER 覆盖 master 地址。
        master_server_address = os.getenv("MOONCAKE_MASTER", None)
        # 全局段大小优先取环境变量，否则用文件值（默认 1 GiB）。
        global_segment_size_env = os.getenv("MOONCAKE_GLOBAL_SEGMENT_SIZE", None)
        return MooncakeStoreConfig(
            metadata_server=config.get("metadata_server"),
            global_segment_size=_parse_global_segment_size(
                global_segment_size_env
                if global_segment_size_env is not None
                else config.get("global_segment_size", DEFAULT_GLOBAL_SEGMENT_SIZE)
            ),
            # local buffer 同样支持带单位字符串。
            local_buffer_size=_parse_global_segment_size(config.get("local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE)),
            protocol=config.get("protocol", "ascend"),
            device_name=config.get("device_name", ""),
            # 环境变量存在时覆盖文件中的 master 地址。
            master_server_address=master_server_address
            if master_server_address is not None
            else config.get("master_server_address"),
            preferred_segment=config.get("preferred_segment", False),
            prefer_alloc_in_same_node=config.get("prefer_alloc_in_same_node", True),
            enable_ssd_offload=bool(config.get("enable_ssd_offload", False)),
            ssd_offload_path=config.get("ssd_offload_path", ""),
            # 租户归一化：None、空白或缺失都回落到 default。
            tenant_id=_normalize_tenant_id(config.get("tenant_id", DEFAULT_TENANT_ID)),
            enable_ssd_prefetch=bool(config.get("enable_ssd_prefetch", False)),
            # knob 未配置时保持 None，setup 时省略该键以沿用 Mooncake 默认。
            ssd_prefetch_cooldown_sec=(
                int(config["ssd_prefetch_cooldown_sec"])
                if config.get("ssd_prefetch_cooldown_sec") is not None
                else None
            ),
            ssd_prefetch_dedup_ttl_sec=(
                int(config["ssd_prefetch_dedup_ttl_sec"])
                if config.get("ssd_prefetch_dedup_ttl_sec") is not None
                else None
            ),
        )

    @staticmethod
    def load_from_env() -> "MooncakeStoreConfig":
        # 配置路径必须显式给出，缺失时报错而不是猜测默认文件。
        config_path = os.getenv("MOONCAKE_CONFIG_PATH")
        if not config_path:
            raise ValueError("The environment variable 'MOONCAKE_CONFIG_PATH' is not set.")
        return MooncakeStoreConfig.from_file(config_path)


def _normalize_tenant_id(value: Any) -> str:
    # None 视为未配置，回落到默认租户。
    if value is None:
        return DEFAULT_TENANT_ID
    # 非字符串直接拒绝，避免数字等类型被隐式转换后产生意外租户。
    if not isinstance(value, str):
        raise TypeError(f"tenant_id must be a string or null, got {type(value).__name__}: {value!r}")
    # 去空白后再判断，空字符串同样回落到默认租户。
    tenant_id = value.strip()
    return tenant_id if tenant_id else DEFAULT_TENANT_ID


def _parse_global_segment_size(value) -> int:
    """
    Parse storage size strings with support for units: GB, MB, KB, B

    Args:
        value: Input value (int, str, or other convertible types)

    Returns:
        int: Size in bytes

    Raises:
        ValueError: For invalid format, missing number, or negative values
        TypeError: For unsupported input types
    """

    # int 直接返回；其他类型先尝试 int() 转换。
    if isinstance(value, int):
        return value
    elif not isinstance(value, str):
        try:
            return int(value)
        except (TypeError, ValueError) as e:
            raise TypeError(f"Unsupported type for global_segment_size: {type(value)}") from e

    # 字符串统一小写去空格后按“数字+单位”解析。
    cleaned_input = value.strip().lower()
    # 空字符串直接报错，避免把缺失配置当成 0 字节。
    if not cleaned_input:
        raise ValueError("global segment size cannot be empty.")

    # 单位表使用 1024 进制，与 Mooncake 内部按字节计量的语义一致。
    UNIT_MULTIPLIERS = {
        "gb": 1024**3,  # 1 GB = 1024^3 bytes
        "mb": 1024**2,  # 1 MB = 1024^2 bytes
        "kb": 1024,  # 1 KB = 1024 bytes
        "b": 1,  # 1 B = 1 byte
    }
    pattern = r"^\s*([\d.]+)\s*(gb|mb|kb|b)?\s*$"
    match = re.match(pattern, cleaned_input)

    # 不匹配格式立即报错，避免把 1.5x 之类误解析成数字。
    if not match:
        raise ValueError(f"Invalid format: '{value}'")

    number_str = match.group(1)
    # 缺省单位按字节处理。
    unit = match.group(2) or "b"

    multiplier = UNIT_MULTIPLIERS[unit]
    return _convert_to_bytes(number_str, multiplier, value)


def _convert_to_bytes(number_str: str, multiplier: int, original_input: str) -> int:
    """
    Convert numeric string to byte count

    Args:
        number_str: Numeric portion of input
        multiplier: Unit conversion factor
        original_input: Original input string (for error messages)

    Returns:
        int: Byte count

    Raises:
        ValueError: For invalid numbers or negative results
    """
    # 用 float 解析以支持 1.5GB 这类写法，最后截断为 int 字节。
    try:
        numeric_value = float(number_str)
    except ValueError:
        raise ValueError(f"Invalid numeric value '{number_str}' in: '{original_input}'")
    # Calculate byte count
    try:
        byte_count = int(numeric_value * multiplier)
    except OverflowError:
        # 乘法溢出转为配置错误，避免把负数或错误巨值传给 store。
        raise ValueError(f"Storage size too large: '{original_input}'")
    return byte_count
