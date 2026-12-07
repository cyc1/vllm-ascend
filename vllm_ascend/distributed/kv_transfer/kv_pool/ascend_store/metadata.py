# =============================================================================
# 【源码阅读导读】metadata：KV Pool 的 key 体系与请求元数据
#
# 文件职责：
#   定义池 key（KeyMetadata / PoolKey / LayerPoolKey）、token 到 key 与地址的
#   生成器 ChunkedTokenDatabase，以及调度/worker 之间传递的 LoadSpec、
#   RequestTracker、ReqMeta、AscendConnectorMetadata 等结构。
#
# 在整体链路中的位置：
#   scheduler：build_connector_meta 把 RequestTracker 折算成 ReqMeta；
#   worker：start_load_kv / wait_for_save 消费 ReqMeta，用 ChunkedTokenDatabase
#   把 token 区间展开成 (key, addr, size) 后调用后端 put/get。
#   key 生成逻辑两端共用，任何格式变化都会同时影响 lookup 与传输。
#
# 阅读顺序 / 关键类：
#   1. KeyMetadata -> PoolKey.to_string / split_layers：key 的维度与线格式。
#   2. ChunkedTokenDatabase.__init__ / prepare_value / process_tokens：
#      token 区间 -> key + 本地地址。
#   3. LoadSpec / RequestTracker / ReqMeta.from_request_tracker：加载/保存计划。
#   4. AscendConnectorMetadata / AscendStoreKVConnectorWorkerMetadata：批载体。
#
# 关键概念：
#   - key 格式：model@dcp:..@head_or_tp_rank:..@pp_rank:..@group:..@cache_role:
#     ..@cache_family:..@hash；layerwise 再追加 layer 与布局字段。
#   - hash_block_size 可细于组的 block_size；transfer granularity 是最小公倍数。
#   - partial hash hits：key 指向 hash 边界，value 仍是完整物理页。
#   - cache_role/cache_family：区分 KV、state 与不同压缩比的组。
#
# 注意：
#   - 不要改动 key 的字段顺序或分隔符，否则池中已有数据与跨进程格式都不兼容。
#   - RequestTracker 的 num_saved_tokens 是单调推进水位，save 失败时不能提前推进。
# =============================================================================

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import compress
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata, KVConnectorWorkerMetadata
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashList
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_interface import is_prefix_cacheable
from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import KVCacheGroup

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LayerPoolKey


def is_kv_save_role(kv_role: str, save_decode_cache: bool) -> bool:
    # 生产侧默认承担保存；kv_both 与显式 save_decode_cache 也算保存方。
    return kv_role in ("kv_producer", "kv_both") or save_decode_cache


@dataclass(frozen=True)
class TPMismatchInfo:
    # 冻结的纯计算结果：只描述“两端 TP 布局是否不同、差多少”，不含任何运行时状态。
    # enabled=False 时其余字段仅作参考，调用方必须先用 enabled 判断。
    enabled: bool
    # peer（对端 Prefill/Decode）的 TP 规模，来自 extra_config 的扁平 peer key。
    peer_tp_size: int
    # 两端取大者：子 key 的切分与 head 分配都按这个“对齐后的 TP 规模”计算。
    effective_tp_size: int
    # 本端每个 rank 持有的 KV head 数；num_kv_heads < TP 时会向下取整到 1。
    local_heads_per_rank: int
    # 按 effective_tp_size 重新均分后的每 rank head 数，用于决定拆成几个子 key。
    effective_heads_per_rank: int
    # 一个本地 key 需要拆成几个子 key 才能被对端按 head 读走。
    num_sub_keys: int


def _as_positive_int(value: Any, default: int) -> int:
    # 容错解析：非数字或非正数都回退到 default，避免配置写错导致除零/负下标。
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def infer_dcp_mismatch_info(
    kv_role: str,
    extra_config: Mapping[str, Any] | object,
    local_dcp_size: int | object,
    local_pcp_size: int | object = 1,
) -> bool:
    """Whether the peer P/D stage disagrees with this stage on CP layout.

    Both the layerwise GVA shard stride and the per-shard save-leader rule
    derive from the local dcp size/rank. In PD-disaggregation the producer
    and consumer are separate worker groups, so when they are started with
    unequal decode-context-parallel sizes they compute different shard
    layouts for the SAME pool region and silently corrupt the KV pool.

    The peer topology is carried through the flat peer keys used by the
    store connector path (``prefill_dcp_size`` / ``decode_dcp_size``),
    mirroring the existing ``prefill_tp_size`` / ``decode_tp_size``
    convention. When the key is absent the single-group path is assumed and
    the local layout is authoritative.
    """
    local_dcp_size = _as_positive_int(local_dcp_size, 1)
    local_pcp_size = _as_positive_int(local_pcp_size, 1)
    # 非 Mapping 配置无法读取 peer 拓扑，按单组场景处理，视本地布局为准。
    if not isinstance(extra_config, Mapping):
        return False
    # 角色决定“对端”是谁：consumer(Decode) 看 Prefill，producer(Prefill) 看 Decode。
    if kv_role == "kv_consumer":
        peer_dcp_key = "prefill_dcp_size"
        peer_pcp_key = "prefill_pcp_size"
    elif kv_role == "kv_producer":
        peer_dcp_key = "decode_dcp_size"
        peer_pcp_key = "decode_pcp_size"
    else:
        return False
    # 缺省 peer key 时用本地值兜底，等价于“两端一致、无 mismatch”。
    peer_dcp_size = _as_positive_int(extra_config.get(peer_dcp_key, local_dcp_size), local_dcp_size)
    peer_pcp_size = _as_positive_int(extra_config.get(peer_pcp_key, local_pcp_size), local_pcp_size)
    # DCP/PCP 任一不等都会导致同一池区域的 shard 划分不同，必须显式暴露给上层。
    return peer_dcp_size != local_dcp_size or peer_pcp_size != local_pcp_size


def infer_tp_mismatch_info(
    kv_role: str,
    extra_config: Mapping[str, Any] | object,
    local_tp_size: int | object,
    num_kv_heads: int | object,
    use_mla: bool,
    use_hybrid: bool = False,
) -> TPMismatchInfo:
    local_tp_size = _as_positive_int(local_tp_size, 1)
    num_kv_heads = _as_positive_int(num_kv_heads, 1)
    # 默认认为两端一致；只有 extra_config 显式给出 peer 规模时才可能不同。
    peer_tp_size = local_tp_size
    if isinstance(extra_config, Mapping):
        peer_key = "prefill_tp_size" if kv_role == "kv_consumer" else "decode_tp_size"
        peer_tp_size = _as_positive_int(extra_config.get(peer_key, local_tp_size), local_tp_size)

    # 取两端较大值作为对齐基准，保证拆分后的子 key 在两端都能整除。
    effective_tp_size = max(local_tp_size, peer_tp_size)
    # 只有“TP 不同 + 非 MLA + 非混合 + head 数能被对齐规模整除”时才启用子 key 方案。
    enabled = (
        peer_tp_size != local_tp_size
        and not use_mla
        and not use_hybrid
        and num_kv_heads >= effective_tp_size
        and num_kv_heads % effective_tp_size == 0
    )
    # head 数少于 TP 时无法继续均分，按每 rank 1 个 head 处理。
    local_heads_per_rank = num_kv_heads // local_tp_size if local_tp_size <= num_kv_heads else 1
    # 未启用时不重新均分，保持本地视角，num_sub_keys 固定为 1。
    effective_heads_per_rank = num_kv_heads // effective_tp_size if enabled else local_heads_per_rank
    num_sub_keys = local_heads_per_rank // effective_heads_per_rank if enabled else 1
    return TPMismatchInfo(
        enabled=enabled,
        peer_tp_size=peer_tp_size,
        effective_tp_size=effective_tp_size,
        local_heads_per_rank=local_heads_per_rank,
        effective_heads_per_rank=effective_heads_per_rank,
        num_sub_keys=num_sub_keys,
    )


# Parameters related to the key
# 【阅读提示】池 key 的维度：模型名、TP/head 分片、DCP rank、PP rank、
# kv_cache_group_id、cache_role(kv 或 state)、cache_family(压缩族)。
# 任一维度不同都会落到不同的 key，避免不同并行布局互相污染。
@dataclass
class KeyMetadata:
    """name of the LLM model"""

    model_name: str
    """ worker id when running under a distributed setting """
    head_or_tp_rank: int
    """ Initialize the current decode context model parallel rank """
    dcp_rank: int
    """ Initialize the current pipeline parallel rank """
    pp_rank: int
    """ Initialize the current kv cache group id """
    kv_cache_group_id: int = 0
    """ Differentiate kv/state keys that share the same chunk hash """
    cache_role: str = "kv"
    """ Family name for compress-aware hybrid cache layouts """
    cache_family: str = "default"


# 【阅读提示】完整池 key = KeyMetadata + chunk_hash。
# order=True 便于排序与比较；__hash__ 与 to_string 使用同一组字段，保持一致。
@dataclass(order=True)
class PoolKey:
    key_metadata: KeyMetadata
    chunk_hash: str

    def __hash__(self):
        # 哈希字段必须与 to_string 的字段集合完全一致，否则“相等的 key”会落到不同桶。
        return hash(
            (
                self.key_metadata.model_name,
                self.key_metadata.head_or_tp_rank,
                self.key_metadata.dcp_rank,
                self.key_metadata.pp_rank,
                self.key_metadata.kv_cache_group_id,
                self.key_metadata.cache_role,
                self.key_metadata.cache_family,
                self.chunk_hash,
            )
        )

    # 【阅读提示】线格式固定为
    # model@dcp:..@head_or_tp_rank:..@pp_rank:..@group:..@cache_role:..@cache_family:..@hash
    # 改字段或顺序会破坏已有池数据与跨进程兼容性。
    def to_string(self):
        # 用 @字段名:值 的分隔形式而非纯拼接：字段顺序可见，且尾部 hash 与前缀用 @ 隔开。
        return (
            f"{self.key_metadata.model_name}"
            f"@dcp:{self.key_metadata.dcp_rank}"
            f"@head_or_tp_rank:{self.key_metadata.head_or_tp_rank}"
            f"@pp_rank:{self.key_metadata.pp_rank}"
            f"@group:{self.key_metadata.kv_cache_group_id}"
            f"@cache_role:{self.key_metadata.cache_role}"
            f"@cache_family:{self.key_metadata.cache_family}"
            f"@{self.chunk_hash}"
        )

    # 【阅读提示】把整块 key 展开成每层一个 LayerPoolKey，layer_id 从
    # layer_offset 开始连续编号，供 layerwise 数据面按层 put/get。
    def split_layers(self, num_layers: int, layer_offset: int = 0) -> list[LayerPoolKey]:
        """Split the key into multiple keys for each layer"""
        # 延迟导入：LayerPoolKey 在 layerwise 子包中，顶层导入会造成循环依赖。
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LayerPoolKey

        keys = []
        # 层号是 key 的追加维度：同 metadata/hash 段、仅 layer 不同，便于按层独立命中。
        for layer_id in range(layer_offset, layer_offset + num_layers):
            keys.append(
                LayerPoolKey(
                    self.key_metadata,
                    self.chunk_hash,
                    layer_id,
                )
            )
        return keys


def infer_cache_family_from_ratio(compress_ratio: int | None) -> str:
    # None 表示该组不做压缩；<=1 也归到 c1，避免出现无意义的 c0 族名。
    if compress_ratio is None:
        return "default"
    if compress_ratio <= 1:
        return "c1"
    return f"c{compress_ratio}"


def _get_layer_compress_ratio(
    layer_name: str,
    compress_ratios: Sequence[int] | None,
    hf_config: Any | None = None,
) -> int | None:
    # 没有逐层压缩比表就无法区分压缩族，统一按未压缩处理。
    if compress_ratios is None:
        return None
    # DSV4 的层索引/压缩比有自己的映射规则，不能套用通用 extract_layer_index。
    if getattr(hf_config, "model_type", None) == "deepseek_v4":
        from vllm_ascend.utils import extract_dsv4_layer_index, get_dsv4_compress_ratio

        return get_dsv4_compress_ratio(hf_config, extract_dsv4_layer_index(hf_config, layer_name))
    from vllm.model_executor.models.utils import extract_layer_index

    # 通用模型：层名里的数字即索引，直接查压缩比表。
    return compress_ratios[extract_layer_index(layer_name)]


def _get_group_spec_ratios(group: object) -> set[int | None]:
    # 新版 KVCacheGroup 暴露 distinct_specs；PP 投影后的组仍需整组的物理布局。
    if not vllm_version_is("0.34.0") and isinstance(group, KVCacheGroup):
        # Projected PP groups still need the whole group's physical layouts.
        return {getattr(spec, "compress_ratio", None) for spec in group.distinct_specs}
    kv_cache_spec = getattr(group, "kv_cache_spec", None)
    # 读不到 spec 时返回空集合，调用方会退化到按层名推断。
    if kv_cache_spec is None:
        return set()
    kv_cache_specs = getattr(kv_cache_spec, "kv_cache_specs", None)
    # 多种 spec 的混合组：取每个子 spec 的压缩比，可能产生多个族。
    if kv_cache_specs is not None:
        return {getattr(spec, "compress_ratio", None) for spec in kv_cache_specs.values()}
    return {getattr(kv_cache_spec, "compress_ratio", None)}


def infer_group_cache_families(
    kv_cache_groups: Sequence[object] | None,
    compress_ratios: Sequence[int] | None,
    hf_config: Any | None = None,
) -> list[str]:
    # 没有组信息（旧版本/单组路径）时只有默认族。
    if kv_cache_groups is None:
        return ["default"]

    families: list[str] = []
    for group in kv_cache_groups:
        spec_ratios = _get_group_spec_ratios(group)
        # 组内压缩比唯一：族名可直接由这个比例导出。
        if len(spec_ratios) == 1:
            families.append(infer_cache_family_from_ratio(next(iter(spec_ratios))))
            continue
        # 组内比例不唯一：无法用一个族名表达，标成 mixed 以免跨族误命中。
        if len(spec_ratios) > 1:
            families.append("mixed")
            continue

        # spec 未声明压缩比时，退化为按层名逐个查表。
        layer_names = list(getattr(group, "layer_names", []))
        if compress_ratios is None or not layer_names:
            families.append("default")
            continue

        # 组内所有层的比例一致才能归纳成单族；否则同样记 mixed。
        group_ratios = {_get_layer_compress_ratio(layer_name, compress_ratios, hf_config) for layer_name in layer_names}
        if len(group_ratios) == 1:
            families.append(infer_cache_family_from_ratio(next(iter(group_ratios))))
        else:
            logger.debug(
                "KV cache group has mixed layer compress ratios %s for layers %s; using mixed cache family.",
                sorted(group_ratios, key=lambda ratio: -1 if ratio is None else ratio),
                layer_names,
            )
            families.append("mixed")
    return families


def uses_hybrid_kv_cache(scheduler_config: Any, kv_cache_groups: Sequence[Any] | None) -> bool:
    # 混合缓存 = 多组 + 未禁用 hybrid manager + 至少一组不是纯 FullAttention。
    return bool(
        kv_cache_groups
        and not getattr(scheduler_config, "disable_hybrid_kv_cache_manager", False)
        and len(kv_cache_groups) > 1
        and any(not isinstance(get_group_layout(group), FullAttentionSpec) for group in kv_cache_groups)
    )


def infer_group_block_sizes(
    cache_block_size: int,
    kv_cache_groups: Sequence[Any] | None,
    *,
    dcp_size: int = 1,
) -> list[int]:
    """Resolve token spans using the same sharding rule as Core's managers."""
    # 无组信息时沿用旧口径：block_size × dcp_size，保证与历史池数据兼容。
    if not kv_cache_groups:
        return [cache_block_size * dcp_size]

    block_sizes: list[int] = []
    for group in kv_cache_groups:
        spec = get_group_layout(group)
        # 均匀类型包装器下所有层共享同一个 spec，取任一即可。
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = next(iter(spec.kv_cache_specs.values()))
        # Mamba is head-sharded, not token-sharded. Older vLLM specs do not
        # declare dcp_sharded; preserve their attention behavior explicitly.
        # Mamba 按 head 分片，不能把 DCP 乘进 token 跨度；老 spec 缺省视为 token 分片。
        token_sharded = not isinstance(spec, MambaSpec) and getattr(spec, "dcp_sharded", True)
        block_sizes.append(spec.block_size * (dcp_size if token_sharded else 1))
    return block_sizes


def get_sharded_mamba_group_ids(kv_cache_config: KVCacheConfig | None) -> set[int]:
    """Return IDs of Mamba cache groups whose states are not TP-replicated."""
    # 没有配置时无法判断，按“全部非分片”处理。
    if kv_cache_config is None:
        return set()
    group_ids: set[int] = set()
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        for name in group.layer_names:
            spec = get_group_layout(group)
            # 混合组要按层名取到该层自己的 spec，才能判断是否 Mamba。
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            if not isinstance(spec, MambaSpec):
                continue
            # tp_replicated=True 表示状态在各 TP rank 间复制，保存时只需一份。
            tp_replicated = getattr(spec, "tp_replicated", False)
            if not tp_replicated:
                group_ids.add(group_id)
    return group_ids


def infer_cacheable_group_ids(kv_cache_groups: Sequence[Any] | None) -> list[int]:
    # 单组/旧路径固定只有 0 号组可缓存。
    if not kv_cache_groups:
        return [0]
    # 只把支持前缀缓存的组纳入 key 体系；其他组（如滑动窗口私有状态）不建池 key。
    group_ids = [
        i
        for i, group in enumerate(kv_cache_groups)
        if (
            group.prefix_cacheable
            if not vllm_version_is("0.34.0") and isinstance(group, KVCacheGroup)
            else is_prefix_cacheable(get_group_layout(group))
        )
    ]
    # 一个可缓存组都没有说明配置不成立，直接断言失败而不是产出空 key 空间。
    assert group_ids, "AscendStore requires at least one prefix-cacheable KV cache group"
    return group_ids


def get_group_block_size(group_block_sizes: Sequence[int], group_id: int) -> int:
    # 组号越界（如 PP 投影后只注册了部分组）回退到第 0 组，避免下标错误。
    return group_block_sizes[group_id] if group_id < len(group_block_sizes) else group_block_sizes[0]


def get_group_cache_family(group_cache_families: Sequence[str], group_id: int) -> str:
    # 族名缺失时用 default，保证 key 前缀始终有确定的 cache_family 段。
    return group_cache_families[group_id] if group_id < len(group_cache_families) else "default"


def infer_cache_transfer_granularity(
    group_block_sizes: Sequence[int],
    lcm_block_size: int,
    kv_cache_group_ids: Sequence[int],
) -> int:
    # 起点是各组 block size 的 lcm；再与本批参与传输的组粒度取 lcm。
    granularities = [lcm_block_size]
    for group_id in kv_cache_group_ids:
        granularities.append(get_group_block_size(group_block_sizes, group_id))
    # 只有取 lcm 才能保证一次传输边界同时对齐所有组，不会切出半个块。
    return math.lcm(*granularities)


def get_engine_transfer_config(vllm_config, kv_cache_config):
    # MultiConnector replaces the child's transfer config, not the engine's.
    # The planner retains it; worker RPCs use Core's current-config context.
    # 优先用 kv_cache_config 上已解析的配置：MultiConnector 场景下它才是真正生效的那份。
    resolved = getattr(kv_cache_config, "kv_transfer_config", None)
    if resolved is not None:
        return resolved
    # 回退顺序：Core 的 current-config 上下文 → 传入的 vllm_config。
    current = get_current_vllm_config_or_none()
    return (current if current is not None else vllm_config).kv_transfer_config


# 【阅读提示】token -> (key, addr, size) 的生成器：持有各组的 base_addr、
# block_len、block_stride、layer 偏移，以及 coordinator 产出的 store/load mask。
# register 完成后发布不可变快照，收发线程只读，避免并发修改。
class ChunkedTokenDatabase:
    def __init__(
        self,
        metadata: list[KeyMetadata],
        block_size: list[int],
        partitions: list[int] | None,
        hash_block_size: int | None = None,
    ):
        self.metadata = metadata
        self.block_size = block_size
        # 逐组的物理布局：base 地址、每个 entry 的字节长度、块间 stride。
        self.group_kv_caches_base_addr: dict[int, list[int]] = {}
        self.group_block_len: dict[int, list[int]] = {}
        self.group_block_stride: dict[int, list[int]] = {}
        # layer 在 entry 列表中的起点，供 layerwise 按层切片。
        self.group_layer_cache_entry_offsets: dict[int, list[int]] = {}
        # Per descriptor: physical-block index and count within a logical block.
        # Compact contiguous descriptors cover the whole block as (0, 1).
        # 分片描述符：每个 entry 属于逻辑块的第几个 segment、共几个 segment。
        self.group_cache_entry_segments: dict[int, list[tuple[int, int]]] = {}
        # 按 cache_role（kv/state）分开记录压缩族与层数，避免同名组互相覆盖。
        self.group_cache_families: dict[str, dict[int, str]] = {
            "kv": {},
            "state": {},
        }
        self.group_num_layers: dict[str, dict[int, int]] = {
            "kv": {},
            "state": {},
        }
        # Prefill PP 分区表：非 None 且 >1 时，一个逻辑 key 需要展开成多个物理 key。
        self.partitions = partitions
        # hash 粒度可细于组 block 粒度；未显式给出时沿用第 0 组的 block_size。
        self.hash_block_size = self.block_size[0] if hash_block_size is None else hash_block_size
        # key 前缀纯字符串，逐组缓存避免在每个 chunk 上重复格式化。
        self._key_prefix_cache: dict[tuple[int, str, str], str] = {}
        # Immutable descriptors for a whole logical block, independent of its
        # physical block ID. Shared by the send and receive threads.
        # 组 -> ([(base, stride)...], [size...])；整页命中时只需 base + block_id*stride。
        self._full_block_layouts: dict[int, tuple[tuple[tuple[int, int], ...], tuple[int, ...]]] = {}
        # 命中/掩码协调器；为 None 时不做 mask 过滤，也不支持 partial hash hits。
        self.cache_coordinator: Any | None = None

    def _get_key_prefix(
        self,
        kv_cache_group_id: int,
        cache_role: str = "kv",
        cache_family: str | None = None,
    ) -> str:
        # 未显式指定族名时按组查表；查不到就用 default，保证前缀始终可构造。
        if cache_family is None:
            cache_family = self.group_cache_families.get(cache_role, {}).get(kv_cache_group_id, "default")
        cache_key = (kv_cache_group_id, cache_role, cache_family)
        prefix = self._key_prefix_cache.get(cache_key)
        if prefix is None:
            group_metadata = self.metadata[kv_cache_group_id]
            # 前缀必须与 PoolKey.to_string 的字段顺序逐字一致，尾部多一个 @ 接 hash。
            prefix = (
                f"{group_metadata.model_name}"
                f"@dcp:{group_metadata.dcp_rank}"
                f"@head_or_tp_rank:{group_metadata.head_or_tp_rank}"
                f"@pp_rank:{group_metadata.pp_rank}"
                f"@group:{kv_cache_group_id}"
                f"@cache_role:{cache_role}"
                f"@cache_family:{cache_family}@"
            )
            self._key_prefix_cache[cache_key] = prefix
        return prefix

    def store_mask(
        self,
        aligned_token_len: int,
        num_prompt_tokens: int | None = None,
    ) -> tuple[list[bool], ...] | None:
        # 无协调器即无掩码限制；返回 None 让调用方走“不过滤”的快路径。
        if self.cache_coordinator is None:
            return None
        return self.cache_coordinator.store_mask(aligned_token_len, num_prompt_tokens)

    def load_mask(
        self,
        block_hashes: list[BlockHash],
        token_len: int,
    ) -> tuple[list[bool], ...] | None:
        # 与 store_mask 对称：None 表示该请求没有逐块可达性限制。
        if self.cache_coordinator is None:
            return None
        return self.cache_coordinator.load_mask(block_hashes, token_len)

    def mask_allows_chunk(
        self,
        masks: tuple[list[bool], ...] | None,
        kv_cache_group_id: int,
        start: int,
    ) -> bool:
        # 无掩码或组号越界一律放行，避免因元数据缺失而漏读。
        if masks is None or kv_cache_group_id >= len(masks):
            return True
        group_mask = masks[kv_cache_group_id]
        # 掩码是块级布尔数组，把 token 起点换算成块下标再查。
        block_idx = start // self.get_block_size(kv_cache_group_id)
        return block_idx < len(group_mask) and group_mask[block_idx]

    def _make_key_by_hash(
        self,
        chunk_hash: str,
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        cache_family: str | None = None,
        layer_id: int | None = None,
    ):
        assert self.metadata is not None
        # 族名缺省时按组解析，与 _get_key_prefix 使用同一套规则，保证两端一致。
        if cache_family is None:
            cache_family = self.group_cache_families.get(cache_role, {}).get(kv_cache_group_id, "default")
        group_metadata = self.metadata[kv_cache_group_id]
        # 用组元数据 + hash 重新组装 PoolKey：组号/cache_role 以入参为准并覆盖原值。
        return PoolKey(
            KeyMetadata(
                model_name=group_metadata.model_name,
                head_or_tp_rank=group_metadata.head_or_tp_rank,
                dcp_rank=group_metadata.dcp_rank,
                pp_rank=group_metadata.pp_rank,
                kv_cache_group_id=kv_cache_group_id,
                cache_role=cache_role,
                cache_family=cache_family,
            ),
            chunk_hash,
        )

    def get_block_size(self, kv_cache_group_id: int) -> int:
        # 组号越界回退到第 0 组，兼容只注册部分组的 PP 投影场景。
        if kv_cache_group_id >= len(self.block_size):
            return self.block_size[0]
        return self.block_size[kv_cache_group_id]

    def set_group_buffers(
        self,
        group_kv_caches_base_addr: dict[int, list[int]],
        group_block_len: dict[int, list[int]],
        group_block_stride: dict[int, list[int]] | None = None,
        cache_role: str = "kv",
        group_cache_families: dict[int, str] | None = None,
        group_num_layers: dict[int, int] | None = None,
        group_layer_cache_entry_offsets: dict[int, list[int]] | None = None,
        group_cache_entry_segments: dict[int, list[tuple[int, int]]] | None = None,
    ) -> None:
        if cache_role == "state":
            # Keep the interface for future explicit state groups, but this
            # DSV4 branch stores compressor/indexer states in kv_caches.
            # 当前 state 组仍复用 kv_caches，无需单独注册布局；接口保留给未来扩展。
            pass
        else:
            # 先算完整份布局再整体替换，避免收发线程看到半更新的字典。
            strides_by_group = group_block_stride or {}
            segments_by_group = group_cache_entry_segments or {}
            layouts: dict[int, tuple[tuple[tuple[int, int], ...], tuple[int, ...]]] = {}
            for group_id, addresses in group_kv_caches_base_addr.items():
                # 没有长度信息就无法算地址偏移，跳过该组。
                if group_id not in group_block_len:
                    continue
                lengths = group_block_len[group_id]
                # 未声明 stride 时认为块是紧凑排列的（stride == 单块字节数）。
                strides = strides_by_group.get(group_id) or lengths
                segments = segments_by_group.get(group_id)
                group_block_size = self.get_block_size(group_id)
                descriptors: list[tuple[int, int]] = []
                sizes: list[int] = []
                if lengths:
                    for index, base_addr in enumerate(addresses):
                        # 每 entry 可能只覆盖逻辑块的一个 segment；无描述符时视为整块。
                        segment_index, segment_count = segments[index] if segments else (0, 1)
                        segment_tokens = group_block_size // segment_count
                        segment_start = segment_index * segment_tokens
                        # 非法 segment 配置直接跳过该 entry，避免负数或越界地址。
                        if segment_tokens <= 0 or not 0 <= segment_start < group_block_size:
                            continue
                        # entry 的字节长度按 spec 循环使用（同层多 entry 可能共享长度）。
                        entry = index % len(lengths)
                        overlap = min(segment_tokens, group_block_size - segment_start)
                        descriptors.append((base_addr, strides[entry]))
                        sizes.append(lengths[entry] * overlap // segment_tokens)
                layouts[group_id] = (tuple(descriptors), tuple(sizes))

            # 一次性发布完整快照；此后收发线程只读，不再加锁。
            self.group_kv_caches_base_addr = group_kv_caches_base_addr
            self.group_block_len = group_block_len
            self.group_block_stride = strides_by_group
            self.group_layer_cache_entry_offsets = group_layer_cache_entry_offsets or {}
            self.group_cache_entry_segments = segments_by_group
            # Publish the completed snapshot once. Transfer threads only read it.
            self._full_block_layouts = layouts
        if group_cache_families is not None:
            # 族名变化会影响 key 前缀，必须同步清空前缀缓存。
            self.group_cache_families[cache_role] = group_cache_families.copy()
            self._key_prefix_cache.clear()
        if group_num_layers is not None:
            # 层数只在 layerwise 拆分地址时需要，影响每一层的 entry 区间。
            self.group_num_layers[cache_role] = group_num_layers.copy()

    def project_group_ids(self, group_ids: list[int]) -> list[int]:
        """Project global cache-group IDs onto locally registered regions."""
        # 只保留本进程真正注册了 block_len 的组；未注册的组在本 rank 上没有数据。
        return [group_id for group_id in group_ids if self.group_block_len.get(group_id)]

    def _get_group_buffers(
        self, kv_cache_group_id: int, cache_role: str = "kv"
    ) -> tuple[list[int], list[int], list[int] | None]:
        # state 组当前不产出本地地址（数据仍在 kv_caches 中），返回空三元组。
        if cache_role == "state":
            return [], [], []
        # stride 允许缺省（None），调用方会退化为 block_len 作为 stride。
        return (
            self.group_kv_caches_base_addr[kv_cache_group_id],
            self.group_block_len[kv_cache_group_id],
            self.group_block_stride.get(kv_cache_group_id),
        )

    # 【阅读提示】给定 token 区间 [start,end) 与 block_id，返回每个 cache entry
    # 的 (addr, size)。整页命中走 _full_block_layouts 预计算快路径；
    # 部分区间按 segment 裁剪字节范围；cache_role="state" 不产生本地地址。
    def prepare_value(
        self,
        start: int,
        end: int,
        block_ids: list[int],
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        block_id: int | None = None,
    ):
        addr_list: list[int] = []
        size_list: list[int] = []
        group_block_size = self.get_block_size(kv_cache_group_id)
        # 未显式给 block_id 时，用 start 反推逻辑块下标再去查分配表。
        if block_id is None:
            block_idx = start // group_block_size
            # 块下标超出分配表：本 rank 没有对应物理块，返回空地址。
            if block_idx >= len(block_ids):
                return addr_list, size_list, 0
            block_id = block_ids[block_idx]
        # state 组不产出本地地址；把 block_id 原样返回，供调用方继续使用。
        if cache_role == "state":
            return addr_list, size_list, block_id
        # 以下都在块内相对坐标中计算，避免重复做除法。
        block_start = start // group_block_size * group_block_size
        start_in_block = start - block_start
        end_in_block = end - block_start
        # 整页快路径：布局已预计算，地址 = base + block_id * stride，无需逐 segment 裁剪。
        if start_in_block == 0 and end_in_block == group_block_size:
            descriptors, sizes = self._full_block_layouts[kv_cache_group_id]
            return [base + block_id * stride for base, stride in descriptors], list(sizes), block_id

        # 部分区间：需要按 segment 求交集，才能算出准确的字节起点/长度。
        group_addrs, group_block_len, group_block_stride = self._get_group_buffers(kv_cache_group_id, cache_role)
        length = len(group_block_len)
        # 该组没有注册任何 entry，无法定位地址。
        if length == 0:
            return addr_list, size_list, block_id
        segments = self.group_cache_entry_segments.get(kv_cache_group_id)
        for index, base_addr in enumerate(group_addrs):
            # 每个 entry 覆盖逻辑块的一个 token segment；无描述符时视为整块。
            segment_index, segment_count = segments[index] if segments else (0, 1)
            segment_tokens = group_block_size // segment_count
            segment_start = segment_index * segment_tokens
            # 区间与 segment 求交，只拷贝真正的重叠部分。
            copy_start = max(start_in_block, segment_start)
            copy_end = min(end_in_block, segment_start + segment_tokens)
            # 无重叠：该 entry 与本次区间无关。
            if copy_start >= copy_end:
                continue
            block_len = group_block_len[index % length]
            # stride 缺省时块是紧凑排列的，stride 即单块字节数。
            block_stride = group_block_stride[index % length] if group_block_stride else block_len
            # 按 token 比例换算字节偏移：segment 内 token 与字节是线性关系。
            byte_start = block_len * (copy_start - segment_start) // segment_tokens
            byte_end = block_len * (copy_end - segment_start) // segment_tokens
            # 地址 = 基址 + 物理块偏移 + segment 内字节偏移。
            addr = base_addr + block_id * block_stride + byte_start
            addr_list.append(addr)
            size_list.append(byte_end - byte_start)
        return addr_list, size_list, block_id

    def prepare_value_layer(self, start: int, end: int, block_ids: list[int], layer_id: int):
        # layerwise 只处理第 0 组（按层拆分的路径），其余组走普通 prepare_value。
        group_block_size = self.get_block_size(0)
        block_idx = start // group_block_size
        if block_idx >= len(block_ids):
            return [], [], 0
        block_id = block_ids[block_idx]
        addr_list: list[int] = []
        size_list: list[int] = []
        group_addrs, group_block_len, group_block_stride = self._get_group_buffers(0)
        num_layers = self.group_num_layers.get("kv", {}).get(0, 1)
        # 层号越界说明该层不在本 rank 的保存范围内，返回空地址。
        if layer_id < 0 or layer_id >= num_layers:
            return [], [], 0
        layer_offsets = self.group_layer_cache_entry_offsets.get(0)
        if layer_offsets is None:
            # 没有显式层偏移时，按“每层 entry 数相同”均分整个 entry 列表。
            entries_per_layer = len(group_addrs) // num_layers if num_layers else 0
            start_idx = layer_id * entries_per_layer
            end_idx = start_idx + entries_per_layer
        else:
            # 显式偏移用相邻两项之差得到该层区间（末尾隐含总长度）。
            start_idx, end_idx = layer_offsets[layer_id : layer_id + 2]
        segments = self.group_cache_entry_segments.get(0)
        # 块内相对坐标，用于与各 segment 求交。
        start_in_block = start - block_idx * group_block_size
        end_in_block = end - block_idx * group_block_size
        for idx in range(start_idx, end_idx):
            # 与 prepare_value 相同的 segment 求交逻辑，只是限定了本层的 entry 区间。
            segment_index, segment_count = segments[idx] if segments else (0, 1)
            segment_tokens = group_block_size // segment_count
            segment_start = segment_index * segment_tokens
            copy_start = max(start_in_block, segment_start)
            copy_end = min(end_in_block, segment_start + segment_tokens)
            if copy_start >= copy_end:
                continue
            block_stride = group_block_stride[idx] if group_block_stride else group_block_len[idx]
            byte_start = group_block_len[idx] * (copy_start - segment_start) // segment_tokens
            byte_end = group_block_len[idx] * (copy_end - segment_start) // segment_tokens
            addr = group_addrs[idx] + block_id * block_stride + byte_start
            addr_list.append(addr)
            size_list.append(byte_end - byte_start)
        return addr_list, size_list, block_id

    def _iter_token_chunks(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        cache_family: str | None = None,
        block_ids: list[int] | None = None,
        skip_null_blocks: bool = False,
        chunk_filter: Callable[[int], bool] | None = None,
        shard_rank: int | None = None,
        shard_size: int | None = None,
        chunk_mask: Sequence[bool] | None = None,
        tail_key_boundary: int | None = None,
    ) -> Iterable[tuple[int, int, BlockHash | str, int | None]]:
        # Private circular state has no prefix key, even when its block size
        # happens to be divisible by the request's hashing unit.
        # 非可缓存组（如私有循环状态）不产生池 key，即使块大小刚好能整除 hash 粒度。
        if self.cache_coordinator is not None and kv_cache_group_id not in self.cache_coordinator.cacheable_group_ids:
            return
        # 没有 hash 就没有 key 的尾部标识，无法命中任何池数据。
        if not block_hashes:
            return
        logical_block_size = self.get_block_size(kv_cache_group_id)
        # partial hash hits：允许命中停在 hash 边界，value 仍是完整逻辑页。
        partial = bool(self.cache_coordinator is not None and self.cache_coordinator.enable_partial_hash_hits)
        num_logical_blocks = cdiv(token_len, logical_block_size) if token_len > 0 else 0
        if not partial:
            # 非 partial 模式需要先把细粒度 hash 合并成逻辑块级 hash。
            grouped_hashes = get_block_hashes(block_hashes, logical_block_size, self.hash_block_size)
            if not grouped_hashes:
                return
            # 实际可产出的块数还受已提交 hash 数限制，避免发出没有 hash 的 key。
            num_logical_blocks = min(len(grouped_hashes), num_logical_blocks)
        # block_ids 通常只覆盖“最近分配”的块，用偏移把它对齐到逻辑块末尾。
        block_id_offset = max(num_logical_blocks - len(block_ids), 0) if block_ids is not None else 0
        # 起点取三者最大：mask_num（已缓存）、block_id_offset（分配表起点）、0。
        first_chunk = max(0, cdiv(mask_num, logical_block_size), block_id_offset)
        chunk_ids: Iterable[int] = range(first_chunk, num_logical_blocks)
        if chunk_mask is not None:
            # Unlike transfer-range masks, a short lookup/store mask excludes
            # chunks beyond its end. compress stops at the shorter iterator.
            # 短掩码会截断尾部块：compress 以较短一方为准，超出掩码范围的块被排除。
            chunk_ids = compress(chunk_ids, chunk_mask[first_chunk:num_logical_blocks])
        # candidate_index 只统计“通过前面过滤”的候选，保证分片轮转不被跳过的块打乱。
        candidate_index = 0

        for chunk_id in chunk_ids:
            start_idx = chunk_id * logical_block_size
            # 最后一块可能不足一个逻辑块，用 token_len 截断。
            end_idx = min(start_idx + logical_block_size, token_len)
            # 空区间（如 token_len 恰好在块边界）没有可传输内容。
            if end_idx <= start_idx:
                continue
            # 调用方的 chunk 级过滤器（水位/命中/mask）在此生效。
            if chunk_filter is not None and not chunk_filter(start_idx):
                continue
            block_id = None
            if block_ids is not None:
                # 把逻辑块下标平移回 block_ids 的局部下标。
                block_idx = start_idx // logical_block_size - block_id_offset
                # 该块不在本次分配表覆盖范围内，跳过。
                if block_idx < 0 or block_idx >= len(block_ids):
                    continue
                block_id = block_ids[block_idx]
                # null block（0）表示槽位已释放，不能把它的地址当有效数据。
                if skip_null_blocks and block_id <= 0:
                    continue
            # shard 过滤：只有 candidate_index % shard_size == shard_rank 的块归本 rank。
            shard_allows = (
                shard_rank is None
                or shard_size is None
                or shard_size <= 1
                or candidate_index % shard_size == shard_rank
            )
            candidate_index += 1
            # 不属于本 rank 的块直接跳过（但已被计入轮转序号，保证各 rank 划分一致）。
            if not shard_allows:
                continue
            if partial:
                # 尾块可用 tail_key_boundary 指定一个更靠后的 hash 边界（组仲裁的结果）。
                boundary = tail_key_boundary if end_idx == token_len and tail_key_boundary is not None else end_idx
                # hash 以 hash_block_size 为单位编号，减 1 得到 block_hashes 下标。
                hash_index = boundary // self.hash_block_size - 1
                if hash_index < 0 or hash_index >= len(block_hashes):
                    raise ValueError("Missing committed hash for a Store chunk")
                chunk_hash = block_hashes[hash_index]
            else:
                # 非 partial：直接用块级合并后的 hash。
                chunk_hash = grouped_hashes[chunk_id]
            # Partial-hit keys name a recoverable hash boundary, but their
            # values contain the whole physical page (or Mamba checkpoint).
            # key 指向 hash 边界，但 value 必须是完整物理页：因此把 end 扩到整块。
            if partial:
                end_idx = start_idx + logical_block_size
            yield start_idx, end_idx, chunk_hash, block_id

    # 【阅读提示】逐 chunk 产出 (start, end, PoolKey)，key = 组前缀 + chunk hash。
    # hash 分组、shard 切分、partial-hit 边界与 null block 跳过都在 _iter_token_chunks。
    def process_tokens(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        cache_family: str | None = None,
    ) -> Iterable[tuple[int, int, PoolKey]]:
        """Process the tokens and return the corresponding cache engine keys."""
        # 对每个 chunk 现构造 PoolKey：需要完整对象（排序/比较）时才走这条路径。
        for start, end, hash_val, _ in self._iter_token_chunks(
            token_len,
            block_hashes,
            mask_num,
            kv_cache_group_id,
            cache_role,
            cache_family,
        ):
            yield (
                start,
                end,
                # hash 统一转成字符串，保证与池中已有 key 的线格式一致。
                self._make_key_by_hash(
                    block_hash_to_str(hash_val),
                    kv_cache_group_id=kv_cache_group_id,
                    cache_role=cache_role,
                    cache_family=cache_family,
                ),
            )

    def process_token_key_strings(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        chunk_filter: Callable[[int], bool] | None = None,
        chunk_mask: Sequence[bool] | None = None,
    ) -> Iterable[tuple[int, int, str, BlockHash | str]]:
        """Yield cache key strings directly without materializing PoolKey objects."""
        # 前缀只算一次，循环内只做字符串拼接，避免每个 chunk 重复格式化。
        prefix = self._get_key_prefix(kv_cache_group_id)
        for start, end, hash_val, _ in self._iter_token_chunks(
            token_len,
            block_hashes,
            mask_num,
            kv_cache_group_id,
            chunk_filter=chunk_filter,
            chunk_mask=chunk_mask,
        ):
            # 线格式 = 组前缀 + hash 的 hex 文本；同时返回原始 hash 供上层复用。
            yield start, end, prefix + block_hash_to_str(hash_val), hash_val

    def process_token_key_strings_with_block_ids(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        block_ids: list[int],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        skip_null_blocks: bool = False,
        chunk_filter: Callable[[int], bool] | None = None,
        shard_rank: int | None = None,
        shard_size: int | None = None,
        chunk_mask: Sequence[bool] | None = None,
        tail_key_boundary: int | None = None,
    ) -> Iterable[tuple[int, int, str, BlockHash | str, int]]:
        """Yield cache key strings and resolved block ids without PoolKey allocation."""
        prefix = self._get_key_prefix(kv_cache_group_id)
        for start, end, hash_val, block_id in self._iter_token_chunks(
            token_len,
            block_hashes,
            mask_num,
            kv_cache_group_id,
            block_ids=block_ids,
            skip_null_blocks=skip_null_blocks,
            chunk_filter=chunk_filter,
            shard_rank=shard_rank,
            shard_size=shard_size,
            chunk_mask=chunk_mask,
            tail_key_boundary=tail_key_boundary,
        ):
            # 该路径始终传了 block_ids，所以 block_id 必为 int；断言兼作类型收窄。
            assert block_id is not None
            # 多返回 block_id，调用方据此取地址，避免再由 start 反推块号。
            yield start, end, prefix + block_hash_to_str(hash_val), hash_val, block_id

    def decode_adaptor_prefill_pp(self, key, addr, size, kv_cache_group_id: int = 0, cache_role: str = "kv"):
        # 无 PP 分区或只有单分区时，逻辑 key 与物理 key 一一对应，直接原样返回。
        if self.partitions is None or len(self.partitions) == 1:
            return key, addr, size

        new_key = []
        new_addr = []
        new_size = []

        group_num_layers = self.group_num_layers.get(cache_role, {}).get(kv_cache_group_id, 0)
        for i, (addr_list, size_list) in enumerate(zip(addr, size)):
            # 先用“每层 entry 数”估算单层占多少 entry；无层信息时按 2 个保守估计。
            caches_per_layer = len(addr_list) // group_num_layers if group_num_layers else 2
            caches_per_layer = max(caches_per_layer, 1)
            start = 0
            for j, part in enumerate(self.partitions):
                # 最后一个分区吃掉剩余全部 entry，避免整数除不尽时丢尾部。
                end = len(addr_list) if j == len(self.partitions) - 1 else start + part * caches_per_layer
                # 只替换第一处 @pp_rank:0：其余字段（dcp/group/hash）在所有分区上保持一致。
                new_str = key[i].replace(  # type: ignore[attr-defined]
                    "@pp_rank:0", f"@pp_rank:{j}", 1
                )
                new_key.append(new_str)
                # 地址按分区连续切片，保证每个物理 key 只拿自己那份 entry。
                new_addr.append(addr_list[start:end])
                new_size.append(size_list[start:end])
                start = end
        return new_key, new_addr, new_size


def normalize_block_ids_by_group(block_ids: tuple[list[int], ...] | list[int] | list[list[int]]) -> list[list[int]]:
    # tuple 视为逐组序列（vLLM 新版传 tuple），逐组 copy 防止外部后续修改。
    if isinstance(block_ids, tuple):
        return [group.copy() for group in block_ids]
    if isinstance(block_ids, list):
        # 空列表视为“有一个空组”，保证下游 group 0 始终存在。
        if not block_ids:
            return [[]]
        # 嵌套 list：已经是逐组结构，逐组 copy 后返回。
        if isinstance(block_ids[0], list):
            grouped_block_ids = cast(list[list[int]], block_ids)
            return [group.copy() for group in grouped_block_ids]
        # 扁平 list：按单组旧格式包装。
        flat_block_ids = cast(list[int], block_ids)
        return [flat_block_ids.copy()]
    raise ValueError(f"Unsupported block_ids type {type(block_ids)}")


def get_block_hashes(
    block_hashes: BlockHashList | list[str],
    group_block_size: int,
    hash_block_size: int,
) -> Sequence[BlockHash | str]:
    # 粒度一致时零成本直接返回，避免包装对象带来的间接寻址。
    if group_block_size == hash_block_size:
        return block_hashes
    # 组粒度必须是 hash 粒度的整数倍；否则无法按固定倍数合并。
    assert group_block_size % hash_block_size == 0, "block_size must be divisible by hash_block_size"
    # 懒合并：只有真正访问到某个组 hash 时才解析对应的细粒度 hash。
    return _LazyGroupedBlockHashList(block_hashes, group_block_size // hash_block_size)


class _LazyGroupedBlockHashList(Sequence[BlockHash | str]):
    def __init__(self, block_hashes: Sequence[BlockHash | str], scale_factor: int) -> None:
        self._block_hashes = block_hashes
        # scale_factor = 一个组块包含几个 hash 块。
        self._scale_factor = scale_factor
        # 向下取整：尾部不足一组块的 hash 不构成完整组块。
        self._length = len(block_hashes) // scale_factor

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index):
        # 切片按索引逐个取值，保证返回的仍是懒合并后的组 hash 序列。
        if isinstance(index, slice):
            return [self[idx] for idx in range(*index.indices(self._length))]
        # 支持负下标，越界统一抛 IndexError。
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        # Chained hashes make the final fine-grained hash identify the
        # complete larger block. Resolve it lazily so filtered paths avoid
        # traversing hashes for chunks they will not use.
        # 链式 hash 中“最后一个细粒度 hash”代表整个组块，取它作为组级标识。
        return self._block_hashes[(index + 1) * self._scale_factor - 1]


def block_hash_to_str(block_hash: BlockHash | str) -> str:
    # 统一成 hex 文本：bytes 转 hex，str 原样返回，保证 key 尾部格式一致。
    return block_hash if isinstance(block_hash, str) else block_hash.hex()


def block_hash_to_bytes(block_hash: BlockHash | str) -> bytes:
    # 64 位十六进制文本按 bytes.fromhex 还原，与 bytes 形式的 hash 等价。
    if isinstance(block_hash, str):
        if len(block_hash) == 64:
            try:
                return bytes.fromhex(block_hash)
            except ValueError:
                pass
        # 非 hex 文本（异常/自定义 id）退化为 UTF-8 编码，保证仍可哈希。
        return block_hash.encode("utf-8")
    return bytes(block_hash)


class TailKeyBoundary(NamedTuple):
    """Hash key of a group's final restored page, independent of hit length.

    Group arbitration can shorten a hit inside a page whose stored key names
    a later hash boundary. This selects that value; it does not extend the hit.
    """

    # 哪个组需要这个尾页边界。
    group_id: int
    # 尾页应使用的 hash 边界（token 数），只是 key 选择，不改变命中长度。
    num_tokens: int


@dataclass
class StoreLookupResult:
    # 本次 lookup 实际命中的 token 数（可能被组仲裁截短）。
    hit_length: int
    # 各组尾页的 key 边界提示；默认空表示无需特殊处理。
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()


class BoundaryPut(NamedTuple):
    """Core-owned state snapshot or attention proof for an exact prefix key."""

    # 该边界快照属于哪个 cache group。
    group_id: int
    # 物理 block id：决定从哪块内存取整页/checkpoint 数据。
    block_id: int
    # 边界 token 数：必须以 hash_block_size 为粒度，用于定位已提交 hash。
    num_tokens: int


# Parameters related to the connector metadata
@dataclass
class LoadSpec:
    # Number of tokens cached in vLLM
    # vLLM 本地前缀缓存已覆盖的 token 数；读取起点不得早于它。
    vllm_cached_tokens: int
    # Number of tokens that are cached in kvpool
    # 池中命中的 token 数（可能被组仲裁截短）。
    kvpool_cached_tokens: int
    # Whether the scheduler allow us to load the tokens
    # 为 False 时元数据不应携带加载意图，保存也不能据此裁剪区间。
    can_load: bool
    # Raw KVPool hit length used to avoid storing an already pooled prefix.
    # 原始命中长度（未截断），用于避免把已在池中的前缀重复写回。
    kvpool_store_skip_tokens: int | None = None

    # 本次请求实际长度；0 表示沿用调度侧另行提供的长度。
    token_len: int = 0

    # Distinguish the preceding step of this request from external prefix hits.
    # 区分“上一步自己算的 KV”与“外部前缀命中”，影响 partial tail 的发布时机。
    layerwise_previous_step: bool = False
    # Append protocol extensions to preserve legacy positional construction.
    # 追加而非插在中间：老代码按位置传参时字段含义不会错位。
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()

    @property
    def pool_hit_tokens(self) -> int:
        """External pool coverage in tokens.

        Prefers the raw store-skip hit when the store reported one, else the
        cached hit length. Load-range planning and save-range clamping share
        this resolution; policies that must ignore the raw hit (eagle drafts,
        hybrid groups that are not all cacheable) keep guards at call sites.
        """
        # 有原始命中长度时优先用它：它比截断后的 kvpool_cached_tokens 更完整。
        return self.kvpool_store_skip_tokens if self.kvpool_store_skip_tokens is not None else self.kvpool_cached_tokens

    def clamp_save_start(self, start_block: int, block_size: int) -> int:
        """Clamp ``start_block`` up past blocks the pool hit already covers.

        No-op unless the hit is loadable (``can_load``): an unloadable hit
        never trims the save range.
        """
        # 命中不可加载时不做裁剪：否则会漏存本来需要写回池的区间。
        if not self.can_load:
            return start_block
        # 命中长度向下对齐到块，只裁掉完整覆盖的块，不切半块。
        return max(start_block, self.pool_hit_tokens // block_size)


@dataclass(init=False)
class RequestTracker:
    # Request id
    req_id: str
    # 本步调度结束后请求的总 token 数（含本步新算出的部分）。
    token_len: int

    # The block ids that has been allocated so far, grouped by KV cache group.
    # NOTE: allocated blocks could be more than the number of tokens.
    # 逐组已分配 block id；同一块可能被反复分配，长度不保证等于 token 数。
    allocated_block_ids_by_group: list[list[int]]

    # The number of tokens that has been savd
    # 单调推进的保存水位：只有成功写入后才允许前进。
    num_saved_tokens: int = 0

    # The token ids that has been scheduled so far
    # NOTE: This field will only be used when you enable kv-event
    # KV 事件专用；未开启事件时为 None，避免无谓的历史拷贝。
    token_ids: list[int] | None = None

    # Full prompt length before chunk truncation, used by sparse retention masks.
    # 稀疏保留掩码需要知道“完整 prompt 长度”，chunk 截断后的长度不够用。
    num_prompt_tokens: int | None = None

    # End of the range being (re)prefilled. For a resumed request this also
    # includes previously generated tokens, so decode-only offload does not
    # publish intermediate recomputation state.
    # 恢复请求的 prefill 终点会包含历史生成 token，用于界定 partial tail 的发布范围。
    prefill_end_tokens: int | None = None
    # GPA 地址视图：worker 侧据此快速取地址，避免每步重建。
    block_gvas: list[int] = field(default_factory=list)
    block_gvas_by_group: list[list[int]] = field(default_factory=list)
    # block_gvas 只覆盖尾部一段时的起始偏移，以及最后一个块的地址（partial 用）。
    gva_block_offset: int = 0
    last_block_gva: int | None = None

    # Number of speculative scratch blocks for each Mamba cache group.
    # Mamba 组的投机草稿块数量，用于回填被移动/置 null 的旧槽位。
    num_mamba_speculative_blocks_by_group: dict[int, int] | None = None

    # 逐组块大小，Mamba 槽位回填需要按块换算。
    block_sizes: list[int] | None = None
    # 标记 partial tail 是否已发布，防止同一边界重复发 KV 事件。
    partial_tail_sent: bool = False

    def __init__(
        self,
        req_id: str,
        token_len: int,
        allocated_block_ids_by_group: list[list[int]] | None = None,
        allocated_block_ids: list[int] | list[list[int]] | None = None,
        num_saved_tokens: int = 0,
        token_ids: list[int] | None = None,
        num_prompt_tokens: int | None = None,
        prefill_end_tokens: int | None = None,
        block_gvas: list[int] | None = None,
        block_gvas_by_group: list[list[int]] | None = None,
        gva_block_offset: int = 0,
        last_block_gva: int | None = None,
        num_mamba_speculative_blocks_by_group: dict[int, int] | None = None,
        block_sizes: list[int] | None = None,
        partial_tail_sent: bool = False,
    ) -> None:
        self.req_id = req_id
        self.token_len = token_len
        self.num_mamba_speculative_blocks_by_group = num_mamba_speculative_blocks_by_group
        block_ids = allocated_block_ids_by_group
        # 新参数 allocated_block_ids_by_group 优先；否则把旧扁平/tuple 参数归一化成逐组结构。
        if block_ids is None:
            block_ids = normalize_block_ids_by_group(allocated_block_ids or [])
        self.allocated_block_ids_by_group = block_ids
        self.num_saved_tokens = num_saved_tokens
        self.token_ids = token_ids
        self.num_prompt_tokens = num_prompt_tokens
        self.prefill_end_tokens = prefill_end_tokens
        # 显式给 None 时用空列表而不是共享默认值，避免跨实例串数据。
        self.block_gvas = [] if block_gvas is None else block_gvas
        self.block_gvas_by_group = block_gvas_by_group if block_gvas_by_group is not None else []
        self.gva_block_offset = gva_block_offset
        self.last_block_gva = last_block_gva
        self.block_sizes = block_sizes
        self.partial_tail_sent = partial_tail_sent

    @property
    def allocated_block_ids(self) -> list[int]:
        # 兼容旧单组视图：只暴露第 0 组，组信息仍保留在 by_group 里。
        return self.allocated_block_ids_by_group[0] if self.allocated_block_ids_by_group else []

    @allocated_block_ids.setter
    def allocated_block_ids(self, block_ids: list[int] | list[list[int]]) -> None:
        # 旧代码写扁平列表时也走统一归一化，保证内部始终是逐组结构。
        self.allocated_block_ids_by_group = normalize_block_ids_by_group(block_ids)

    def update(
        self,
        new_block_ids: tuple[list[int], ...] | list[int],
        num_computed_tokens: int = 0,
    ) -> None:
        """Update the request tracker when a running request is scheduled again."""
        normalized = normalize_block_ids_by_group(new_block_ids)
        # 出现新组时先补齐空组，保证后面按下标 extend 不会越界。
        if len(normalized) > len(self.allocated_block_ids_by_group):
            self.allocated_block_ids_by_group.extend(
                [[] for _ in range(len(normalized) - len(self.allocated_block_ids_by_group))]
            )
        for group_id, ids in enumerate(normalized):
            # 先修正 Mamba 投机块造成的旧槽位失效，再追加新分配的块。
            self.update_mamba_spec_blocks(ids, group_id, num_computed_tokens)
            self.allocated_block_ids_by_group[group_id].extend(ids)

    def update_mamba_spec_blocks(self, block_ids: list[int], kv_cache_group_id: int, num_computed_tokens: int):
        """
        for mamba align groups, each step will:
            - Firstly, remove some previous blocks and append some necessary null blocks
            - Secondly, move the speculative blocks(maybe all or partially) to the last position for reuse
            - Finally, allocate a new block
        so, if a speculative block is moved to last position and replaced with null block,
        we also need to update the previous allocated_block_ids to 0.
        """
        # 仅对配置了投机块数量的 Mamba 组生效；其他组直接跳过。
        if (
            self.num_mamba_speculative_blocks_by_group is not None
            and (num_speculative_blocks := self.num_mamba_speculative_blocks_by_group.get(kv_cache_group_id))
            is not None
        ):
            assert self.block_sizes is not None and len(self.block_sizes) > kv_cache_group_id
            # 已被计算越过“投机窗口”的块数：这些旧块要被置 null，槽位留给新数据。
            num_skipped_blocks = (
                max(num_computed_tokens - num_speculative_blocks - 1, 0) // self.block_sizes[kv_cache_group_id]
            )
            # 不能超过实际已记录的块数，避免负下标/越界。
            num_skipped_blocks = min(len(self.allocated_block_ids_by_group[kv_cache_group_id]), num_skipped_blocks)
            if num_skipped_blocks > 0:
                # 用 0（null block）覆盖旧块：地址不可再被当作有效数据使用。
                self.allocated_block_ids_by_group[kv_cache_group_id][:num_skipped_blocks] = [0] * num_skipped_blocks
            # 没有新块或没有投机块时，后面的“移到末尾”逻辑无意义。
            if not block_ids or num_speculative_blocks <= 0:
                return
            # 最后一个块是新分配块，不能算进可复用的投机块。
            mask_spec_count = min(len(block_ids) - 1, num_speculative_blocks)
            group_block_ids = self.allocated_block_ids_by_group[kv_cache_group_id]
            if mask_spec_count >= num_speculative_blocks:
                # 全部投机块都被替换：把旧记录末尾整段置 null。
                group_block_ids[-num_speculative_blocks:] = [0] * num_speculative_blocks
            else:
                # 只有部分投机块被复用：只置 null 对应那一段（注意负下标区间语义）。
                group_block_ids[-num_speculative_blocks : mask_spec_count - num_speculative_blocks] = [0] * (
                    mask_spec_count
                )


# 【阅读提示】worker 执行一次 load/save 的完整描述：逐组 block 表、block_hashes、
# LoadSpec、保存区间 save_start/save_end、boundary_puts、逐组 mask 与 numpy 视图。
# from_request_tracker 负责折算“本次要不要存、从哪存到哪”。
@dataclass(init=False)
class ReqMeta:
    # Request id
    req_id: str
    # End token for full-block KV save.
    # 本次允许保存到的 token 上界（已按传输粒度向下对齐）。
    save_end_token: int
    # Token length after this scheduled step finishes.
    # 本步结束后的请求总长度，用于计算 partial tail 与事件区间。
    target_token_len: int
    # 逐组 block 表；不同 cache group 的分配顺序与数量可以不同。
    block_ids_by_group: list[list[int]]

    # 请求级链式 hash；按 hash_block_size 排列，尾部才对应最新 token。
    block_hashes: list[BlockHash]

    # First token that has not been saved before this metadata was built.
    # 构建元数据时的“未保存起点”，即上一轮的水位快照。
    save_start_token: int = 0

    # Tokens computed before this step of an uninterrupted running request.
    # 连续运行请求在本步前已算出的 token 数，用于判断是否重算。
    computed_prefix_tokens: int = 0

    # 调度侧是否允许保存；False 表示请求已被抢占/不可写。
    can_save: bool | None = None
    # load_spec
    # 加载计划；非 None 且 can_load 时本元数据只负责读，不再写。
    load_spec: LoadSpec | None = None

    # 是否为 prefill 的最后一个 chunk（影响 partial tail 的发布）。
    is_last_chunk: bool | None = None

    # 本步计算的 NPU 事件；发送线程在首次 put 前 synchronize 一次。
    current_event: torch.npu.Event | None = None
    # 本元数据涉及的组；None 时按 [0] 处理。
    kv_cache_group_ids: list[int] | None = None
    # 逐组是否跳过 null block（0）：被释放的槽位不能写到旧 key 下。
    skip_null_blocks_by_group: list[bool] | None = None
    # 完整 prompt 长度，供 store_mask 计算稀疏保留边界。
    num_prompt_tokens: int | None = None

    # The following parameters are only used for kv event generation
    # TODO: add lora_request which used for gen lora_id/lora_name in kv event
    # 仅 KV 事件需要：本元数据覆盖区间的 token 快照（非完整历史）。
    token_ids: list[int] | None = None
    # 原始（未合并）块大小，事件里需要按 Core 粒度还原。
    original_block_size: list[int] | int | None = None

    # 事件标识：同一 event_id 的完成计数由 scheduler 汇总成 quorum。
    event_id: int | None = None
    # Monotonic identity of one queued store operation. Unlike req_id, this
    # value is never reused while the engine is alive, so an old asynchronous
    # operation cannot update the save progress of a new request generation
    # that happens to reuse the same req_id.
    # 排队保存操作的单调代际 id：req_id 复用时用它区分新旧两次保存。
    store_job_id: int | None = None
    # Core 持有的整页/checkpoint 快照列表，按逻辑 hash 边界单独 put。
    boundary_puts: list[BoundaryPut] | None = None
    # 本元数据对应的已完成 token 长度（通常等于 target_token_len）。
    completed_token_len: int | None = None
    # 是否在本轮发布 partial tail 事件（每个请求只发一次）。
    publish_partial_tail: bool = False

    def __init__(
        self,
        req_id: str,
        token_len_chunk: int | None = None,
        block_ids_by_group: list[list[int]] | None = None,
        block_hashes: list[BlockHash] | None = None,
        can_save: bool | None = None,
        load_spec: LoadSpec | None = None,
        is_last_chunk: bool | None = None,
        current_event: torch.npu.Event | None = None,
        kv_cache_group_ids: list[int] | None = None,
        skip_null_blocks_by_group: list[bool] | None = None,
        num_prompt_tokens: int | None = None,
        token_ids: list[int] | None = None,
        original_block_size: list[int] | int | None = None,
        block_ids: list[int] | list[list[int]] | None = None,
        event_id: int | None = None,
        store_job_id: int | None = None,
        save_end_token: int | None = None,
        target_token_len: int | None = None,
        save_start_token: int = 0,
        last_block_gva: int | None = None,
        partial_block_index: int | None = None,
        block_ids_np: np.ndarray | None = None,
        block_ids_by_group_np: list[np.ndarray] | None = None,
        block_gvas_np: np.ndarray | None = None,
        block_gvas_by_group_np: list[np.ndarray] | None = None,
        gva_block_offset: int = 0,
        load_block_gvas_np: np.ndarray | None = None,
        load_block_gvas_by_group_np: list[np.ndarray] | None = None,
        load_gva_block_offset: int = 0,
        partial_save_gva_per_group: list[int] | None = None,
        partial_load_gva_per_group: list[int] | None = None,
        save_block_keys: list[str | None] | None = None,
        save_key_block_offset: int = 0,
        save_last_block_key: str | None = None,
        load_block_keys: list[str | None] | None = None,
        load_key_block_offset: int = 0,
        load_last_block_key: str | None = None,
        load_keys: list[str] | None = None,
        boundary_puts: list[BoundaryPut] | None = None,
        completed_token_len: int | None = None,
        publish_partial_tail: bool = False,
        computed_prefix_tokens: int = 0,
    ) -> None:
        # 旧调用方可能只给 save_end_token：此时用它同时充当“本步长度”。
        if token_len_chunk is None:
            token_len_chunk = 0 if save_end_token is None else save_end_token
        self.req_id = req_id
        self.token_len_chunk = token_len_chunk
        # 未显式给出时，保存上界与目标长度都退化为本步长度，保持旧语义。
        self.save_end_token = token_len_chunk if save_end_token is None else save_end_token
        self.target_token_len = token_len_chunk if target_token_len is None else target_token_len
        self.save_start_token = save_start_token
        self.computed_prefix_tokens = computed_prefix_tokens
        # 只给扁平 block_ids 时归一化成逐组结构；两者都为空则视为一个空组。
        if block_ids_by_group is None:
            block_ids_by_group = normalize_block_ids_by_group(block_ids or [])
        self.block_ids_by_group = block_ids_by_group
        self.block_hashes = [] if block_hashes is None else block_hashes
        self.can_save = can_save
        self.load_spec = load_spec
        self.is_last_chunk = is_last_chunk
        self.current_event = current_event
        self.kv_cache_group_ids = kv_cache_group_ids
        self.skip_null_blocks_by_group = skip_null_blocks_by_group
        self.num_prompt_tokens = num_prompt_tokens
        self.token_ids = token_ids
        self.original_block_size = original_block_size
        self.event_id = event_id
        self.store_job_id = store_job_id
        self.boundary_puts = boundary_puts
        self.completed_token_len = completed_token_len
        self.publish_partial_tail = publish_partial_tail
        # layerwise 路径使用的 GPA/按层预计算视图，普通整块路径可能为 None。
        self.last_block_gva = last_block_gva
        self.partial_block_index = partial_block_index
        self.block_ids_np = block_ids_np
        self.block_ids_by_group_np = block_ids_by_group_np
        self.block_gvas_np = block_gvas_np
        self.block_gvas_by_group_np = block_gvas_by_group_np
        self.gva_block_offset = gva_block_offset
        self.load_block_gvas_np = load_block_gvas_np
        self.load_block_gvas_by_group_np = load_block_gvas_by_group_np
        self.load_gva_block_offset = load_gva_block_offset
        # 空列表用默认值填充，避免调用方拿到 None 还要额外判空。
        self.partial_save_gva_per_group = partial_save_gva_per_group or []
        self.partial_load_gva_per_group = partial_load_gva_per_group or []
        # 三个 key 列表做浅拷贝，防止调度侧在 worker 消费期间继续追加。
        self.save_block_keys = [] if save_block_keys is None else list(save_block_keys)
        self.save_key_block_offset = save_key_block_offset
        self.save_last_block_key = save_last_block_key
        self.load_block_keys = [] if load_block_keys is None else list(load_block_keys)
        self.load_key_block_offset = load_key_block_offset
        self.load_last_block_key = load_last_block_key
        self.load_keys = [] if load_keys is None else list(load_keys)

    @property
    def block_ids(self) -> list[int]:
        # 旧单组视图：只返回第 0 组，便于仍按扁平列表使用的调用方。
        return self.block_ids_by_group[0] if self.block_ids_by_group else []

    @block_ids.setter
    def block_ids(self, block_ids: list[int] | list[list[int]]) -> None:
        # 写回时同样归一化，内部始终维护逐组结构。
        self.block_ids_by_group = normalize_block_ids_by_group(block_ids)

    def get_event_token_ids(self, start: int, end: int) -> list[int] | None:
        """Return token ids for an absolute request range.

        Metadata carries only the newly savable suffix to avoid repeatedly
        serializing the full request history during long decode sequences.
        An empty list means this metadata does not cover the requested range.
        """
        # None 表示元数据根本没带 token 快照，与“区间未被覆盖”的空列表语义不同。
        if self.token_ids is None:
            return None
        token_ids_end = self.save_start_token + len(self.token_ids)
        # 请求区间超出本元数据窗口：返回空列表，表示无法提供这段 token。
        if start < self.save_start_token or end > token_ids_end:
            return []
        # 用绝对偏移减去窗口起点，切出 [start,end) 对应的那一段。
        return self.token_ids[start - self.save_start_token : end - self.save_start_token]

    last_block_gva: int | None = None
    partial_block_index: int | None = None
    save_keys: list[str] | None = None
    load_keys: list[str] = field(default_factory=list)
    save_block_keys: list[str | None] = field(default_factory=list)
    save_key_block_offset: int = 0
    save_last_block_key: str | None = None
    load_block_keys: list[str | None] = field(default_factory=list)
    load_key_block_offset: int = 0
    load_last_block_key: str | None = None

    block_ids_np: np.ndarray | None = None
    block_ids_by_group_np: list[np.ndarray] | None = None
    block_gvas_np: np.ndarray | None = None
    block_gvas_by_group_np: list[np.ndarray] | None = None
    gva_block_offset: int = 0
    load_block_gvas_by_group_np: list[np.ndarray] | None = None
    partial_save_gva_per_group: list[int] = field(default_factory=list)
    partial_load_gva_per_group: list[int] = field(default_factory=list)
    # Per-group reachable masks for the layerwise transfer, computed once per
    # scheduler step (None = no filtering, e.g. full-attention groups or when
    # the coordinator is unavailable).
    store_masks: tuple[Sequence[bool] | None, ...] | None = None
    load_masks: tuple[Sequence[bool] | None, ...] | None = None

    # 【阅读提示】保存计划的核心判定：
    #   1) 按传输粒度向下取整得到 num_tokens_to_save，未到 chunk 边界就 skip；
    #   2) 有两个场景仍要存：layerwise 部分块、partial-hash 的 prompt 尾块；
    #   3) 若同一 ReqMeta 带可加载的 LoadSpec，则强制 skip save（避免边读边写）；
    #   4) 通过后才推进 tracker.num_saved_tokens，并截取本次 token_ids 快照。
    @staticmethod
    def from_request_tracker(
        tracker: RequestTracker,
        cache_transfer_granularity: int,
        load_spec: LoadSpec | None = None,
        skip_save: bool | None = False,
        block_hashes: list[BlockHash] | None = None,
        is_last_chunk: bool | None = None,
        discard_partial_chunks: bool = True,
        original_block_size: list[int] | int | None = None,
        kv_cache_group_families: list[str] | None = None,
        save_partial_block: bool = False,
        hash_block_size: int | None = None,
        enable_partial_hash_hits: bool = False,
    ) -> ReqMeta | None:
        """Create the request metadata from a request tracker."""
        # 无 hash 时用空列表占位：后续所有“可保存块数”都会被它限制为 0。
        if block_hashes is None:
            block_hashes = []
        target_token_len = tracker.token_len
        # 先记录旧水位：它既是本次 save_start_token，也用于截取 token_ids 快照。
        previous_saved_tokens = tracker.num_saved_tokens

        # For save operation: do not save if the following condition is met
        # 1. has already been saved before (num_saved_tokens > 0)
        # 2. number of unsaved tokens is not reached the chunk boundary
        # chunk_boundary：下一次允许保存必须越过的传输粒度边界（未对齐就跳过）。
        chunk_boundary = (
            cdiv(tracker.num_saved_tokens + 1, cache_transfer_granularity) * cache_transfer_granularity
            if discard_partial_chunks or enable_partial_hash_hits
            else 0
        )
        # 可保存长度按传输粒度向下对齐；关闭丢弃 partial 时保留原长度。
        num_tokens_to_save = (
            (target_token_len // cache_transfer_granularity * cache_transfer_granularity)
            if discard_partial_chunks or enable_partial_hash_hits
            else target_token_len
        )
        hash_block_size = hash_block_size or cache_transfer_granularity
        # 传输粒度必须是 hash 粒度的整数倍，否则无法把 hash 映射到传输块。
        assert cache_transfer_granularity % hash_block_size == 0
        # Request hashes use hash_block_size, which may be finer than the
        # transfer granularity used to advance num_saved_tokens.
        # 一个传输块包含几个 hash 块；这是水位推进与 hash 下标换算的桥梁。
        hashes_per_transfer_block = cache_transfer_granularity // hash_block_size
        full_block_count = target_token_len // cache_transfer_granularity
        # 已提交 hash 能覆盖多少个完整传输块（向下取整）。
        available_full_block_count = len(block_hashes) // hashes_per_transfer_block
        boundary_without_hash = (
            target_token_len > 0
            and target_token_len % cache_transfer_granularity == 0
            and full_block_count > available_full_block_count
        )
        # Scheduled draft tokens can cross a page before that page has a
        # committed request hash. Do not mark an unsent page as saved.
        # 没有 hash 的块宁可少报：把可保存长度收缩到 hash 实际覆盖的块数。
        if full_block_count > available_full_block_count:
            num_tokens_to_save = available_full_block_count * cache_transfer_granularity
        # 需要保存“不完整尾块”时，记录该尾块下标；否则为 None 表示不做 partial。
        if tracker.last_block_gva is not None and (
            target_token_len % cache_transfer_granularity != 0 or boundary_without_hash
        ):
            # 未对齐时 partial 块就是当前块；对齐但缺 hash 时是前一个块（已被 hash 覆盖的）。
            partial_block_index = (
                full_block_count if target_token_len % cache_transfer_granularity != 0 else full_block_count - 1
            )
        else:
            partial_block_index = None

        # 显式允许 partial 且确实存在“不完整/缺 hash”的尾块时，才走 partial 保存。
        should_save_partial_block = save_partial_block and (
            target_token_len % cache_transfer_granularity != 0 or full_block_count > available_full_block_count
        )
        # prefill 边界：优先用恢复请求的 prefill 终点，其次完整 prompt 长度，最后总长度。
        prefill_end = tracker.prefill_end_tokens or tracker.num_prompt_tokens or target_token_len
        # partial tail 事件只在支持 partial hash hits、允许保存、未发过、且已到达 prefill 边界时发。
        publish_partial_tail = (
            enable_partial_hash_hits
            and not skip_save
            and not tracker.partial_tail_sent
            and target_token_len >= prefill_end
        )
        # 没有越过 chunk 边界、也没有任何 partial 需求时，本次不保存。
        skip_save = skip_save or (
            num_tokens_to_save < chunk_boundary
            and partial_block_index is None
            and not should_save_partial_block
            and not publish_partial_tail
        )
        # A ReqMeta must never carry both a save AND a load.
        # The save would also be wasted work — the bytes are being looked up
        # in the store right now. Later cached_reqs steps save new tokens
        # normally.
        # 读写互斥：同一元数据里既要读又要写等于重复劳动，且可能读到写了一半的数据。
        if load_spec is not None and load_spec.can_load and not save_partial_block:
            skip_save = True
        # 既不保存也不加载：没有必要构造元数据，返回 None 让上层跳过。
        if skip_save and load_spec is None:
            return None

        if not skip_save:
            # partial tail 一旦发布就记标记，避免同一请求在后续步骤重复发事件。
            if publish_partial_tail:
                tracker.partial_tail_sent = True
            # 只有确认本次要保存时才推进水位，且只前进不后退。
            tracker.num_saved_tokens = max(
                tracker.num_saved_tokens,
                num_tokens_to_save,
            )

        token_ids = None
        if tracker.token_ids and not skip_save:
            # The worker consumes metadata asynchronously. Own a stable,
            # bounded snapshot rather than sharing the scheduler's growing
            # full-history list.
            # partial 保存要把尾块 token 也带上；否则只截取到对齐后的水位。
            token_ids_end = target_token_len if should_save_partial_block else num_tokens_to_save
            # copy 出独立快照：worker 异步消费期间调度侧的列表还会继续增长。
            token_ids = tracker.token_ids[previous_saved_tokens:token_ids_end].copy()

        # 不可加载的命中不应作为加载计划下发，统一清成 None。
        if load_spec is not None and load_spec.can_load:
            logger.debug(
                "Scheduled to load %d tokens for request %s",
                load_spec.kvpool_cached_tokens,
                tracker.req_id,
            )
        else:
            load_spec = None
        logger.debug("request:%s, meta save spec:%s, meta load spec:%s", tracker.req_id, not skip_save, load_spec)
        # 组装最终元数据：can_save 用 skip_save 取反，水位推进只发生在上面的显式分支。
        return ReqMeta(
            req_id=tracker.req_id,
            token_len_chunk=num_tokens_to_save,
            save_end_token=num_tokens_to_save,
            target_token_len=target_token_len,
            save_start_token=previous_saved_tokens,
            block_ids_by_group=tracker.allocated_block_ids_by_group,
            can_save=not skip_save,
            load_spec=load_spec,
            block_hashes=block_hashes,
            is_last_chunk=is_last_chunk,
            token_ids=token_ids,
            # A resumed MRV2 request re-prefills prompt + previously generated
            # tokens. Reachability masks must treat that complete range as the
            # prefill boundary for this generation.
            # 恢复请求的 prefill 边界要覆盖“prompt + 历史生成 token”，否则掩码会提前截断。
            num_prompt_tokens=tracker.prefill_end_tokens or tracker.num_prompt_tokens or target_token_len,
            original_block_size=original_block_size,
            last_block_gva=tracker.last_block_gva,
            partial_block_index=partial_block_index,
            # numpy 视图只做零拷贝转换，供 layerwise 数据面快速索引。
            block_ids_np=np.asarray(tracker.allocated_block_ids, dtype=np.int64),
            block_ids_by_group_np=[np.asarray(ids, dtype=np.int64) for ids in tracker.allocated_block_ids_by_group]
            if tracker.allocated_block_ids_by_group
            else None,
            block_gvas_np=np.asarray(tracker.block_gvas, dtype=np.int64),
            block_gvas_by_group_np=[np.asarray(gvas, dtype=np.int64) for gvas in tracker.block_gvas_by_group]
            if hasattr(tracker, "block_gvas_by_group") and tracker.block_gvas_by_group
            else None,
            gva_block_offset=tracker.gva_block_offset,
            # 组号从逐组 block 表的长度推导，保证与 block_ids_by_group 下标一致。
            kv_cache_group_ids=list(range(len(tracker.allocated_block_ids_by_group))),
            # 只有在真正会保存时才允许发布 partial tail 事件。
            publish_partial_tail=publish_partial_tail and not skip_save,
            completed_token_len=target_token_len,
        )


class AscendConnectorMetadata(KVConnectorMetadata):
    def __init__(
        self,
        preempted_req_ids,
        loading_req_ids: set[str] | None = None,
        *,
        cancelled_load_req_ids: set[str] | None = None,
    ):
        # 本步要交给 worker 的请求元数据列表，按调度顺序追加。
        self.requests: list[ReqMeta] = []
        # 被抢占的请求：worker 需要丢弃它们的在途结果并清理 block。
        self.preempted_req_ids = preempted_req_ids
        # 正在进行加载的请求集合；为空时表示本步没有加载任务。
        self.loading_req_ids = loading_req_ids or set()
        # 已取消的加载：完成回调要跳过这些 id，避免误唤醒。
        self.cancelled_load_req_ids = cancelled_load_req_ids if cancelled_load_req_ids is not None else set()
        # 快照批标识；None 表示不是由 snapshot batch 构造的元数据。
        self.snapshot_batch_id: str | None = None

    def add_request(self, req_meta: ReqMeta) -> None:
        """Add a request to the metadata."""
        # 只做追加：顺序即处理顺序，worker 侧按列表自然遍历。
        self.requests.append(req_meta)


@dataclass
class AscendStoreKVConnectorWorkerMetadata(KVConnectorWorkerMetadata):
    # event_id -> 已完成写入的 worker 数；scheduler 用它判断 quorum 是否到齐。
    completed_events: dict[int, int] = field(default_factory=dict)
    """key: event_id, value: completed worker count"""

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        # 跨 worker 汇总要求类型一致，否则字段语义无法对齐。
        assert isinstance(other, AscendStoreKVConnectorWorkerMetadata), (
            "aggregate worker metadata must be type of AscendStoreKVConnectorWorkerMetadata"
        )

        merged: dict[int, int] = dict(self.completed_events)
        for event_id in other.completed_events:
            # 同一 event 的完成数按 worker 累加；不同 event 直接新增。
            if event_id not in merged:
                merged[event_id] = other.completed_events[event_id]
            else:
                merged[event_id] = merged[event_id] + other.completed_events[event_id]
        return AscendStoreKVConnectorWorkerMetadata(merged)
