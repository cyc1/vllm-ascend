# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Mooncake layerwise wire keys and layout-identity helpers."""

# =============================================================================
# 【源码阅读导读】Mooncake layerwise 数据面辅助
#
# 文件职责：
#   封装 Mooncake Store 的 layerwise session 细节：多 buffer 范围、
#   session 生命周期、range 级 put/get。
#
# 在整体链路中的位置：
#   被 mooncake_backend.py 的 layerwise 方法调用。
#
# 阅读顺序 / 关键类：
#   1. session start/end；
#   2. multi_buffer_ranges 的地址/长度展开；
#   3. 失败时的 revoke。
#
# 关键概念：
#   - session：一次 layerwise 读写的逻辑事务；
#   - range：同一层内连续的 KV 区间。
#
# 注意：
#   - session 必须成对 start/end；失败要 revoke，避免悬挂对象。
# =============================================================================

from __future__ import annotations

import hashlib
import json
from copy import copy
from typing import Any

from vllm.config.utils import hash_config
from vllm.distributed.utils import get_pp_indices
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import SlidingWindowSpec, UniformTypeKVCacheSpecs, get_group_layout
from vllm_ascend.core.kv_cache_interface import is_prefix_cacheable


# 【阅读提示】Mooncake 整层对象 key：PP=1 时保持历史 model@hash@rank 协议；
# PP>1 时每个 stage 只持有部分层，必须带 layout namespace 与 pp_rank 才能区分。
def make_block_key(
    model_name: str, block_hash_or_tail: str, head_or_tp_rank: int, *, namespace: str = "", pp_rank: int = 0
) -> str:
    """One object per stage-local layer stack; retain the PP=1 protocol."""
    # 有 namespace 说明按 stage 隔离，pp_rank 必须编进 key
    if namespace:
        return f"{model_name}@{namespace}@pp_rank:{pp_rank}@{block_hash_or_tail}@{head_or_tp_rank}"
    # PP>1 却没有 namespace 会让不同 stage 写到同一个对象，直接拒绝
    if pp_rank:
        raise ValueError("Mooncake PP keys require a layout namespace")
    # PP=1：沿用旧格式，保证升级后仍能读到历史对象
    return f"{model_name}@{block_hash_or_tail}@{head_or_tp_rank}"


# 【阅读提示】为 stage-local 对象生成 namespace：把实际分区、模型/缓存配置一起 hash。
# 分区必须走 vLLM 官方 API（含 VLLM_PP_LAYER_PARTITION），不能假设各 stage 层数相等；
# 也不能混入 worker 本地层归属，否则 scheduler 与各 stage 会算出不同 namespace。
def layerwise_topology_namespace(vllm_config: Any, kv_cache_config: Any = None) -> str:
    """Isolate stage-local objects by the actual partition and model/cache config.

    Use vLLM's partition API, including VLLM_PP_LAYER_PARTITION, rather than
    assuming equal stage sizes. No worker-local layer membership enters this
    hash: the scheduler and every stage must derive the same namespace.
    """
    parallel = vllm_config.parallel_config
    # KVPP（KV layer parallelism，按层切分）开启时，owner-only 对象的布局与普通复制布局不同
    kvpp_size = KVPPConfig.from_vllm_config(vllm_config).size if getattr(vllm_config, "additional_config", None) else 1
    kvpp_namespace = (
        f"kvpp-tp{parallel.tensor_parallel_size}-pcp{parallel.prefill_context_parallel_size}" if kvpp_size > 1 else ""
    )
    # 单 stage 不需要 PP 分区信息；KVPP 的 namespace 仍然要返回
    if parallel.pipeline_parallel_size == 1:
        # Owner-only objects have different sizes and layer offsets from the
        # ordinary replicated layout, even with the same model and TP size.
        return kvpp_namespace
    model = vllm_config.model_config
    partitions = []
    previous_end = 0
    pcp_size = getattr(parallel, "prefill_context_parallel_size", 1)
    for stage in range(parallel.pipeline_parallel_size):
        if pcp_size > 1:
            # vLLM 0.33.0 derives the PP stage from rank // TP, ignoring PCP.
            # Fixed upstream: https://github.com/vllm-project/vllm/pull/65539
            # TODO: Remove with BaseKVPoolWorker's PP/PCP workaround once vLLM
            # 0.33.0 support is dropped.
            # 中文补充：PCP 开启时改用公共分区 API，绕开 0.33.0 的 rank//TP 假设
            start, end = get_pp_indices(model.get_total_num_hidden_layers(), stage, parallel.pipeline_parallel_size)
        else:
            # 无 PCP 时用模型自己的分区逻辑，可识别 VLLM_PP_LAYER_PARTITION
            stage_config = copy(parallel)
            stage_config.rank = stage * parallel.tensor_parallel_size
            start, end = model.get_layers_start_end_indices(stage_config)
        # 分区必须首尾相接且非空，否则对象命名会与实际层不匹配
        if start != previous_end or end <= start:
            raise ValueError("Mooncake PP requires contiguous, nonempty model layer partitions")
        partitions.append((start, end))
        previous_end = end
    # 所有 stage 必须覆盖全部模型层，漏层会让这部分 KV 永远无法入池
    if previous_end != model.get_total_num_hidden_layers():
        raise ValueError("Mooncake PP partitions must cover every model layer")
    # EngineCore rewrites its CacheConfig.block_size to the minimum group
    # block size after spawning workers. Workers still hold the CLI value
    # (e.g. 32 while a DSV4 state group uses 2). Hashing either the raw value
    # or CacheConfig.compute_hash() would split lookup and PUT namespaces.
    # Normalize a copy from the resolved groups shared by both roles; never
    # change the worker's config, which model/cache code still needs.
    # 中文补充：只在副本上归一到最小 block size，保证两侧 hash 输入一致
    cache = copy(vllm_config.cache_config)
    if kv_cache_config is not None and kv_cache_config.kv_cache_groups:
        cache.block_size = min(
            size for group in kv_cache_config.kv_cache_groups for size in group_block_size_signature(group)
        )
    speculative = vllm_config.speculative_config
    # Normalized config copies must not use the object-identity hash cache.
    # 规整过的副本必须绕过按对象身份缓存的 hash，否则会读到旧值
    model_hash = hash_config(model)
    cache_hash = hash_config(cache)
    speculative_hash = hash_config(speculative) if speculative is not None else None
    # 只收录跨进程稳定、两侧都能算出的字段
    identity: tuple[Any, ...] = (
        parallel.tensor_parallel_size,
        partitions,
        model_hash,
        cache_hash,
        cache.cache_dtype,
        cache.block_size,
        speculative_hash,
    )
    # KVPP 布局也属于身份的一部分
    if kvpp_namespace:
        identity += (kvpp_namespace,)
    # 排序后 JSON 再 sha256，得到与 dict 顺序无关的稳定 digest
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return f"mooncake_pp_v3:{digest}"


# PP>1 时如果某个 stage 在某组里没有任何层，就无法完成"所有 stage 都可读"的判断；
# 当前没有 group-owner manifest 协议，因此选择启动期失败而不是静默永久 miss。
def validate_pp_groups(kv_cache_config: Any, parallel_config: Any) -> None:
    """Fail closed when an all-stage readability check cannot be satisfied.

    Empty projected groups need a group-owner manifest shared with the
    scheduler. Until that protocol exists, do not silently report permanent
    misses or ignore a group's state (including draft-only groups).
    """
    # 单 stage 或没有配置时无需校验
    if parallel_config.pipeline_parallel_size == 1 or kv_cache_config is None:
        return
    empty = [index for index, group in enumerate(kv_cache_config.kv_cache_groups) if not group.layer_names]
    if empty:
        raise ValueError(
            f"Mooncake layerwise PP requires each stage to own layers in every KV cache group; empty groups: {empty}. "
            "Use a partition covering all groups, or disable layerwise pooling. Draft-only groups are not supported."
        )


# DCP 分片要求每个缓存组都能按 token 切分：滑动窗口、recurrent/align state 不满足，
# 且所有组的 block size 必须是最小 block size 的整数倍，否则分片边界对不齐。
def validate_dcp_groups(kv_cache_config: Any) -> None:
    """Reject cache groups that cannot be sharded across DCP ranks."""
    if kv_cache_config is None:
        return None
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
    if not groups:
        return None
    group_block_sizes: list[int] = []
    for group in groups:
        # 组可能是单一 spec，也可能是按层打包的 UniformTypeKVCacheSpecs
        spec = get_group_layout(group)
        specs = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
        for sub_spec in specs:
            # 滑动窗口组不在本实现的 DCP 分片支持范围内，直接拒绝
            if isinstance(sub_spec, SlidingWindowSpec):
                raise ValueError("Mooncake layerwise DCP does not support sliding-window cache groups.")
            # align 模式的 recurrent state 组同样不在 DCP 分片支持范围内
            if isinstance(sub_spec, MambaSpec) and getattr(sub_spec, "mamba_cache_mode", None) == "align":
                raise ValueError("Mooncake layerwise DCP does not support recurrent/align-state cache groups.")
            # 显式要求 spec 标记为 dcp_sharded，避免误把不可分片组接进来
            if not getattr(sub_spec, "dcp_sharded", False):
                raise ValueError(
                    "Mooncake layerwise DCP requires every cache group to be DCP-sharded; "
                    f"found {type(sub_spec).__name__}."
                )
        # 不做前缀缓存的组不参与 block size 对齐检查
        if not is_prefix_cacheable(spec):
            continue
        block_size_signature = group_block_size_signature(group)
        # DCP 分片要求组内 block size 唯一，否则无法推导统一的分片坐标
        if len(block_size_signature) != 1:
            raise ValueError(
                "Mooncake layerwise DCP requires one block size per cache group; "
                f"got {block_size_signature} for layers {list(group.layer_names)}."
            )
        group_block_sizes.append(block_size_signature[0])
    if not group_block_sizes:
        return None
    smallest_block_size = min(group_block_sizes)
    # 所有 block size 必须能被最小值整除，分片边界才能对齐
    if any(size % smallest_block_size for size in group_block_sizes):
        raise ValueError(
            "Mooncake layerwise DCP requires every cacheable block size to be a multiple "
            f"of the smallest block size ({smallest_block_size}); got {sorted(set(group_block_sizes))}."
        )


# 提取组的"页大小签名"：scheduler 与 worker 可能用不同包装形态表示同一个组，
# 统一归约成 block size 集合，避免读取单个代表值（会受 dict 顺序影响）。
def group_block_size_signature(group) -> tuple[int, ...]:
    """Per-group page sizes, independent of how the spec is packaged.

    The scheduler and a worker can hold the *same* group in two different
    shapes: one merged spec versus a ``UniformTypeKVCacheSpecs`` mapping every
    layer name to its own spec. Both describe the same pages, so reduce either
    shape to the set of block sizes it contains rather than reading a single
    representative (which depends on dict order).
    """
    spec = get_group_layout(group)
    specs = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
    # set + sorted：去重并固定顺序，保证两侧签名可比较
    return tuple(sorted({int(sub.block_size) for sub in specs}))


# 【阅读提示】hybrid 布局 id 只允许"表示无关"的字段参与：
# 直接 hash spec 对象会因 scheduler/worker 持有不同形态而产生两个不重叠的 key 空间，
# 导致写入与命中各查各的，池子永远不报命中且没有任何报错。
def hybrid_layout_id(kv_cache_config, tp_size: int = 1, *, namespace: str = "") -> str:
    """Namespace every pool key, and must agree across processes.

    Only representation-independent fields participate. Hashing the spec
    objects does *not* work: the scheduler holds one merged spec per group
    while a worker holds the per-layer ``UniformTypeKVCacheSpecs`` for the same
    group, so ``asdict`` yields different JSON on each side. That produced two
    disjoint key spaces — writes landed under one prefix and the hit check
    queried another, so the pool never reported a hit, silently and with no
    error anywhere.

    Without PP, layer membership, group order and page sizes are identical in
    both representations. With PP, membership is stage-local: use the shared
    model/config/partition namespace plus the globally ordered page signatures.
    """
    groups = []
    for group in kv_cache_config.kv_cache_groups:
        # PP projects global groups onto each stage. The model/partition hash
        # supplies the global identity; local membership must not split it.
        # 有 namespace 时忽略本地层名，只保留全局 page 签名
        groups.append(([] if namespace else sorted(group.layer_names), group_block_size_signature(group)))
    # No default= fallback on purpose: anything non-serializable here would have
    # to come from a repr that can differ per process, which is exactly the bug
    # this hash must never reacquire. Fail loudly instead.
    # 中文补充：不做 default 兜底，遇到不可序列化对象直接失败而不是引入进程间差异
    identity = (namespace, tp_size, groups) if namespace else (tp_size, groups)
    encoded = json.dumps(identity, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


# hybrid 模式的 block key：把 layout、group、block_size、hash、head 全部编进去，
# 任何维度不同都必须是不同对象；pp_rank 只在 PP 场景追加。
def hybrid_block_key(
    model: str, layout: str, group: int, block_size: int, block_hash: str, head: int, *, pp_rank: int | None = None
) -> str:
    # pp_rank=None 表示普通（非 PP）路径，不追加后缀以保持历史 key 兼容
    stage = "" if pp_rank is None else f"@pp_rank:{pp_rank}"
    return f"{model}@mooncake_hybrid_v1:{layout}{stage}@group:{group}@block:{block_size}@{block_hash}@{head}"
