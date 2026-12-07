# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan layerwise cache reuse from native cache groups."""

# =============================================================================
# 【源码阅读导读】Layerwise 共享 buffer 规划
#
# 文件职责：
#   根据 layerwise_num_shared_buffers 规划多层共享同一块 backing，
#   生成 prefetch_layer_map 和 LayerwiseReuseLayout。
#
# 在整体链路中的位置：
#   AscendMultiConnector 的槽位复用依赖这里的布局；worker 用它判断 layerwise_offload。
#
# 阅读顺序 / 关键类：
#   1. LayerwiseCachePlanner.build；
#   2. 共享 buffer 分配与层映射；
#   3. prefetch_layer_map。
#
# 关键概念：
#   - 共享 buffer：多个层复用同一段物理内存；
#   - prefetch：目标层需要等源层保存完；
#   - reuse layout：connector 做槽位释放的依据。
#
# 注意：
#   - 共享布局会改变 kv_cache_tensors，必须与模型 runner 的视图一致。
# =============================================================================

from collections import defaultdict
from math import lcm
from types import MappingProxyType
from typing import Any

from vllm.config import VllmConfig
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec, KVCacheTensor, MambaSpec

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, LegacyMambaSpec
from vllm_ascend.core.kv_cache_interface import is_prefix_cacheable
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import get_backend_class

from .layerwise_cache_layout import (
    CacheReusePolicy,
    LayerwiseCacheConfig,
    LayerwiseReuseLayout,
    SpecReuseRules,
    cache_view_alignment,
    get_cache_views,
    get_layerwise_kv_cache_specs,
    get_physical_layer_index,
)

# 模型类型 -> 复用策略类路径；延迟解析，避免顶层 import 具体模型造成循环依赖。
CACHE_REUSE_POLICIES = MappingProxyType(
    {
        "glm5_next_text": "vllm_ascend.models.glm5next.cache_reuse.GLM5_NEXT_CACHE_REUSE_POLICY",
        "glm_moe_dsa": "vllm_ascend.models.glm5next.cache_reuse.GLM_DSA_CACHE_REUSE_POLICY",
        "deepseek_v4": "vllm_ascend.models.deepseek_v4.cache_reuse.DEEPSEEK_V4_CACHE_REUSE_POLICY",
        "qwen4_exp": "vllm_ascend.models.qwen4_exp.cache_reuse.QWEN4_EXP_CACHE_REUSE_POLICY",
        "qwen4_exp_text": "vllm_ascend.models.qwen4_exp.cache_reuse.QWEN4_EXP_CACHE_REUSE_POLICY",
    }
)


# 按文本模型类型查复用策略；未注册的模型不支持共享 buffer。
def get_cache_reuse_policy(vllm_config: VllmConfig) -> CacheReusePolicy | None:
    # 以文本子模型为准，多模态外层 model_type 不参与判断。
    text_config = getattr(vllm_config.model_config, "hf_text_config", None)
    model_type = getattr(text_config, "model_type", None)
    # 没有字符串 model_type 就无法查表。
    if not isinstance(model_type, str):
        return None
    path = CACHE_REUSE_POLICIES.get(model_type)
    # 命中才解析类路径，未注册即不支持。
    return resolve_obj_by_qualname(path) if path is not None else None


def get_layerwise_ascend_store_config(kv_transfer_config: Any) -> dict[str, Any] | None:
    """Return the extra config for layerwise AscendStore."""
    # AscendStore 的两个 connector 名；MultiConnector 需继续下钻到子 connector。
    store_connectors = ("AscendStoreConnector", "MooncakeConnectorStoreV1")
    connector_name = getattr(kv_transfer_config, "kv_connector", None)
    extra_config = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}
    # MultiConnector：取第一个 AscendStore 子 connector 的配置。
    if connector_name == "MultiConnector":
        for child_config in extra_config.get("connectors", ()):
            if isinstance(child_config, dict) and child_config.get("kv_connector") in store_connectors:
                extra_config = child_config.get("kv_connector_extra_config") or {}
                break
        else:
            # 没有任何 AscendStore 子 connector 即不适用。
            return None
    # 非 MultiConnector 且不是目标 connector，直接不适用。
    elif connector_name not in store_connectors:
        return None

    # 只有开启逐层模式才返回配置。
    if not extra_config.get("use_layerwise", False):
        return None
    # 共享 buffer 会替换 device pool，只有 producer 拥有并规划它。
    if extra_config.get("layerwise_num_shared_buffers") is not None:
        assert getattr(kv_transfer_config, "kv_role", None) == "kv_producer", (
            "Layerwise shared-buffer KV reuse requires kv_role=kv_producer"
        )
    return extra_config


# 只返回使用 GVA 数据面的逐层配置；block-key 后端不适用。
def get_layerwise_gva_config(kv_transfer_config: Any) -> dict[str, Any] | None:
    """Return the config for a layerwise store using GVA."""
    extra_config = get_layerwise_ascend_store_config(kv_transfer_config)
    # 不是逐层 AscendStore 就没有后续判断。
    if extra_config is None:
        return None
    # 后端类声明了数据面；只有 gva 才匹配。
    backend_class = get_backend_class(str(extra_config.get("backend", "mooncake")))
    if backend_class is not None and backend_class.layerwise_data_plane == "gva":
        return extra_config
    return None


# 只返回显式配置了共享槽位数的逐层配置，即真正要做 buffer 复用。
def get_layerwise_offload_config(kv_transfer_config: Any) -> dict[str, Any] | None:
    """Find a layerwise store with an explicit shared-buffer count."""
    extra_config = get_layerwise_ascend_store_config(kv_transfer_config)
    # 缺省槽位数表示不做跨层复用。
    if extra_config is not None and extra_config.get("layerwise_num_shared_buffers") is not None:
        return extra_config
    return None


# 根据原生 cache groups 规划共享 backing、轮转槽位与预取依赖。
class LayerwiseCachePlanner:
    @staticmethod
    # 对具体 spec 类型套用策略；未登记类型默认不可复用。
    def can_reuse_spec(spec: KVCacheSpec, rules: SpecReuseRules | None) -> bool:
        """Apply the rule for the concrete spec type, defaulting to false."""
        # LegacyMambaSpec 归一成 MambaSpec，保证规则表只需登记一种类型。
        spec_type = MambaSpec if type(spec) is LegacyMambaSpec else type(spec)
        # 没有策略或该类型未登记时，一律不允许复用。
        rule = False if rules is None else rules.get(spec_type, False)
        # 规则可以是常量，也可以是依赖实例的判定函数。
        result = rule(spec) if callable(rule) else rule
        # 返回非 bool 视为策略实现错误，尽早抛出。
        if not isinstance(result, bool):
            raise TypeError("Spec reuse rules must return bool")
        return result

    def __init__(
        self,
        config: KVCacheConfig,
        vllm_config: VllmConfig,
        extra_config: dict[str, Any],
        *,
        spec_reuse_rules: SpecReuseRules,
    ) -> None:
        # 保存原生配置；后续 build 只读它，不回写调度侧对象。
        self.config = config
        self.extra_config = extra_config
        self.spec_reuse_rules = spec_reuse_rules
        # cache 条目名 -> 该层的 spec（group spec 已展开到逐层）。
        self.spec_by_entry = get_layerwise_kv_cache_specs(config)
        # cache 条目名 -> 所属 group，用于判断同组层是否共享 block id 空间。
        self.group_id_by_entry = {
            entry_name: group_id
            for group_id, group in enumerate(config.kv_cache_groups)
            for entry_name in group.layer_names
        }
        # target 模型的总隐藏层数；draft 层号会排在其后。
        self.total_layers = vllm_config.model_config.get_total_num_hidden_layers()
        # cache 条目名 -> 物理层号；MTP 层会映射到 total_layers 之后。
        self.layer_id_by_entry = {
            entry_name: get_physical_layer_index(entry_name, self.total_layers) for entry_name in self.spec_by_entry
        }
        # draft/speculative 层不参与 target 的共享轮转。
        self.draft_names = {
            name
            for name, spec in self.spec_by_entry.items()
            if getattr(spec, "is_draft", False) or self.layer_id_by_entry[name] >= self.total_layers
        }
        # 参与复用的 target 物理层号，去重并排序。
        self.target_layer_ids = tuple(
            sorted({index for name, index in self.layer_id_by_entry.items() if name not in self.draft_names})
        )

    def build(self) -> LayerwiseReuseLayout:
        # 解析槽位数/预取深度/独占层；stage_layers 把全局层号投影到本 stage。
        settings = LayerwiseCacheConfig.parse(self.total_layers, self.extra_config, stage_layers=self.target_layer_ids)
        independent = settings.independent_layers
        num_shared_buffers = settings.num_shared_buffers or 0
        native_cache_tensors = self.config.kv_cache_tensors
        num_blocks = self.config.num_blocks
        # Block stride in bytes -> cache entry names eligible for rotation.
        # 按 block_stride 归类可轮转条目：跨度不同无法共用同一槽位布局。
        reusable_entries_by_stride: dict[int, list[str]] = defaultdict(list)
        # Cache entry name -> length of its native cache view in bytes.
        # cache 条目名 -> 原生视图字节数，保证共享视图不缩小原窗口。
        cache_view_sizes: dict[str, int] = {}
        # Each slot is (byte offset in backing, block stride in bytes, entry names).
        # 每个 slot：(backing 内字节偏移, block 跨度, 该槽位容纳的条目名)。
        slot_layouts: list[tuple[int, int, list[str]]] = []
        # backing 当前末尾；后续 slot 依次 round_up 追加。
        backing_bytes = 0
        reusable_entry_names = set()
        if num_shared_buffers:
            # 候选 = 可前缀缓存组 × 非 draft × 非独占 × spec 策略允许。
            reusable_entry_names = {
                entry_name
                for group in self.config.kv_cache_groups
                # 组不支持前缀缓存时，其内容无法按 hash 复用。
                if (
                    is_prefix_cacheable(group.kv_cache_spec)
                    if isinstance(group, KVCacheGroupSpec)
                    else group.prefix_cacheable
                )
                for entry_name in group.layer_names
                # draft 层与 independent 层保持固定 slot，不参与轮转。
                if entry_name not in self.draft_names
                and self.layer_id_by_entry[entry_name] not in independent
                # 最终由模型策略判断该 spec 的状态语义是否可安全复用。
                and self.can_reuse_spec(self.spec_by_entry[entry_name], self.spec_reuse_rules)
            }
        if reusable_entry_names:
            # 还原每个条目在原生 descriptor 中的字节窗口。
            native_cache_views = get_cache_views(self.config, self.spec_by_entry)
            cache_view_sizes = {
                entry_name: view_end - view_start
                for entry_name, (_, view_start, view_end) in native_cache_views.items()
            }
            # Block stride in bytes -> resident slots, each a list of cache entry names.
            # 非常驻（不可轮转）条目按 stride 分组，每组再切成互不冲突的固定槽。
            resident_slots_by_stride: dict[int, list[list[str]]] = defaultdict(list)
            for entry_name, (tensor_index, _, _) in native_cache_views.items():
                block_stride = native_cache_tensors[tensor_index].block_stride
                # 可轮转条目单独收集，后面统一排轮转槽。
                if entry_name in reusable_entry_names:
                    reusable_entries_by_stride[block_stride].append(entry_name)
                    continue
                # Different groups own disjoint block IDs in the device pool.
                # Give each resident of the same group a separate fixed slot.
                group_id = self.group_id_by_entry[entry_name]
                resident_slots = resident_slots_by_stride[block_stride]
                # 同组条目写入同一 block id 的同一字节，必须占不同 slot。
                for slot_entry_names in resident_slots:
                    if all(
                        self.group_id_by_entry[assigned_entry_name] != group_id
                        for assigned_entry_name in slot_entry_names
                    ):
                        slot_entry_names.append(entry_name)
                        break
                else:
                    # 现有 slot 都含同组条目，新开一个固定 slot。
                    resident_slots.append([entry_name])
            # 为每个固定 slot 计算对齐、偏移与容量，并推进 backing 末尾。
            for block_stride, resident_slots in resident_slots_by_stride.items():
                for slot_entry_names in resident_slots:
                    # 同一 slot 内所有 entry 的对齐要求取 lcm。
                    slot_alignment = lcm(
                        *(cache_view_alignment(self.spec_by_entry[entry_name]) for entry_name in slot_entry_names)
                    )
                    # 偏移向上对齐，避免分量跨未对齐边界。
                    slot_offset = round_up(backing_bytes, slot_alignment)
                    slot_layouts.append((slot_offset, block_stride, slot_entry_names))
                    # 容量取组内最大原生视图，保证每个条目都有完整窗口。
                    slot_bytes = max(cache_view_sizes[entry_name] for entry_name in slot_entry_names)
                    backing_bytes = slot_offset + slot_bytes
        # 记录“目标层 -> 必须先保存完的源层”，驱动 worker 的 prefetch 等待。
        save_dependencies_by_layer = defaultdict(set)
        # 真正发生覆盖复用的条目；worker 据此判断哪些层需要恢复。
        rotated_entry_names: set[str] = set()
        # 每个 stride 独立排槽：跨度不同不能共用同一段 backing。
        for block_stride, candidate_entry_names in reusable_entries_by_stride.items():
            # Each pack holds at most one entry per cache group.
            # Start a new pack if the next entry's group is already in the current pack.
            # Cache group ID -> (global layer ID, cache entry name).
            # 一个 pack 内每 group 最多一个条目；同组重复出现时先收尾当前 pack。
            pack: dict[int, tuple[int, str]] = {}
            # Completed packs for this block stride, in the order they were built.
            packs: list[dict[int, tuple[int, str]]] = []
            # 按 (物理层, group, 名称) 排序，保证跨 rank 的规划结果稳定一致。
            for entry_name in sorted(
                candidate_entry_names,
                key=lambda entry_name: (
                    self.layer_id_by_entry[entry_name],
                    self.group_id_by_entry[entry_name],
                    entry_name,
                ),
            ):
                group_id = self.group_id_by_entry[entry_name]
                # 同组已在本 pack 中：先封包，再开始新 pack。
                if group_id in pack:
                    packs.append(pack)
                    pack = {}
                pack[group_id] = (self.layer_id_by_entry[entry_name], entry_name)
            if pack:
                packs.append(pack)
            # 该 stride 所有候选条目的公共对齐要求。
            slot_alignment = lcm(
                *(cache_view_alignment(self.spec_by_entry[entry_name]) for entry_name in candidate_entry_names)
            )
            # 一个轮转 slot 的整块字节数 = num_blocks × stride。
            slot_bytes = num_blocks * block_stride
            # Rotation slot index -> cache entry names assigned to that slot.
            # 轮转 slot 下标 -> 分配到的条目名。
            entries_by_slot: dict[int, list[str]] = {}
            # Rotation slot index -> last entry assigned per cache group.
            # The inner dict maps group IDs to (global layer ID, cache entry name).
            # 轮转 slot 下标 -> 各 group 最后放入的 (层号, 条目名)。
            slot_last_entries: dict[int, dict[int, tuple[int, str]]] = {}
            # 下一次分配从哪个 slot 开始探测。
            next_slot = 0
            # 初始槽位数来自配置；冲突时可动态扩容。
            slot_count = num_shared_buffers
            # 为每个 pack 找一个不与“同组同层”冲突的 slot。
            for pack in packs:
                # 从 next_slot 起环形探测，优先复用已有槽。
                for distance in range(slot_count):
                    slot_index = (next_slot + distance) % slot_count
                    last_entry_by_group = slot_last_entries.get(slot_index, {})
                    # Keep entries from the same layer and group in separate slots.
                    # In one slot, both would write KV to the same bytes for a block ID.
                    # 同组同层条目共享 block id，放同槽会互相覆盖，必须换槽。
                    if not any(
                        layer == last_entry_by_group[group_id][0]
                        for group_id, (layer, _) in pack.items()
                        if group_id in last_entry_by_group
                    ):
                        break
                else:
                    # 所有现有槽都冲突：新增一个轮转槽并扩大槽位数。
                    slot_index = slot_count
                    slot_count += 1
                rotation_slot_entries = entries_by_slot.get(slot_index)
                # 首次使用该槽时在 backing 末尾分配区间。
                if rotation_slot_entries is None:
                    slot_offset = round_up(backing_bytes, slot_alignment)
                    rotation_slot_entries = entries_by_slot[slot_index] = []
                    slot_layouts.append((slot_offset, block_stride, rotation_slot_entries))
                    backing_bytes = slot_offset + slot_bytes
                # 取该槽已记录的组状态，用于建立保存依赖。
                last_entry_by_group = slot_last_entries.setdefault(slot_index, {})
                # 把本 pack 的条目写入槽，并更新每组的最后层。
                for group_id, (layer, entry_name) in pack.items():
                    rotation_slot_entries.append(entry_name)
                    previous_entry = last_entry_by_group.get(group_id)
                    if previous_entry is not None:
                        # This group already used the slot. The current layer must wait
                        # for the previous layer to save its KV before overwriting those bytes.
                        # 该组已用过此槽：当前层必须等前一层保存完才能覆盖。
                        source_layer, source_entry_name = previous_entry
                        save_dependencies_by_layer[layer].add(source_layer)
                        rotated_entry_names.update((source_entry_name, entry_name))
                    last_entry_by_group[group_id] = (layer, entry_name)
                # 下一 pack 从下一个槽继续，形成轮转。
                next_slot = (slot_index + 1) % slot_count
        # 没有保存依赖说明没形成复用，保留空 tensor 让调用方回退原生布局。
        kv_cache_tensors: tuple[KVCacheTensor, ...] = ()
        if save_dependencies_by_layer:
            # 每个 slot 一个 descriptor：size 是整个 backing，offset 指向本槽。
            kv_cache_tensors = tuple(
                KVCacheTensor(
                    size=backing_bytes, layers=entry_names, layer_stride=0, block_stride=block_stride, offset=offset
                )
                for offset, block_stride, entry_names in slot_layouts
            )
        # 返回全局层号索引的布局；worker 再映射到 stage 局部层号。
        return LayerwiseReuseLayout(
            layers=self.target_layer_ids,
            cache_layer_indices=self.layer_id_by_entry,
            kv_cache_tensors=kv_cache_tensors,
            cache_view_sizes=cache_view_sizes,
            prefetch_layer_map={layer: tuple(sorted(sources)) for layer, sources in save_dependencies_by_layer.items()},
            independent_layers=independent,
            num_prefetch_layers=settings.num_prefetch_layers,
            reused_cache_names=frozenset(rotated_entry_names),
            draft_entry_names=frozenset(self.draft_names),
        )


def plan_layerwise_cache_reuse(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
) -> LayerwiseReuseLayout | None:
    """Build the KV buffer layout for prefill offload on one worker rank."""
    # 只有显式配置共享槽位数的逐层 store 才需要规划。
    extra_config = get_layerwise_offload_config(getattr(vllm_config, "kv_transfer_config", None))
    if extra_config is None:
        return None
    # An empty device pool has no byte views to reuse.
    # 空 device pool 没有可切分的字节窗口，直接不做复用。
    if not kv_cache_config.kv_cache_tensors or kv_cache_config.num_blocks == 0 or not kv_cache_config.kv_cache_groups:
        return None
    # 模型必须注册复用策略，否则无法判断哪些 cache 可安全共享。
    policy = get_cache_reuse_policy(vllm_config)
    if policy is None:
        return None
    planner = LayerwiseCachePlanner(
        kv_cache_config,
        vllm_config,
        extra_config,
        spec_reuse_rules=policy.spec_reuse_rules,
    )
    layout = planner.build()
    # 没形成任何层间依赖就不要替换原生 tensor。
    if not layout.has_layer_reuse:
        return None
    backend_name = str(extra_config.get("backend", "mooncake")).strip().lower()
    # 策略必须显式声明可用后端，避免把共享 buffer 静默落到不支持的后端。
    if not policy.supported_backends:
        raise ValueError(
            "Layerwise shared-buffer offload requires an explicitly supported backend. "
            "Remove layerwise_num_shared_buffers for this model."
        )
    # 实际后端不在白名单时拒绝启动，并提示两种修复方式。
    if backend_name not in policy.supported_backends:
        choices = " or ".join(policy.supported_backends)
        raise ValueError(
            f"Layerwise shared-buffer offload requires the {choices} backend. "
            "Select a supported backend or remove layerwise_num_shared_buffers."
        )

    # 被复用的 Mamba 状态必须可对齐恢复，且不能带额外 checkpoint 语义。
    for name in layout.reused_cache_names:
        spec = planner.spec_by_entry[name]
        if isinstance(spec, MambaSpec) and (
            spec.mamba_cache_mode != "align" or spec.num_prefill_checkpoint_blocks != 0
        ):
            raise NotImplementedError(f"Reusable cache {name} has unsupported state semantics: {type(spec).__name__}")
    # 固定 block 数覆盖会破坏规划时的容量假设，要求使用自动 sizing。
    if vllm_config.cache_config.num_gpu_blocks_override is not None:
        raise ValueError("Layerwise offload does not support num_gpu_blocks_override; use automatic block sizing.")
    # 共享 backing 只能建立在 device 常驻 tensor 上。
    if any(tensor.host_resident for tensor in kv_cache_config.kv_cache_tensors) or any(
        getattr(spec, "store_on_host", False) for spec in planner.spec_by_entry.values()
    ):
        raise ValueError("Layerwise offload requires device-resident cache tensors.")
    return layout
