# SPDX-License-Identifier: Apache-2.0
"""DSpark prefix ownership, available to the planner without store imports."""

# =============================================================================
# 【源码阅读导读】DSpark 前缀布局
#
# 文件职责：
#   识别 draft-only group，避免把 draft KV 与 target KV 混在一起。
#
# 在整体链路中的位置：
#   DSparkPrefixCache 与 AscendStore 的 group 选择使用。
#
# 阅读顺序 / 关键类：
#   1. draft_only_group_ids。
#
# 关键概念：
#   - draft-only group：只属于 draft 模型的 KV group。
#
# 注意：
#   - 混合布局下要确保 target/draft 的 block 映射一致。
# =============================================================================

from collections.abc import Sequence

from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
    get_group_layout,
)


def draft_only_group_ids(groups: Sequence[KVCacheGroupSpec]) -> tuple[int, ...]:
    """Find groups whose prefix objects live entirely in the draft companion.

    K3.1 mixes target MLA/indexer and draft layers, so its groups still need
    ordinary target hit keys. Other layouts can have separate draft groups,
    for which no ordinary target object is saved. ``is_eagle_group`` marks
    groups containing any draft layer and cannot distinguish these cases.

    Run before scheduler conversion selects one representative layer spec.
    Inspect global specs even when this PP rank has no local layer names.
    """
    result = []
    for group_id, group in enumerate(groups):
        spec = get_group_layout(group)
        specs = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
        if specs and all(getattr(layer_spec, "is_draft", False) for layer_spec in specs):
            result.append(group_id)
    return tuple(result)
