# =============================================================================
# 【源码阅读导读】AscendStoreCoordinator：HBM + Pool 的最长前缀合并
#
# 文件职责：
#   复用 vLLM 各 KVCacheManager 的 find_longest_cache_hit / reachable_block_mask，
#   把“外部池中哪些 hash 存在”伪装成一个 duck-typed BlockPool
#   （ExternalCachedBlockPool），从而得到与本地前缀缓存一致的最长命中语义。
#
# 在整体链路中的位置：
#   worker 侧 lookup_scheduler / scheduler 侧 layerwise lookup 都委托
#   find_reachable_hit_tokens：先按 lookup_mask 查询各 group 实际存在的 hash，
#   再调用 find_longest_cache_hit 求出可达的公共前缀；
#   store_mask / load_mask 则直接复用同一套 manager 规则生成逐块布尔掩码。
#
# 阅读顺序 / 关键类：
#   1. ExternalCachedBlockPool：get_cached_block 用 exists 集合伪造命中。
#   2. AscendStoreCoordinator.__init__：校验 block 粒度、拆分同 spec 的 holder 组。
#   3. find_longest_cache_hit：纯查询路径（load_mask 也走它）。
#   4. find_reachable_hit_tokens：查询 + 可达性合并，scheduler/worker 共用。
#   5. store_mask / lookup_mask：_reachable_masks + manager 的 reachable_block_mask。
#
# 关键概念：
#   - lcm_block_size：所有组 block size 的最小公倍数，作为对齐与页边界。
#   - _HBMBlockHash：标记“该 hash 的完整块已在本地算完”，查询时直接视为存在。
#   - eagle_proof_margin：EAGLE 校验需要的额外证明块。
#   - partial hash hits：命中可停在 hash 边界，而不必整页对齐。
#
# 注意：
#   - 命中长度是各 attention group 的交集，不是任意组的最大值。
#   - Mamba align 组的 reachable mask 可能与 KV 组不同，store_mask 会单独处理。
# =============================================================================

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from functools import lru_cache, partial
from importlib import import_module
from typing import Any, cast
from weakref import proxy

from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashList, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    MambaSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    block_hash_to_bytes,
    get_block_hashes,
    infer_cacheable_group_ids,
)
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1.core.kv_cache_utils import eagle_proof_margin

# 缓存哨兵与 manager 类缓存键：避免每次命中查询重复 import/反射。
_CACHE_MISSING = object()
_MANAGER_CLASS_CACHE_ATTR = "_manager_class_cache"
_REACHABLE_MASK_CACHE_SIZE = 32

# reachable_block_mask 的基础必选参数与可选参数；不同 manager 的实现可能只接受子集。
# kwargs every reachable_block_mask implementation must accept. Used when the
# manager's signature cannot be introspected.
_REACHABLE_MASK_BASE_KWARGS = frozenset(("start_block", "end_block", "alignment_tokens", "kv_cache_spec", "use_eagle"))
_REACHABLE_MASK_OPTIONAL_KWARGS = frozenset(("retention_interval", "num_prompt_tokens", "reachable_boundaries"))
# manager class -> accepted reachable_block_mask parameter names.
# 按 manager 类缓存“可接受参数名”，避免反复做签名反射。
_REACHABLE_MASK_KWARGS_CACHE: dict[type[SingleTypeKVCacheManager], frozenset[str]] = {}

# 组查询回调：返回给定 hash 序列中池内存在的子集；None 表示该组无 reachable 限制。
# Per-group pool query used by the shared reachable hit lookup: returns the
# subset of ``group_block_hashes`` present in the pool (all replicas valid).
# A None ``lookup_mask`` means the group has no reachability limits.
GroupHitQuery = Callable[[int, Sequence[BlockHash | str], Sequence[bool] | None], Iterable[BlockHash | str]]


# 标记“该 hash 对应的完整块已在本地算完”，查询时无需查池即可视为命中。
class _HBMBlockHash(bytes):
    """A hash whose complete hash block is already computed locally."""


class _HBMPrefixBlockHashes(Sequence[BlockHash]):
    """Mark local hashes on access, without expanding per-group hit sets.

    Managers select each group's terminal hash without copying it. That hash
    is local exactly when the complete group block ends within the HBM prefix;
    an interior hash cannot make a larger, partially local block hit.
    """

    # 包装原始 hash 序列，按索引决定是否标记成本地已算，避免为每组复制一份命中集合。
    def __init__(self, block_hashes: Sequence[BlockHash], num_hbm_hashes: int) -> None:
        self._block_hashes = block_hashes
        self._num_hbm_hashes = num_hbm_hashes

    def __len__(self) -> int:
        return len(self._block_hashes)

    # 前 num_hbm_hashes 个 hash 返回 _HBMBlockHash；其余原样返回，切片/负索引保持 list 语义。
    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        # 负索引按 Python 序列语义归一化，越界抛 IndexError。
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        block_hash = self._block_hashes[index]
        # 只有完整落在 HBM 前缀内的块才算本地命中；内部 hash 不能让更大的部分本地块命中。
        if index < self._num_hbm_hashes:
            return cast(BlockHash, _HBMBlockHash(block_hash_to_bytes(block_hash)))
        return block_hash


# 【阅读提示】鸭子类型的 BlockPool：只实现 manager 需要的 get_cached_block/contains。
# exists=None 表示“命中长度已定，只做可达性判断”，此时任何 hash 都视为存在；
# exists 集合按 (group_id, hash_bytes) 记录池中真实存在的块。
class ExternalCachedBlockPool:
    """Duck-typed BlockPool backed by external AscendStore key existence."""

    def __init__(
        self,
        hash_block_size: int,
        exists: set[tuple[int, bytes]] | None = None,
        *,
        num_hash_lookahead_tokens: int = 0,
    ) -> None:
        # exists=None 表示命中长度已定，只需 manager 应用自身可达性；此时任何 hash 都视为存在。
        # exists=None is used for load/store masks where hit length has already
        # been decided and each manager only needs to apply its own reachability.
        self._exists = exists
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.hash_block_size = hash_block_size
        # null_block 标记未命中，_present_block 是伪造的“已缓存”占位块。
        self.null_block = KVCacheBlock(block_id=0)
        self._present_block = KVCacheBlock(block_id=1)

    def get_cached_block(
        self,
        block_hash: BlockHash,
        group_ids: list[int],
    ) -> list[KVCacheBlock] | None:
        # 本地已算块或 exists=None 时直接返回占位块，不查 exists 集合。
        if self._exists is None or isinstance(block_hash, _HBMBlockHash):
            return [self._present_block] * len(group_ids)
        h = block_hash_to_bytes(block_hash)
        # 多组共享同一 block 时必须所有组都存在该 hash，交集语义才成立。
        if all((group_id, h) in self._exists for group_id in group_ids):
            return [self._present_block] * len(group_ids)
        return None

    def contains(self, group_id: int, block_hash: BlockHash) -> bool:
        """Check the exact hash key, not merely its containing physical page."""
        # contains 按精确 (group, hash) 判断，不能只看其所在物理页是否命中。
        return self._exists is not None and (group_id, block_hash_to_bytes(block_hash)) in self._exists


# 【阅读提示】协调器核心：把 KV cache 组按 spec 聚成 attention_groups，
# 再用对应 manager 的规则逐组求最长命中。单个 attention group 走快路径；
# 多组（混合注意力/Mamba/压缩）则迭代收敛到各组都可达的公共前缀。
class AscendStoreCoordinator:
    """Hybrid cache-hit/mask coordinator for AscendStore external KV Pool.

    This mirrors vLLM's external KV coordinator but uses AscendStore's external
    key granularity. Compressed specs already expose raw-token block sizes,
    while transfer addresses remain in cache-domain blocks.
    """

    def __init__(
        self,
        kv_cache_groups: list[KVCacheGroupSpec],
        scheduler_block_size: int,
        hash_block_size: int,
        group_block_sizes: list[int],
        group_cache_families: list[str],
        use_eagle: bool = False,
        retention_interval: int | None = None,
        enable_partial_hash_hits: bool = False,
        num_hash_lookahead_tokens: int = 0,
    ) -> None:
        # 构造期不变量：组数与粒度表一致，调度页是 hash 粒度的整数倍，否则键与页无法对齐。
        assert len(kv_cache_groups) == len(group_block_sizes)
        assert len(kv_cache_groups) == len(group_cache_families)
        assert scheduler_block_size % hash_block_size == 0, (
            f"scheduler_block_size ({scheduler_block_size}) must be a multiple of hash_block_size ({hash_block_size})"
        )

        # 保存组定义与粒度；lcm_block_size 即调度页，也是跨组对齐页。
        self.kv_cache_groups = kv_cache_groups
        self.hash_block_size = hash_block_size
        self.lcm_block_size = scheduler_block_size
        self.use_eagle = vllm_version_is("0.34.0") and use_eagle
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.retention_interval = retention_interval
        # use_eagle 只在 0.34.0 生效；partial hits 来自 Core 的 cache plan，不是连接器选项。
        # Internal capability resolved from Core's cache plan, never an extra
        # connector option. IO still addresses physical pages.
        self.enable_partial_hash_hits = enable_partial_hash_hits
        # Mamba 组的可达性与保存语义和普通 attention 不同，需要单独标记。
        self.mamba_group_ids = {
            group_id
            for group_id, group in enumerate(kv_cache_groups)
            if isinstance(_unwrap_spec(get_group_layout(group)), MambaSpec)
        }
        self.group_block_sizes = group_block_sizes
        self.group_cache_families = group_cache_families
        # 有效块大小可能已被 DCP 放大；每个可缓存组必须能被 hash 粒度整除，
        # 且调度页是其整数倍，保证跨组对齐不切碎任一组的页。
        self.group_effective_block_sizes = list(group_block_sizes)
        self.cacheable_group_ids = infer_cacheable_group_ids(kv_cache_groups)
        for group_id in self.cacheable_group_ids:
            effective_block_size = self.group_effective_block_sizes[group_id]
            assert effective_block_size % hash_block_size == 0, "block_size must be divisible by hash_block_size"
            assert scheduler_block_size % effective_block_size == 0, (
                "scheduler_block_size must be a multiple of each group's effective block_size"
            )

        # EAGLE 组优先用 Core 标记；0.34 下若没有标记则退化为所有组，避免漏掉 draft 校验。
        self.eagle_group_ids: set[int] = set()
        if vllm_version_is("0.34.0"):
            self.eagle_group_ids = {i for i, group in enumerate(kv_cache_groups) if group.is_eagle_group}
        if self.use_eagle and not self.eagle_group_ids:
            self.eagle_group_ids = set(range(len(kv_cache_groups)))

        self._verify_and_split_kv_cache_groups()
        # 可达掩码按 (长度, retention, prompt) 缓存；用 weakref proxy 绑定 self，
        # 避免缓存闭包让 coordinator 无法被 GC。
        # Do not keep the coordinator alive through its cache while GC is frozen.
        self._cached_reachable_masks = lru_cache(maxsize=_REACHABLE_MASK_CACHE_SIZE)(
            partial(type(self)._reachable_masks, proxy(self))
        )

    def align_lookup_length(self, length: int) -> int:
        # 查询长度对齐：partial hits 对齐到 hash 粒度，否则对齐到 lcm 整页。
        alignment = self.hash_block_size if self.enable_partial_hash_hits else self.lcm_block_size
        return length // alignment * alignment

    def _verify_and_split_kv_cache_groups(self) -> None:
        # 逐组展开 spec，记录“有效 spec”（可能已放大块大小）；不可缓存组跳过。
        attention_groups: list[tuple[KVCacheSpec, list[int], type[SingleTypeKVCacheManager]]] = []
        self.group_effective_specs: list[KVCacheSpec] = []

        # 每组先取具体 spec 并按有效块大小复制，供后续 manager 查询使用。
        for group_id, group in enumerate(self.kv_cache_groups):
            spec = _unwrap_spec(get_group_layout(group))
            effective_spec = _copy_spec_with_block_size(spec, self.group_effective_block_sizes[group_id])
            self.group_effective_specs.append(effective_spec)
            if group_id not in self.cacheable_group_ids:
                continue
            manager_cls = _get_manager_class(spec) if vllm_version_is("0.34.0") else group.manager_cls

            # spec 相同且 manager 策略相同的组合并成一个 attention group：它们共享同一 manager
            # 求命中，避免重复查询；manager 类不同说明语义不同，必须分开。
            for existing_spec, group_ids, existing_cls in attention_groups:
                same_policy = (
                    vllm_version_is("0.34.0")
                    or group.manager_config == self.kv_cache_groups[group_ids[0]].manager_config
                )
                if existing_spec == effective_spec and same_policy:
                    assert manager_cls is existing_cls, "Expected same manager class for identical KV cache specs."
                    group_ids.append(group_id)
                    break
            else:
                attention_groups.append((effective_spec, [group_id], manager_cls))

        # 全注意力组排前面，混合组迭代时先求全注意力再收敛；EAGLE 相关索引在此确定。
        self.attention_groups = sorted(
            attention_groups,
            key=lambda item: not isinstance(item[0], FullAttentionSpec),
        )
        self.eagle_attn_group_indices: set[int] = {
            index
            for index, (_, group_ids, _) in enumerate(self.attention_groups)
            if any(group_id in self.eagle_group_ids for group_id in group_ids)
        }
        if self.use_eagle and not self.eagle_attn_group_indices:
            self.eagle_attn_group_indices = set(range(len(self.attention_groups)))
        self.eagle_reachable_group_ids: set[int] = {
            group_id for index in self.eagle_attn_group_indices for group_id in self.attention_groups[index][1]
        }
        # EAGLE 证明余量：partial hits 且 manager 支持细粒度 hash 时余量更小；
        # 只在 0.34.0 计算，其他版本 EAGLE 裁剪在调度侧完成。
        self.eagle_proof_margin_by_group: dict[int, int] = (
            {
                group_id: eagle_proof_margin(
                    spec.block_size,
                    self.hash_block_size,
                    self.enable_partial_hash_hits and getattr(manager_cls, "supports_fine_grained_hash_lookup", False),
                )
                for index, (spec, group_ids, manager_cls) in enumerate(self.attention_groups)
                if index in self.eagle_attn_group_indices and not isinstance(spec, MambaSpec)
                for group_id in group_ids
            }
            if vllm_version_is("0.34.0")
            else {}
        )

    # 【阅读提示】纯查询路径：把外部 exists 包装成 BlockPool 后调用
    # _find_hit_blocks，返回 (逐组命中掩码, 命中 token 数)。
    # load_mask 复用它且 apply_eagle=False，因为 EAGLE 裁剪已在调度侧完成。
    def find_longest_cache_hit(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        apply_eagle: bool = True,
    ) -> tuple[tuple[list[bool], ...], int]:
        # 先求逐组命中 block 列表与长度，再把“非 null block”翻译成布尔掩码。
        blocks_per_group, hit_length = self._find_hit_blocks(
            block_hashes,
            max_length,
            cached_block_pool,
            apply_eagle=apply_eagle,
        )
        masks = tuple([block is not cached_block_pool.null_block for block in blocks] for blocks in blocks_per_group)
        return masks, hit_length

    def find_partial_hit_tokens(
        self,
        block_hashes: Sequence[BlockHash],
        token_len: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        hbm_hit_tokens: int,
    ) -> int:
        # 用本地已算前缀包装 hash，让本地块参与可达性判定。
        core_hashes = _HBMPrefixBlockHashes(block_hashes, hbm_hit_tokens // self.hash_block_size)
        _, hit = self.find_longest_cache_hit(core_hashes, self.align_lookup_length(token_len), cached_block_pool)
        # 命中覆盖全部长度时再查少一个 token 的版本，把最后一个 token 留给可恢复边界重算。
        if hit >= token_len:
            # Leave the last token for recomputation at a recoverable boundary.
            _, hit = self.find_longest_cache_hit(
                core_hashes,
                self.align_lookup_length(token_len - 1),
                cached_block_pool,
            )
        return hit

    def load_mask(
        self,
        block_hashes: list[BlockHash],
        token_len: int,
    ) -> tuple[list[bool], ...]:
        # 加载掩码：exists=None 表示“假设外部队列齐全”，只判断 Core 侧可达性；
        # apply_eagle=False 因为调度侧已完成 EAGLE 裁剪，重复裁剪会多减一页。
        masks, _ = self.find_longest_cache_hit(
            block_hashes,
            token_len,
            ExternalCachedBlockPool(self.hash_block_size, num_hash_lookahead_tokens=self.num_hash_lookahead_tokens),
            apply_eagle=False,
        )
        return masks

    def _reachable_masks(
        self,
        aligned_token_len: int,
        retention_interval: int | None,
        num_prompt_tokens: int | None,
    ) -> list[tuple[int, list[bool] | None]]:
        # 对齐长度必须是当前对齐粒度的整数倍：partial hits 用 hash，否则用 lcm。
        alignment = self.hash_block_size if self.enable_partial_hash_hits else self.lcm_block_size
        assert aligned_token_len % alignment == 0, (
            f"aligned_token_len ({aligned_token_len}) must be a multiple of alignment ({alignment})"
        )
        # 保存端只保留请求自己的 replay checkpoint，但查询端必须探测所有可能边界：
        # 更短的请求可能发布过当前请求边界之外的 checkpoint。
        # Stores retain the request's replay checkpoint. Lookups must probe
        # every possible checkpoint: a shorter request may have published a
        # boundary that is not the current request's replay/segment boundary.
        reachable_boundaries: Sequence[int]
        # 没有 prompt 信息时退化为按 lcm 遍历所有边界。
        if num_prompt_tokens is None:
            reachable_boundaries = range(self.lcm_block_size, aligned_token_len + 1, self.lcm_block_size)
        # 0.34.0 用 replay_boundaries（考虑 EAGLE）；整页查询还要加入 prompt-1 边界，
        # 因为调度侧会按该边界裁剪；新版用 lookahead 版本。
        elif vllm_version_is("0.34.0"):
            reachable_boundaries = replay_boundaries(
                num_prompt_tokens,
                self.lcm_block_size,
                use_eagle=bool(self.eagle_reachable_group_ids),
            )
            if not self.enable_partial_hash_hits:
                # Whole-page lookups apply the EAGLE trim in the scheduler.
                reachable_boundaries = tuple(sorted({*reachable_boundaries, max(0, num_prompt_tokens - 1)}))
        else:
            reachable_boundaries = replay_boundaries(num_prompt_tokens, self.num_hash_lookahead_tokens)
        # 逐组生成 (chunk 数, 掩码)：不可缓存组为空；不支持 reachable mask 的 family
        # 记为 None（全部可达），其余组交给 manager 计算。
        masks: list[tuple[int, list[bool] | None]] = []
        for group_id, spec in enumerate(self.group_effective_specs):
            if group_id not in self.cacheable_group_ids:
                masks.append((0, []))
                continue
            num_chunks = aligned_token_len // self.group_effective_block_sizes[group_id]
            if not _uses_reachable_mask(self.group_cache_families[group_id]):
                masks.append((num_chunks, None))
                continue
            group = self.kv_cache_groups[group_id]
            manager_cls = (
                _get_manager_class(_unwrap_spec(get_group_layout(group)))
                if vllm_version_is("0.34.0")
                else group.manager_cls
            )
            # 传入 lcm 对齐与边界集合；只有 0.34.0 的 EAGLE 组才设置 use_eagle。
            mask = _reachable_block_mask(
                manager_cls,
                start_block=0,
                end_block=num_chunks,
                alignment_tokens=self.lcm_block_size,
                **self._manager_layout_args(group_id, spec),
                **({"use_eagle": group_id in self.eagle_reachable_group_ids} if vllm_version_is("0.34.0") else {}),
                retention_interval=retention_interval,
                num_prompt_tokens=num_prompt_tokens,
                reachable_boundaries=reachable_boundaries,
            )
            masks.append((num_chunks, mask))
        return masks

    def store_mask(
        self,
        aligned_token_len: int,
        num_prompt_tokens: int | None = None,
    ) -> tuple[list[bool], ...]:
        # 取缓存的可达掩码；None 表示全可达。
        masks = self._cached_reachable_masks(aligned_token_len, self.retention_interval, num_prompt_tokens)
        result = []
        for group_id, (num_chunks, mask) in enumerate(masks):
            # partial hits 下 Mamba 组不可追加，只有 Core 钉住的边界状态能定位 hash 快照，
            # 因此全部标记 False；其他组 None 表示全 True，否则复制为可修改列表。
            if self.enable_partial_hash_hits and group_id in self.mamba_group_ids:
                # Align-mode recurrent tables are not append-only. Only Core's
                # pinned boundary-state handoff can identify a hash-boundary
                # snapshot. Keep the original block/layerwise save policy when
                # fine-grained recovery is disabled.
                result.append([False] * num_chunks)
            else:
                result.append([True] * num_chunks if mask is None else mask.copy())
        return tuple(result)

    def lookup_mask(
        self,
        aligned_token_len: int,
    ) -> tuple[list[bool] | None, ...]:
        # Probe candidate replay boundaries as well as segment boundaries;
        # find_longest_cache_hit still requires all necessary states to exist.
        # 探测候选 replay 边界与段边界；find_longest_cache_hit 仍要求所有必要状态存在。
        masks = self._cached_reachable_masks(aligned_token_len, self.retention_interval, None)
        # 断言掩码长度与 chunk 数一致；全 True 归一化为 None，表示该组无限制。
        for num_chunks, mask in masks:
            if mask is not None:
                assert len(mask) == num_chunks
        return tuple(None if mask is None or all(mask) else mask.copy() for _, mask in masks)

    # 【阅读提示】scheduler 与 worker 共用的可达性命中查询：
    #   1) lookup_mask 给出每组允许探测的 chunk（稀疏保留/边界限制）；
    #   2) query_group_hits 回调按组返回池中存在的 hash；
    #   3) 把结果塞进 ExternalCachedBlockPool，交给 find_longest_cache_hit 求交集；
    #   4) hbm_hit_tokens>0 时用 _HBMPrefixBlockHashes 把本地已算块标成命中。
    # 两条传输路径共用这里，保证命中语义不会漂移。
    def find_reachable_hit_tokens(
        self,
        block_hashes: list[BlockHash],
        token_len: int,
        query_group_hits: GroupHitQuery,
        *,
        log_context: str = "reachable_lookup",
        hbm_hit_tokens: int = 0,
    ) -> int:
        """Reachability-aware external hit lookup shared by both transfer paths.

        Queries, per group, only the blocks the group's lookup mask allows —
        the subset the save paths persist for reachability-limited groups —
        and derives the hit length via find_longest_cache_hit so sparsely
        stored pools still yield correct prefix hits. Both the scheduler-side
        layerwise lookup and the worker-side non-layerwise lookup delegate
        here so the hit semantics cannot drift between them.

        ``query_group_hits(group_id, group_block_hashes, lookup_mask)`` must
        return the subset of ``group_block_hashes`` present in the pool for
        that group, using whichever key layout and query backend the caller
        owns. When ``hbm_hit_tokens`` is provided, the callback only returns
        external hits; locally computed complete blocks are marked lazily for
        the existing managers, including each group's terminal-hash selection.
        """
        # 查询长度向上对齐到 lcm，并取出每组允许探测的 mask；hash 只取 token_len 覆盖的部分。
        aligned_len = cdiv(token_len, self.lcm_block_size) * self.lcm_block_size
        lookup_masks = self.lookup_mask(aligned_len)
        exists: set[tuple[int, bytes]] = set()
        block_hashes_to_check = block_hashes[: token_len // self.hash_block_size]

        # 逐组把原始 hash 折叠成该组块粒度 hash，查询池中存在项并累积到 exists。
        for group_id in self.cacheable_group_ids:
            group_block_size = self.group_effective_block_sizes[group_id]
            group_block_hashes = get_block_hashes(block_hashes_to_check, group_block_size, self.hash_block_size)
            hits = query_group_hits(group_id, group_block_hashes, lookup_masks[group_id])
            exists.update((group_id, block_hash_to_bytes(hit)) for hit in hits)

        # 没有任何池内块且没有本地前缀时直接 miss，省去最长前缀计算。
        if not exists and hbm_hit_tokens <= 0:
            logger.debug("%s: token_len=%d no pooled blocks found", log_context, token_len)
            return 0
        # 有本地前缀时用 _HBMPrefixBlockHashes 标记前 num_hbm_hashes 个 hash 为本地已算，
        # 让 manager 在选每组末尾 hash 时也把它们视为命中。
        hit_hashes: Sequence[BlockHash] = block_hashes
        if hbm_hit_tokens > 0:
            num_hbm_hashes = min(hbm_hit_tokens // self.hash_block_size, token_len // self.hash_block_size)
            hit_hashes = _HBMPrefixBlockHashes(block_hashes, num_hbm_hashes)
        # 用 exists 构造外部 BlockPool 求最长命中；apply_eagle=False 避免与调度侧裁剪重复。
        _, hit_length = self.find_longest_cache_hit(
            hit_hashes,
            token_len,
            ExternalCachedBlockPool(
                self.hash_block_size, exists, num_hash_lookahead_tokens=self.num_hash_lookahead_tokens
            ),
            apply_eagle=False,
        )
        logger.debug("%s: token_len=%d hit_tokens=%d", log_context, token_len, hit_length)
        return hit_length

    def block_hashes_for_spec(self, block_hashes: Sequence[BlockHash], spec: KVCacheSpec) -> BlockHashList:
        # 直接把原始 hash 序列交给 manager，让其按组块大小自行折叠，避免复制。
        # Managers accept lazy sequences and preserve their terminal hashes
        # when resolving each group's block-size view.
        return cast(BlockHashList, block_hashes)

    def _manager_layout_args(self, group_id: int, spec: KVCacheSpec) -> dict[str, Any]:
        # 不同 vLLM 版本的 manager 入参不同：0.34 传 spec，新版传 block_size 与 manager_config。
        if vllm_version_is("0.34.0"):
            return {"kv_cache_spec": spec}
        return {"block_size": spec.block_size, "manager_config": self.kv_cache_groups[group_id].manager_config}

    def _find_hit_blocks(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        apply_eagle: bool = True,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        # 只有需要应用 EAGLE 且版本支持时才启用 eagle 索引；对齐粒度随 partial hits 变化。
        eagle_indices = self.eagle_attn_group_indices if apply_eagle and vllm_version_is("0.34.0") else set()
        alignment_tokens = self.hash_block_size if self.enable_partial_hash_hits else self.lcm_block_size
        # 单组快路径：直接调用该组 manager 求最长命中，再按 group id 展开到完整组表。
        if len(self.attention_groups) == 1:
            spec, group_ids, manager_cls = self.attention_groups[0]
            hashes = self.block_hashes_for_spec(block_hashes, spec)
            hit_blocks, hit_length = _find_longest_cache_hit(
                manager_cls,
                block_hashes=hashes,
                max_length=max_length,
                kv_cache_group_ids=group_ids,
                block_pool=cast(BlockPool, cached_block_pool),
                **self._manager_layout_args(group_ids[0], spec),
                **({"drop_eagle_block": 0 in eagle_indices} if vllm_version_is("0.34.0") else {}),
                alignment_tokens=alignment_tokens,
            )
            blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in range(len(self.kv_cache_groups))]
            for group_id, blocks in zip(group_ids, hit_blocks, strict=True):
                blocks_by_group[group_id] = blocks
            return tuple(blocks_by_group), hit_length

        # 多组：从最大长度开始迭代，直到所有组的命中长度不再下降（收敛到交集）；
        # is_simple_hybrid 表示“全注意力 + 一个其他组”，一轮即可收敛。
        hit_length = max_length
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * len(self.kv_cache_groups)
        hit_length_by_group: list[int] = [0] * len(self.kv_cache_groups)
        is_simple_hybrid = len(self.attention_groups) == 2 and isinstance(
            self.attention_groups[0][0], FullAttentionSpec
        )
        eagle_verified: set[int] = set()

        # 每轮以当前公共长度为上限逐组收紧；任何一组变短都会触发下一轮重算。
        while True:
            curr_hit_length = hit_length

            # 全注意力组若已有结果直接复用其长度，不重复查询。
            for index, (spec, group_ids, manager_cls) in enumerate(self.attention_groups):
                first_group_id = group_ids[0]
                cached = hit_blocks_by_group[first_group_id]
                if isinstance(spec, FullAttentionSpec) and cached is not None:
                    curr_hit_length = min(curr_hit_length, hit_length_by_group[first_group_id])
                    continue

                # 首次查询且需要 EAGLE 校验的组要请求 drop_eagle_block，并放宽 max_length
                # 以计入证明余量；Mamba 组不做此放宽（状态边界语义不同）。
                drop_eagle_block = index in eagle_indices and index not in eagle_verified
                max_group_length = curr_hit_length
                if drop_eagle_block and not isinstance(spec, MambaSpec):
                    margin = self.eagle_proof_margin_by_group.get(first_group_id, spec.block_size)
                    max_group_length = min(curr_hit_length + margin, len(block_hashes) * self.hash_block_size)
                hashes = self.block_hashes_for_spec(block_hashes, spec)
                hit_blocks, new_hit_length = _find_longest_cache_hit(
                    manager_cls,
                    block_hashes=hashes,
                    max_length=max_group_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=cast(BlockPool, cached_block_pool),
                    **self._manager_layout_args(group_ids[0], spec),
                    **({"drop_eagle_block": drop_eagle_block} if vllm_version_is("0.34.0") else {}),
                    alignment_tokens=alignment_tokens,
                )
                # 记录已验证的 EAGLE 组；若其他组命中变短，之前验证基于过长前缀，需要清空重验。
                if drop_eagle_block:
                    eagle_verified.add(index)
                elif new_hit_length < curr_hit_length:
                    eagle_verified.clear()
                curr_hit_length = new_hit_length
                for group_id, blocks in zip(group_ids, hit_blocks, strict=True):
                    hit_blocks_by_group[group_id] = blocks
                    hit_length_by_group[group_id] = new_hit_length

            # 长度不再变化即收敛；simple hybrid 只需一轮，直接退出。
            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        # 最后用全注意力组的块大小裁剪命中长度，去掉超出公共前缀的尾块。
        spec0, group_ids0, _ = self.attention_groups[0]
        if isinstance(spec0, FullAttentionSpec):
            num_blocks = cdiv(hit_length, spec0.block_size)
            for group_id in group_ids0:
                full_blocks = hit_blocks_by_group[group_id]
                assert full_blocks is not None
                del full_blocks[num_blocks:]
                hit_length_by_group[group_id] = hit_length

        return (
            tuple(blocks if blocks is not None else [] for blocks in hit_blocks_by_group),
            hit_length,
        )


# 统一取组内第一个具体 spec；UniformTypeKVCacheSpecs 只是同类型包装。
def _unwrap_spec(spec: KVCacheSpec) -> KVCacheSpec:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return next(iter(spec.kv_cache_specs.values()))
    return spec


# 复制 spec 并替换块大小；优先用 spec 自带的 copy_with_new_block_size，避免手改字段。
def _copy_spec_with_block_size(spec: KVCacheSpec, block_size: int) -> KVCacheSpec:
    if spec.block_size == block_size:
        return spec
    copy_with_new_block_size = getattr(spec, "copy_with_new_block_size", None)
    if copy_with_new_block_size is not None:
        return copy_with_new_block_size(block_size)
    return replace(spec, block_size=block_size)


def _get_manager_class_cache() -> dict[str, Any]:
    cache = getattr(_get_manager_class, _MANAGER_CLASS_CACHE_ATTR, None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(_get_manager_class, _MANAGER_CLASS_CACHE_ATTR, cache)
    return cast(dict[str, Any], cache)


# 优先用新版 spec 注册表解析 manager；失败再退回旧版 spec_manager_map。
# 两级结果都缓存到函数属性上，避免每次命中查询重复 import。
def _get_manager_class(spec: KVCacheSpec) -> type[SingleTypeKVCacheManager]:
    cache = _get_manager_class_cache()
    registry = cache.get("registry", _CACHE_MISSING)
    if registry is _CACHE_MISSING:
        try:
            registry_module = import_module("vllm.v1.kv_cache_spec_registry")
            registry = getattr(registry_module, "KVCacheSpecRegistry", None)
        except ImportError:
            registry = None
        cache["registry"] = registry

    if registry is not None:
        manager_cls = registry.get_manager_class(spec)
        if manager_cls is not None:
            return manager_cls

    spec_manager_map = cache.get("spec_manager_map", _CACHE_MISSING)
    if spec_manager_map is _CACHE_MISSING:
        try:
            manager_module = import_module("vllm.v1.core.single_type_kv_cache_manager")
            spec_manager_map = vars(manager_module)["spec_manager_map"]
        except Exception as exc:
            raise AssertionError(f"No manager registered for KVCacheSpec {type(spec)}") from exc
        cache["spec_manager_map"] = spec_manager_map

    try:
        manager_cls = spec_manager_map[type(spec)]
    except Exception as exc:
        raise AssertionError(f"No manager registered for KVCacheSpec {type(spec)}") from exc
    return manager_cls


# 统一收口 manager 的 find_longest_cache_hit，便于类型收窄与未来替换实现。
def _find_longest_cache_hit(
    manager_cls: type[SingleTypeKVCacheManager],
    **kwargs: Any,
) -> tuple[tuple[list[KVCacheBlock], ...], int]:
    hit_result = manager_cls.find_longest_cache_hit(**kwargs)
    return cast(tuple[tuple[list[KVCacheBlock], ...], int], hit_result)


def _reachable_mask_accepted_kwargs(
    manager_cls: type[SingleTypeKVCacheManager],
    reachable_block_mask: Any,
) -> frozenset[str]:
    """Parameter names a manager's ``reachable_block_mask`` accepts.

    Falls back to the base contract when introspection is unavailable or the
    implementation swallows everything via ``**kwargs``.
    """
    # 通过签名反射确定 manager 接受哪些参数；**kwargs 实现视为接受全部可选参数，
    # 结果按 manager 类缓存。
    cached = _REACHABLE_MASK_KWARGS_CACHE.get(manager_cls, _CACHE_MISSING)
    if cached is not _CACHE_MISSING:
        return cast(frozenset[str], cached)

    accepted = _REACHABLE_MASK_BASE_KWARGS
    try:
        parameters = inspect.signature(reachable_block_mask).parameters
    except (TypeError, ValueError):
        pass
    else:
        # 实现用 **kwargs 吞掉全部参数时，按“基础 + 可选”全集处理；
        # 否则只保留签名中明确列出的参数名。
        if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
            accepted = _REACHABLE_MASK_BASE_KWARGS | _REACHABLE_MASK_OPTIONAL_KWARGS
        else:
            accepted = frozenset(parameters)
    _REACHABLE_MASK_KWARGS_CACHE[manager_cls] = accepted
    return accepted


def _reachable_block_mask(
    manager_cls: type[SingleTypeKVCacheManager],
    **kwargs: Any,
) -> list[bool] | None:
    # manager 没有 reachable_block_mask 时返回 None，表示该组没有额外限制。
    reachable_block_mask = getattr(manager_cls, "reachable_block_mask", None)
    if reachable_block_mask is None:
        return None
    # Filter by signature instead of sniffing TypeError text: the old fallback
    # keyed on a keyword no manager accepts and therefore dropped
    # retention_interval on every call, silently degrading every sparse-retention
    # mask to the dense default.
    # 按签名过滤参数，而不是捕获 TypeError：旧实现会因某个 manager 不支持而静默丢掉
    # retention_interval，导致稀疏保留退化成稠密掩码。
    accepted = _reachable_mask_accepted_kwargs(manager_cls, reachable_block_mask)
    unsupported = set(kwargs) - accepted
    if unsupported:
        logger.debug(
            "KV cache manager %s does not accept reachable_block_mask kwargs %s; ignoring them.",
            manager_cls.__name__,
            sorted(unsupported),
        )
    return reachable_block_mask(**{name: value for name, value in kwargs.items() if name in accepted})


# 只有 default/c1 或未知 family 才需要 reachable mask；其他 family 视为全可达。
def _uses_reachable_mask(cache_family: str | None) -> bool:
    return cache_family in (None, "default", "c1")
