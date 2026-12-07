# =============================================================================
# 【源码阅读导读】Layerwise 池化调度器
#
# 文件职责：
#   在 BaseKVPoolScheduler 上实现逐层命中查询：
#   block_key 走批量可读性探测，GVA 走连续区间查询。
#
# 在整体链路中的位置：
#   LayerwiseKVPoolScheduler 由 AscendStoreConnector 在 use_layerwise=True 时创建。
#
# 阅读顺序 / 关键类：
#   1. _lookup_external_hit_tokens；
#   2. _lookup_layerwise_with_coordinator；
#   3. _lookup_block_key_contiguous / _lookup_layerwise_contiguous；
#   4. _query_layerwise_block_hits。
#
# 关键概念：
#   - 逐层命中要求所有层/分片都可读；
#   - load_async 固定为 False；
#   - partial hash hits/EAGLE 会影响对齐。
#
# 注意：
#   - layerwise 命中查询比整块更贵，注意不要在热路径重复探测。
# =============================================================================

from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    resolve_backend,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import DSparkPrefixKeys
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_backing_bytes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    LoadSpec,
    ReqMeta,
    RequestTracker,
    StoreLookupResult,
    block_hash_to_str,
    get_block_hashes,
    get_sharded_mamba_group_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import BaseKVPoolScheduler


# 在整块池调度器上实现逐层命中查询；两种数据面共用同一套命中裁剪语义。
class LayerwiseKVPoolScheduler(BaseKVPoolScheduler):
    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig | None = None,
    ) -> None:
        # 命中查询只依赖 backend 声明的数据面与 key 构造，不直接接触后端 I/O。
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        backend_name, self.layerwise_backend = resolve_backend(extra_config)
        # backend 声明本模型走 block_key 还是 gva；None 表示不支持逐层。
        self.layerwise_data_plane = (
            self.layerwise_backend.layerwise_data_plane if self.layerwise_backend is not None else None
        )
        # 开了逐层但后端没有可用数据面时直接拒绝启动，避免运行时落错路径。
        if use_layerwise and self.layerwise_data_plane not in ("block_key", "gva"):
            raise ValueError(
                f"Backend {backend_name!r} does not support layerwise KV pooling: "
                f"unsupported layerwise_data_plane={self.layerwise_data_plane!r}"
            )
        # 两个互斥开关：block_key 按 key 批量探测，gva 走连续区间查询。
        self.use_block_key_layerwise = use_layerwise and self.layerwise_data_plane == "block_key"
        self.use_layerwise_transfer = use_layerwise and self.layerwise_data_plane == "gva"
        # draft-only 组的 key 解析器，惰性注入；None 表示没有独立 draft 池。
        self.dspark_prefix_keys: DSparkPrefixKeys | None = None
        # 这些组的对象由 draft 专用 key 空间承载，不能走普通层 key。
        self.dspark_draft_only_group_ids = frozenset(getattr(kv_cache_config, "dspark_draft_only_group_ids", ()))
        # 父类完成通用配置、coordinator 与 block 粒度推导。
        super().__init__(vllm_config, use_layerwise, kv_cache_config)
        # 分片 Mamba 组每个 TP rank 各有一份状态，命中要覆盖所有 rank。
        self.sharded_mamba_group_ids = get_sharded_mamba_group_ids(kv_cache_config)
        # KVPP 复制时 key 的头维换成 kvpp_size，命中查询要按它取分片数。
        self.kvpp_size = (
            KVPPConfig.from_vllm_config(vllm_config).size if getattr(vllm_config, "additional_config", None) else 1
        )
        # 逐层加载与 forward 逐层交错，Core 无法用异步补发的整块计划表达，故固定同步。
        self.load_async = False
        # 存在共享 backing 才启用 offload 语义：前缀可能已被后续层覆盖，需要恢复。
        self.layerwise_offload = self.use_layerwise and get_layerwise_reuse_backing_bytes(kv_cache_config) is not None
        # block_key + 多 group 时命中要按组掩码查询，不能只扫第一组。
        self.block_key_hybrid = self.use_block_key_layerwise and self.use_hybrid
        # 绑定 key 布局；单组/多组、PP/PCP 分片都由它统一生成。
        self.layerwise_keys = (
            self.layerwise_backend.bind_layerwise_keys(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                model_name=vllm_config.model_config.model.split("/")[-1],
                use_hybrid=self.use_hybrid,
                grouped_block_size=self.grouped_block_size,
            )
            if self.layerwise_backend is not None and self.layerwise_data_plane is not None
            else None
        )
        # block_key 的 key 含 TP 分片坐标，PD 两端 TP 不一致会永远查不到。
        if self.use_block_key_layerwise and self.tp_mismatch:
            raise ValueError("Mooncake layerwise does not yet support prefill/decode TP mismatch")
        # 各可缓存组的原始 block 大小，用于检测是否存在不可缓存组。
        cacheable_block_sizes = [self.original_block_size[i] for i in self.cacheable_group_ids]
        # 有私有 KV 状态且后端不是 memcache 时，只有 block-key 能正确分片。
        if (
            self.use_layerwise
            and self.backend_name != "memcache"
            and not self.use_block_key_layerwise
            and len(cacheable_block_sizes) != len(self.original_block_size)
        ):
            raise ValueError("AscendStore private KV state requires Mooncake block-key or non-layerwise transfer")

    def _process_hit_without_alloc(self, store_skip_tokens: int) -> bool:
        # 只要原始命中长度 > 0 就保留 LoadSpec：逐层可能无需新分配但需要命中边界。
        return store_skip_tokens > 0

    def _build_req_meta(
        self,
        request_tracker: RequestTracker,
        block_hashes: list[BlockHash],
        load_spec: LoadSpec | None,
        prompt_token_ids: list[int],
        skip_save: bool | None,
    ) -> ReqMeta | None:
        request_tuple = self._unfinished_requests.get(request_tracker.req_id)
        # offload 下目标长度以真实 token 为准，防止 verifier 多出的行被当成可保存数据。
        if self.layerwise_offload and request_tuple is not None:
            # Verifier rows have no corresponding input KV or state to snapshot.
            request_tracker.token_len = min(request_tracker.token_len, len(request_tuple[0].all_token_ids))
        # 其余字段沿用父类：命中区间、block hash 与 partial 策略完全一致。
        return super()._build_req_meta(request_tracker, block_hashes, load_spec, prompt_token_ids, skip_save)

    def get_running_target_token_len(self, request: Request, num_new_tokens: int) -> int:
        # 本轮结束后的目标长度 = 已算 token + 本步新算 token。
        target_token_len = request.num_computed_tokens + num_new_tokens
        # offload 要记录完整目标长度（含重算区），供下一步快照恢复。
        if self.layerwise_offload:
            return target_token_len
        # 非 offload 截到真实 token，避免 speculative 行越界。
        return min(target_token_len, len(request.all_token_ids))

    def _running_load_spec(self, request_tracker: RequestTracker, num_current_tokens: int) -> LoadSpec | None:
        # 运行中请求上一 step 的 KV 可能已被复用覆盖，需要按上一步快照重新加载。
        if self.layerwise_offload and num_current_tokens > 0:
            return LoadSpec(
                # 本地与池内都视为已覆盖到当前长度，加载从该点开始。
                vllm_cached_tokens=num_current_tokens,
                kvpool_cached_tokens=num_current_tokens,
                # 标记为“上一步”，与外部前缀命中区分，影响尾块发布时机。
                can_load=True,
                layerwise_previous_step=True,
            )
        # 非 offload 运行中请求没有额外加载计划。
        return None

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> AscendConnectorMetadata:
        # 父类先按 step 生成请求级 ReqMeta 与保存/加载计划。
        metadata = super().build_connector_meta(scheduler_output)
        # offload 下所有 rank 必须共享同一个 batch id，才能对同一批快照做一致性处理。
        if self.use_block_key_layerwise and self.layerwise_offload and metadata.requests:
            # All ranks need the same keys, including ranks that share a writer.
            metadata.snapshot_batch_id = uuid4().hex
        return metadata

    def _use_hybrid(self, vllm_config: VllmConfig, kv_cache_groups: list[Any] | None) -> bool:
        # block_key 多 group 也走 hybrid 路径，以复用可达掩码逻辑。
        return super()._use_hybrid(vllm_config, kv_cache_groups) or (
            self.use_block_key_layerwise and kv_cache_groups is not None and len(kv_cache_groups) > 1
        )

    def _lookup_external_hit_tokens(self, request: Request, num_computed_tokens: int) -> StoreLookupResult | None:
        # prompt 长度先按 lookahead 裁掉末尾，避免把需要本地算 logits 的 token 当成可复用。
        num_prompt_tokens = len(request.prompt_token_ids)
        prompt_token_len = self._max_pool_prefix_tokens(num_prompt_tokens)
        # ---- block_key 数据面 ----
        if self.use_block_key_layerwise:
            # offload 且本步声明跳过外部读：直接 miss，不产生任何命中。
            if self.layerwise_offload and getattr(request, "skip_reading_external_kv", False):
                return None
            # Layerwise KDA needs a checkpoint before the final prompt token.
            # 逐层 KDA 需要末 token 之前的 checkpoint；不可缓存组也要留出末 token。
            if self.layerwise_offload or (
                not self.use_eagle and len(self.cacheable_group_ids) != len(self.original_block_size)
            ):
                prompt_token_len = min(prompt_token_len, max(num_prompt_tokens - 1, 0))
            # 命中长度向下对齐到传输粒度：跨 rank 聚合页只能整页恢复。
            token_len = self._floor_to_cache_transfer_granularity(prompt_token_len)
            # 连一页都不足则视为 miss。
            if token_len < self.cache_transfer_granularity:
                return None
            return StoreLookupResult(self._get_block_key_layerwise_hit_tokens(request, token_len, num_computed_tokens))

        # ---- gva 数据面：prompt 级连续区间查询 ----
        if self.use_layerwise_transfer:
            return StoreLookupResult(self._get_layerwise_hit_tokens(request, prompt_token_len, num_computed_tokens))

        # 构造阶段已校验数据面，到这里说明配置被运行时改坏。
        raise RuntimeError(f"Unsupported layerwise data plane: {self.layerwise_data_plane!r}")

    def _get_layerwise_hit_tokens(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int,
    ) -> int:
        # 首次查询即登记 tracker，后续 build 元数据依赖它。
        self._get_or_create_request_tracker(request.request_id)
        # offload 且存在状态组/不可缓存组：必须停在可重放端点，不能越过末 token。
        if self.layerwise_offload and (
            self.num_mamba_speculative_blocks_by_group or len(self.cacheable_group_ids) != len(self.original_block_size)
        ):
            # Resolve a saved checkpoint at the replayable endpoint before looking up the prefix.
            # 先找 checkpoint 再查前缀，避免命中区跨过已保存的恢复点。
            token_len = min(token_len, self._floor_to_cache_transfer_granularity(request.num_tokens - 1))
            if token_len <= 0:
                return 0
        # hybrid/可达性路径：交给共享 coordinator 求最长命中。
        if self.cache_coordinator is not None:
            # EAGLE 末尾页要留给 draft 重算，命中回退到该页起点。
            if self.use_eagle:
                final_block_start = (request.num_tokens - 1) // self.lcm_block_size * self.lcm_block_size
                token_len = min(token_len, final_block_start)
                if token_len <= 0:
                    return 0
            # offload 时本地前缀可能已被覆盖，命中从 0 开始探测。
            return self._lookup_layerwise_with_coordinator(
                request, token_len, 0 if self.layerwise_offload else num_computed_tokens
            )
        # 单组快路径：直接连续扫描，不经过 coordinator。
        return self._lookup_layerwise_contiguous(request, token_len, num_computed_tokens)

    def _get_block_key_layerwise_hit_tokens(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int,
    ) -> int:
        # hybrid 多 group 必须按组掩码查询；单组才走连续扫描。
        if self.block_key_hybrid:
            return self._lookup_layerwise_with_coordinator(request, token_len)
        return self._lookup_block_key_contiguous(request, token_len, num_computed_tokens)

    def _lookup_layerwise_with_coordinator(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int = 0,
    ) -> int:
        """Reachability-aware hit check for hybrid models.

        Only the blocks the KV cache managers consider reachable (sliding-
        window / compressor-state tails) are queried for reachability-limited
        groups — those groups are stored sparsely by the layerwise save path —
        and the hit length is derived by the coordinator lookup shared with
        the non-layerwise path, so it matches the store-side mask semantics.
        """
        # 该函数要求 hybrid 模式已构建 coordinator。
        coordinator = self.cache_coordinator
        assert coordinator is not None

        # 回调：只探测“本地未算且掩码允许”的块，返回池中存在的 block hash。
        def query_group_hits(
            group_id: int,
            group_block_hashes: Sequence[BlockHash | str],
            lookup_mask: Sequence[bool] | None,
        ) -> list[BlockHash]:
            # keys_by_block 与 allowed_hashes 一一对应，用于把物理 key 命中折回块命中。
            keys_by_block: list[list[str]] = []
            allowed_hashes: list[BlockHash] = []
            local_blocks = num_computed_tokens // self.grouped_block_size[group_id]
            for block_idx, block_hash in enumerate(group_block_hashes):
                # 跳过本地已覆盖块，避免把本地前缀误当外部命中。
                if block_idx < local_blocks:
                    continue
                # 掩码外的块不探测：稀疏保存组只存了部分可达块。
                if lookup_mask is not None and not (block_idx < len(lookup_mask) and lookup_mask[block_idx]):
                    continue
                # 收集该块所有 rank 的 key 与该块 hash。
                keys_by_block.append(self._make_layerwise_hit_check_keys(group_id, block_hash_to_str(block_hash)))
                allowed_hashes.append(block_hash)
            # 一次批量探测整组，返回逐 block 命中。
            block_hits = self._query_layerwise_block_hits(keys_by_block)
            # 只保留命中的 block hash，交给 coordinator 求交集。
            return [block_hash for block_hash, hit in zip(allowed_hashes, block_hits) if hit]

        # log_context 只用于日志；hbm_hit_tokens 让本地已算前缀在 manager 里也算命中。
        return coordinator.find_reachable_hit_tokens(
            request.block_hashes,
            token_len,
            query_group_hits,
            log_context=f"hit_check: req={request.request_id}",
            hbm_hit_tokens=num_computed_tokens,
        )

    def _query_contiguous_group_hits(
        self,
        request: "Request",
        token_len: int,
        group_block_sizes: Sequence[int],
        skip_tokens: int,
    ) -> list[tuple[int, int, int]]:
        """Contiguous hit scan shared by both layerwise data planes.

        For each participating group, align the request's block hashes to the
        group's physical block size, skip the blocks below ``skip_tokens``
        (the local prefix), probe backend readability and count leading hit
        blocks. Returns one ``(hit_tokens, hit_blocks, probed_blocks)`` tuple
        per participating group; groups with nothing to probe are omitted.

        Deliberately no cross-request hit cache: in a tiered (DRAM+SSD) pool a
        cached hit can outlive an eviction and over-report external hits,
        while a cached miss can hide a freshly saved block. Every lookup
        re-probes backend readability instead.
        """
        # 只取 token_len 覆盖的 hash 块，尾部不足一块的部分不参与。
        num_hash_blocks = token_len // self.hash_block_size
        block_hashes_to_check = request.block_hashes[:num_hash_blocks]
        results: list[tuple[int, int, int]] = []

        # 逐组独立扫描；每组块大小可能因 DCP/压缩而不同。
        for group_id, effective_block_size in enumerate(group_block_sizes):
            # 按本组物理块大小把 hash 折叠成组块 hash。
            group_block_hashes = get_block_hashes(block_hashes_to_check, effective_block_size, self.hash_block_size)
            # 跳过本地已算前缀；skip_tokens 在此对齐到本组块边界。
            query_start_block = min(skip_tokens // effective_block_size, len(group_block_hashes))
            group_block_hashes = group_block_hashes[query_start_block:]
            if not group_block_hashes:
                # Nothing left to probe: the skipped prefix stands as the hit.
                # 没有剩余块：跳过部分本身即命中，probed=0。
                results.append((query_start_block * effective_block_size, query_start_block, 0))
                continue

            # 生成本组每个块的 all-rank key。
            keys_by_block = [
                self._make_layerwise_hit_check_keys(group_id, block_hash_to_str(bh)) for bh in group_block_hashes
            ]
            if not keys_by_block:
                continue
            # 一次批量探测整组。
            block_hits = self._query_layerwise_block_hits(keys_by_block)
            num_hit_blocks = 0
            # 只数从起点开始的连续命中，遇到第一个 miss 立即停止。
            for hit in block_hits:
                if hit:
                    num_hit_blocks += 1
                else:
                    break

            # (命中 token 数, 命中块数, 探测块数) 供上层取各组最小值。
            results.append(
                (
                    (query_start_block + num_hit_blocks) * effective_block_size,
                    query_start_block + num_hit_blocks,
                    len(keys_by_block),
                )
            )

        return results

    def _lookup_layerwise_contiguous(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int,
    ) -> int:
        # Layer reuse can evict earlier layers from HBM. Otherwise, only
        # probe blocks beyond the complete local prefix to avoid rewarming it.
        # 层复用会驱逐 HBM 中的早期层，所以 offload 必须从 0 开始重查。
        skip_tokens = 0 if self.layerwise_offload else num_computed_tokens
        # 每组独立扫描；请求命中取所有组的最小值，保证所有组都能恢复。
        hits_per_group = [
            hit_tokens
            for hit_tokens, _, _ in self._query_contiguous_group_hits(
                request, token_len, self.grouped_block_size, skip_tokens
            )
        ]

        # 所有组都被跳过时没有可用的外部命中。
        if not hits_per_group:
            logger.debug(
                "hit_check: req=%s token_len=%d no participating groups (all skipped)",
                request.request_id,
                token_len,
            )
            return 0
        # 逐层恢复要求每组都覆盖，因此命中长度取最小值。
        hit_tokens = min(hits_per_group)
        logger.debug(
            "hit_check: req=%s token_len=%d hits_per_group=%s hit_tokens=%d",
            request.request_id,
            token_len,
            hits_per_group,
            hit_tokens,
        )
        return hit_tokens

    def _lookup_block_key_contiguous(
        self,
        request: "Request",
        token_len: int,
        num_computed_tokens: int,
    ) -> int:
        # The block-key plane stores one hash-addressed object per block and
        # keeps no per-group local-prefix state: scan the first group only,
        # with nothing to skip.
        # block_key 单组没有本地前缀状态，显式忽略该参数。
        del num_computed_tokens
        # 只扫第一组：每个 block 是独立对象，组间不共享命中。
        results = self._query_contiguous_group_hits(request, token_len, [self._block_size], 0)
        if not results:
            return 0
        hit_tokens, num_hit_blocks, num_probed_blocks = results[0]
        # block_key 单组命中信息足够定位问题，用 info 级别输出。
        logger.info(
            "Block-key layerwise hit check request=%s hit_blocks=%d/%d",
            request.request_id,
            num_hit_blocks,
            num_probed_blocks,
        )
        return hit_tokens

    def _make_layerwise_hit_check_keys(self, group_id: int, block_hash_hex: str) -> list[str]:
        """All-rank keys for scheduler-side hit check, built by the
        backend's protocol module.

        Single-group uses PR #11585 format; multi-group includes group_id.
        The protocol helper covers every PP stage and head, and every PCP
        rank for sharded Mamba groups. PCP replicas share one object.
        """
        # 构造 key 前必须已绑定布局，否则无法知道分片维度。
        assert self.layerwise_keys is not None
        draft_keys = self.dspark_prefix_keys
        # draft-only 组没有普通层对象，直接用 draft 专用 key 空间。
        if draft_keys is not None and group_id in self.dspark_draft_only_group_ids:
            # Draft-only groups have no ordinary layerwise target object.
            return draft_keys.make_hit_check_keys(block_hash_hex)
        # KVPP 复制：每个复制副本都是独立分片，头维就是 kvpp_size。
        if getattr(self, "kvpp_size", 1) > 1:
            head_or_tp_ranks = self.kvpp_size
        # 分片 Mamba 与投机状态每个 TP rank 各一份。
        elif group_id in self.sharded_mamba_group_ids or group_id in self.num_mamba_speculative_blocks_by_group:
            head_or_tp_ranks = self.tp_size
        # 普通注意力：多个 head 共享一个写者，按 put_step 合并分片。
        else:
            head_or_tp_ranks = self.tp_size // self.put_step
        keys = self.layerwise_keys.make_hit_check_keys(group_id, block_hash_hex, head_or_tp_ranks)
        # 有 draft key 时追加，保证普通层与 draft 层都要可读才算命中。
        if draft_keys is not None:
            keys.extend(draft_keys.make_hit_check_keys(block_hash_hex))
        return keys

    def _query_layerwise_block_hits(self, keys_by_block: list[list[str]]) -> list[bool]:
        """Probe backend readability and fold physical keys into block hits."""
        # 展平成一次 RPC；顺序与 keys_by_block 的拼接顺序一致。
        all_keys = [key for block_keys in keys_by_block for key in block_keys]
        if not all_keys:
            return []

        # 后端只回答“物理 key 是否可读”，不做块级折叠。
        readable = self.store_scheduler.batch_is_readable(all_keys)
        # 返回长度/类型异常说明后端协议被破坏，直接失败而不是误判。
        if len(readable) != len(all_keys) or any(type(state) is not bool for state in readable):
            raise RuntimeError("Layerwise readability probe returned invalid results")

        block_hits = []
        offset = 0
        # 一个块的所有物理 key 都可读才算命中：缺任一分片都无法恢复。
        for block_keys in keys_by_block:
            block_hits.append(all(readable[offset : offset + len(block_keys)]))
            offset += len(block_keys)
        return block_hits
