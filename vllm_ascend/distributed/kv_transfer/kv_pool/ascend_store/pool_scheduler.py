# =============================================================================
# 【源码阅读导读】BaseKVPoolScheduler：KV Pool 的调度侧大脑
#
# 文件职责：
#   在 scheduler 进程维护请求跟踪、命中查询、LoadSpec 生成、每步 ReqMeta
#   构建与保存源 block 的钉住；整块模式实现为 KVPoolScheduler。
#
# 在整体链路中的位置（一次前缀命中的完整顺序）：
#   1. get_num_new_matched_tokens：清理旧 LoadSpec，调用
#      _lookup_external_hit_tokens -> LookupKeyClient.lookup（ZMQ REQ）。
#   2. rank0 worker 的 LookupKeyServer 收到请求后调用
#      pool_worker.lookup_scheduler -> AscendStoreCoordinator / m_store.exists。
#   3. 命中长度按 EAGLE 末块、末尾 token、压缩组粒度裁剪，写入
#      LoadSpec(vllm_cached_tokens, kvpool_cached_tokens, can_load, ...)。
#   4. update_state_after_alloc：记录 _unfinished_requests，校验 token 数，
#      置 can_load=True；load_async 时加入 _async_loading_req_ids。
#   5. build_connector_meta：清理 finished/preempted，对 new / cached /
#      待异步加载请求生成 ReqMeta，非 layerwise 再处理 boundary-state 与当前
#      save block 表，最后 retain_blocks_for_save 钉住保存源。
#   6. request_finished：基类恒返回 (False, None)，释放交给
#      InFlightSaveBlockTracker 的 worker 完成事件 quorum。
#
# 阅读顺序 / 关键类：
#   1. BaseKVPoolScheduler.__init__：配置/layout/group/coordinator 初始化。
#   2. get_num_new_matched_tokens -> update_state_after_alloc -> build_connector_meta。
#   3. KVPoolScheduler：整块模式的 lookup 与 InFlightSaveBlockTracker。
#
# 关键概念：
#   - LoadSpec：一次外部命中的加载计划与裁剪后的保存起点。
#   - cache_transfer_granularity / lcm_block_size：各组 block size 的最小公倍数，
#     也是调度与传输的页粒度。
#   - enable_partial_hash_hits：允许按 hash 边界部分命中（非 layerwise/HiSparse）。
#   - can_put：kv_producer/kv_both 或 save_decode_cache。
#
# 注意：
#   - 同一个请求在等待准入前可能被多次查询；每次都要先 pop 旧 LoadSpec，
#     防止 miss 后残留上一轮命中计划。
#   - 一个 ReqMeta 不应同时携带 save 和 load，from_request_tracker 会强制跳过 save。
# =============================================================================

import math
from abc import ABC, abstractmethod
from typing import Any

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_compat import (
    RSWASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    resolve_backend,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import AscendStoreCoordinator
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import has_hisparse_cache_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import InFlightSaveBlockTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import LookupKeyClient
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    AscendStoreKVConnectorWorkerMetadata,
    BoundaryPut,
    LoadSpec,
    ReqMeta,
    RequestTracker,
    StoreLookupResult,
    infer_cache_transfer_granularity,
    infer_cacheable_group_ids,
    infer_group_block_sizes,
    infer_group_cache_families,
    infer_tp_mismatch_info,
    normalize_block_ids_by_group,
    uses_hybrid_kv_cache,
)
from vllm_ascend.utils import vllm_version_is


# 新版 Core 的 scheduled_new_reqs 会带 prefill_token_ids（本次真正重算的范围）；
# 缺失时退回 prompt_token_ids，保证 tracker 总能拿到完整的待保存 token 序列。
def _new_req_prefill_tokens(request: NewRequestData) -> list[int]:
    """Return the complete range re-prefilled by a scheduled-new request."""
    if request.prefill_token_ids is not None:
        return request.prefill_token_ids
    assert request.prompt_token_ids is not None
    return request.prompt_token_ids


# 0.34.0 暴露 Mamba 预填充 checkpoint 位置，新版统一为“可复用前缀长度”；
# 两者都描述尾部可复用边界，决定部分尾块保存从哪里开始。
if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position
else:
    from vllm.v1.kv_cache_interface import get_reusable_prefix_length


# 【阅读提示】调度侧基类：初始化后端 client、KV cache 分组布局、传输粒度、
# EAGLE/partial-hit 策略、TP/DCP mismatch 信息，并构建 AscendStoreCoordinator。
# 混合 cache（use_hybrid）时才需要 coordinator；否则只走单组 key 查询。
class BaseKVPoolScheduler(ABC):
    """Shared request tracking, metadata, and cache lifecycle for pool schedulers."""

    # 【阅读提示】__init__ 的关键产物：
    #   kv_cache_group_ids / cacheable_group_ids / grouped_block_size /
    #   cache_transfer_granularity（调度与 IO 的页粒度）/ lcm_block_size；
    #   enable_partial_hash_hits 决定查询用 hash 边界还是整页边界；
    #   store_scheduler 是 backend 的 scheduler 客户端，client 首次查询时才创建。
    def __init__(
        self,
        vllm_config: "VllmConfig",
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        # 保存引擎配置与传输模式；backend 由 extra_config 解析出名字和客户端类，
        # 后续用于惰性创建 scheduler 侧 client。
        self.vllm_config = vllm_config
        self.use_layerwise = use_layerwise
        self.kv_cache_config = kv_cache_config
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.backend_name, backend_class = resolve_backend(extra_config)
        # 优先取 HF 文本配置；compress_ratios 描述各层压缩比，用于推断每组语义
        # （full / 压缩 / sliding window），缺失时再回退到外层 hf_config。
        self.layerwise_offload: bool = False
        hf_text_config = getattr(vllm_config.model_config, "hf_text_config", None)
        hf_config = getattr(vllm_config.model_config, "hf_config", hf_text_config)
        self.hf_config = hf_text_config or hf_config
        self.compress_ratios = getattr(hf_text_config, "compress_ratios", None)
        if self.compress_ratios is None:
            self.compress_ratios = getattr(hf_config, "compress_ratios", None)
        # 只有 Core 解析出多个异构组（含非全注意力组）才算 hybrid：此时按真实组号编号，
        # 否则统一用组 0，让单组模型只走一条快路径。
        kv_cache_groups = kv_cache_config.kv_cache_groups if kv_cache_config is not None else None
        self.use_hybrid = self._use_hybrid(vllm_config, kv_cache_groups)
        self.kv_cache_group_ids = (
            list(range(len(kv_cache_config.kv_cache_groups)))
            if kv_cache_config is not None and self.use_hybrid
            else [0]
        )
        # 推断每组的 cache family，并校验 Mamba 组（仅 align 模式可提供可复用状态），
        # 记录每组需要的投机 block 数供 tracker 预留 scratch。
        self.kv_cache_group_families = infer_group_cache_families(kv_cache_groups, self.compress_ratios, self.hf_config)
        self.num_mamba_speculative_blocks_by_group = self._infer_mamba_groups()
        # kv_role 决定生产/消费语义：consumer 默认不做 lookup；load_async 决定命中后
        # 是否异步加载（本步不阻塞调度）。
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        self.enable_lookup = extra_config.get("enable_lookup", self.kv_role != "kv_consumer")
        self.load_async = vllm_config.kv_transfer_config.kv_connector_extra_config.get("load_async", False)
        # kv events 开启时才需要复制 token_ids；retention_interval 控制稀疏保留间隔，
        # 会传给 reachable mask 计算。
        kv_event_config = vllm_config.kv_events_config
        self.enable_kv_events = bool(kv_event_config and kv_event_config.enable_kv_cache_events)
        self.retention_interval = vllm_config.cache_config.prefix_cache_retention_interval
        # can_put 汇总“是否可能写池”：producer/both 角色，或显式 save_decode_cache；
        # 它决定 build_connector_meta 是否处理 cached 请求的保存。
        self.save_decode_cache = vllm_config.kv_transfer_config.kv_connector_extra_config.get(
            "save_decode_cache", False
        )
        self.can_put = self.kv_role in ("kv_producer", "kv_both") or self.save_decode_cache
        # load_specs 是 request_id -> LoadSpec 的临时计划表：命中时写入、调度时消费；
        # pcp/dcp 影响块粒度与跨 rank 聚合页的判定。
        # request_id -> (vllm cached tokes, kvpool cached tokens)
        self.load_specs: dict[str, LoadSpec] = {}
        self.pcp_size = getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1)
        self.dcp_size = getattr(vllm_config.parallel_config, "decode_context_parallel_size", 1)

        # EAGLE 检测分版本：0.34.0 从 speculative_config 的方法探测 use_eagle /
        # block_drop，新版由 upstream 直接给出；block_drop 决定末块裁剪语义。
        speculative_config = getattr(vllm_config, "speculative_config", None)
        self.use_eagle = False
        self.use_eagle_block_drop = False
        if vllm_version_is("0.34.0"):
            use_eagle_fn = getattr(speculative_config, "use_eagle", None)
            self.use_eagle = use_eagle_fn() is True if callable(use_eagle_fn) else False
            use_eagle_block_drop_fn = getattr(speculative_config, "use_eagle_block_drop", None)
            self.use_eagle_block_drop = (
                use_eagle_block_drop_fn() is True if callable(use_eagle_block_drop_fn) else False
            )
        # original_block_size 保留 Core 视角的组页大小（不含 DCP 放大），用于判断
        # “是否所有组都可缓存”；cacheable_group_ids 排除不可前缀缓存的组；
        # SWA 组的 block 会被 Core 搬移，需要每步同步真实表。
        self.original_block_size = infer_group_block_sizes(vllm_config.cache_config.block_size, kv_cache_groups)
        self.cacheable_group_ids = infer_cacheable_group_ids(kv_cache_groups)
        self.swa_group_ids: set[int] = set()
        if kv_cache_groups is not None:
            for group_id in self.cacheable_group_ids:
                layout = get_group_layout(kv_cache_groups[group_id])
                specs = layout.kv_cache_specs.values() if isinstance(layout, UniformTypeKVCacheSpecs) else (layout,)
                if any(isinstance(spec, (SlidingWindowSpec, RSWASpec)) for spec in specs):
                    self.swa_group_ids.add(group_id)
        # grouped_block_size 是实际调度/保存使用的组页（含 DCP 放大）；hash_block_size
        # 是键的计算粒度，必须整除每组页大小，否则 hash 与物理页无法一一对应。
        self.grouped_block_size = infer_group_block_sizes(
            vllm_config.cache_config.block_size, kv_cache_groups, dcp_size=self.dcp_size
        )
        assert kv_cache_config is not None, "AscendStore requires Core's resolved KV cache configuration"
        self.hash_block_size = kv_cache_config.hash_block_size
        for group_id in self.cacheable_group_ids:
            group_block_size = self.grouped_block_size[group_id]
            assert group_block_size % self.hash_block_size == 0, "block_size must be divisible by hash_block_size"
        # lcm_block_size 是所有可缓存组页的最小公倍数，作为跨组对齐页。
        self._block_size = self.grouped_block_size[0]
        self.lcm_block_size = math.lcm(*(self.grouped_block_size[i] for i in self.cacheable_group_ids))
        # 只有整块传输且 Core 的命中对齐小于 lcm 时才允许停在 hash 边界；
        # partial hits 让命中可以结束在页内，但前提是不破坏 EAGLE/压缩组语义。
        # Layerwise and HiSparse external transfers use complete pages.
        self.enable_partial_hash_hits = (
            not use_layerwise
            and not has_hisparse_cache_layout(kv_cache_config)
            and kv_cache_config.cache_hit_alignment_tokens < self.lcm_block_size
        )
        # 传输粒度 = lcm(lcm_block_size, 各组页大小)，覆盖所有组后才是真正可安全搬运的页。
        self.cache_transfer_granularity = infer_cache_transfer_granularity(
            self.grouped_block_size, self.lcm_block_size, self.cacheable_group_ids
        )
        # hybrid 才需要 coordinator：它把“池中哪些 hash 存在”伪装成本地 BlockPool。
        self.cache_coordinator = self._build_cache_coordinator()
        # _request_trackers 按请求保存 token 长度与各组 block 表；
        # _finished_partial_tail_metas 暂存 finish 时的尾块任务；
        # _preempted_req_ids 标记刚被抢占、下次调度需重建完整表的请求。
        # request_id -> full_token_ids
        self._request_trackers: dict[str, RequestTracker] = {}
        self._finished_partial_tail_metas: dict[str, ReqMeta] = {}
        self._preempted_req_ids: set[str] = set()
        # discard_partial_chunks 决定保存是否只按整页；_unfinished_requests 保存请求与
        # 分配表供异步加载；_async_loading_req_ids 是本步仍等待 worker 完成的加载。
        # Whether to discard partial chunks
        self._discard_partial_chunks = vllm_config.kv_transfer_config.get_from_extra_config(
            "discard_partial_chunks", True
        )
        self._unfinished_requests: dict[str, tuple[Request, list[list[int]]]] = {}
        self._async_loading_req_ids: set[str] = set()

        self._block_pool: BlockPool | None = None
        self._kv_cache_manager: KVCacheManager | None = None

        # 当 KV head 数与 TP size 不匹配时，同一 token 的 KV 由多个 rank 分摊，
        # 保存/加载需要跨 rank 协作，tp_mismatch 标记这种模式。
        use_mla = getattr(vllm_config.model_config, "use_mla", False)
        tp_mismatch_info = infer_tp_mismatch_info(
            self.kv_role,
            vllm_config.kv_transfer_config.kv_connector_extra_config,
            getattr(vllm_config.parallel_config, "tensor_parallel_size", 1),
            vllm_config.model_config.get_total_num_kv_heads(),
            use_mla if isinstance(use_mla, bool) else False,
            use_hybrid=self.use_hybrid,
        )
        self.tp_mismatch = tp_mismatch_info.enabled

        # backend 不支持时直接失败；scheduler client 负责 lookups/reset 等控制面 RPC。
        if backend_class is None:
            raise ValueError(f"Unsupported KV pool backend: {self.backend_name}")
        self.store_scheduler = backend_class.create_scheduler_client(vllm_config.parallel_config)

        model_config = vllm_config.model_config
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pp_rank = (vllm_config.parallel_config.rank // self.tp_size) % self.pp_size
        # PP 下 layerwise key 需要全局 layer 偏移（与 worker 的 pp_layer_offset 对齐），
        # 取不到时退回 0，保证单段部署也能工作。
        # Global layer offset for layerwise pool keys under PP (matches the
        # pool worker's pp_layer_offset).
        self.pp_layer_offset = 0
        try:
            start, _ = vllm_config.model_config.get_layers_start_end_indices(vllm_config.parallel_config)
            self.pp_layer_offset = start
        except AttributeError:
            self.pp_layer_offset = 0
        except Exception:
            self.pp_layer_offset = 0
        # MLA 只有 1 个 KV head；当 KV head 少于 TP size 时，一个 KV head 需要多个 rank
        # 协作写入，put_step 表示一次保存跨多少个 TP rank。
        self.use_mla = False
        if hasattr(model_config, "use_mla") and isinstance(model_config.use_mla, bool) and model_config.use_mla:
            self.use_mla = True
        if self.use_mla:
            self.num_kv_head = 1
        else:
            self.num_kv_head = model_config.get_total_num_kv_heads()
        if self.num_kv_head < self.tp_size:
            self.put_step = self.tp_size // self.num_kv_head
        else:
            self.put_step = 1
        # 记录本 PP 段的层数与模型短名，用于构造 key / event 标识。
        self.num_layers = vllm_config.model_config.get_num_layers(vllm_config.parallel_config)
        self.model_name = model_config.model.split("/")[-1]

        self.client: LookupKeyClient | None = None

    def _use_hybrid(self, vllm_config: VllmConfig, kv_cache_groups: list[Any] | None) -> bool:
        return uses_hybrid_kv_cache(vllm_config.scheduler_config, kv_cache_groups)

    def _get_or_create_request_tracker(self, req_id: str) -> RequestTracker:
        # 惰性创建空 tracker：请求首次出现时先占位，避免各调用点重复判空。
        tracker = self._request_trackers.get(req_id)
        if tracker is None:
            tracker = RequestTracker(
                req_id=req_id,
                token_len=0,
                allocated_block_ids=[],
            )
            self._request_trackers[req_id] = tracker
        return tracker

    def _build_cache_coordinator(self) -> AscendStoreCoordinator | None:
        """Build the hybrid cache-hit/mask coordinator (mirrors the worker)."""
        # 把 scheduler 侧配置镜像成 coordinator：调度页用传输粒度，hash 粒度、EAGLE、
        # partial hits、lookahead 必须与 worker 侧完全一致，否则两端命中语义会漂移。
        if self.kv_cache_config is None or not self.use_hybrid:
            return None
        return AscendStoreCoordinator(
            self.kv_cache_config.kv_cache_groups,
            scheduler_block_size=self.cache_transfer_granularity,
            hash_block_size=self.hash_block_size,
            group_block_sizes=self.grouped_block_size,
            group_cache_families=self.kv_cache_group_families,
            use_eagle=self.use_eagle,
            retention_interval=self.retention_interval,
            enable_partial_hash_hits=self.enable_partial_hash_hits,
            num_hash_lookahead_tokens=0 if vllm_version_is("0.34.0") else self.vllm_config.num_hash_lookahead_tokens,
        )

    def _floor_to_cache_transfer_granularity(self, token_len: int) -> int:
        # 向下取整到传输粒度：压缩组/跨 rank 聚合页只能整页恢复，不能停在页内。
        return token_len // self.cache_transfer_granularity * self.cache_transfer_granularity

    def _infer_mamba_groups(self) -> dict[int, int]:
        """Validate Mamba cache modes and return hybrid group scratch counts."""
        # Mamba 组必须处于 align 模式才能提供可复用的 state 快照，否则拒绝启动；
        # hybrid 下记录每组需要的投机 block 数，供 tracker 构建 scratch 表。
        if self.kv_cache_config is None:
            return {}

        num_mamba_speculative_blocks_by_group: dict[int, int] = {}
        for group_id, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups):
            kv_cache_spec = get_group_layout(kv_cache_group)
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                kv_cache_spec = next(iter(kv_cache_spec.kv_cache_specs.values()))
            if not isinstance(kv_cache_spec, MambaSpec):
                continue
            if getattr(kv_cache_spec, "mamba_cache_mode", None) != "align":
                if not vllm_version_is("0.34.0"):
                    raise NotImplementedError(
                        "AscendStore requires prefix caching for Mamba layers. Start vLLM with --enable-prefix-caching."
                    )
                raise NotImplementedError(
                    "AscendStore hybrid linear-attention support currently requires mamba_cache_mode='align'."
                )
            if self.use_hybrid:
                num_mamba_speculative_blocks_by_group[group_id] = kv_cache_spec.num_speculative_blocks
        return num_mamba_speculative_blocks_by_group

    def _max_pool_prefix_tokens(self, num_prompt_tokens: int) -> int:
        if vllm_version_is("0.34.0"):
            return num_prompt_tokens
        # The lookup may read the final complete stored page and reuse a
        # partial prefix. Reserve the final logit token after the page is found.
        return max(0, num_prompt_tokens - self.vllm_config.num_hash_lookahead_tokens)

    # 【阅读提示】命中查询主流程：先 pop 旧 LoadSpec（防止跨轮残留），
    # 再走 _lookup_external_hit_tokens（layerwise 用直查、整块模式走 ZMQ client）。
    # 命中长度要做三层裁剪：EAGLE 末尾页、整请求末 token、压缩组整页；
    # 最后写入 LoadSpec 并返回 (需要新分配的 token 数, 是否 load_async)。
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """
        Check for external KV cache hit.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.
        """
        # 等待准入的请求可能被多次查询：先丢弃上一轮 LoadSpec，miss 时不会残留旧计划。
        # A waiting request can be looked up again before it is admitted.
        # Never retain a load plan from an earlier hit across a miss/early return.
        self.load_specs.pop(request.request_id, None)
        # consumer 或显式关闭 lookup 时直接返回 0，不产生任何外部读取。
        if not self.enable_lookup:
            return 0, False

        # Core passes the candidate load start and owns local-tail arbitration:
        # it drops a local sub-block tail only if the remote hit strictly
        # extends it.

        # 走具体传输模式的命中查询：layerwise 直查 coordinator，整块模式走 ZMQ client。
        lookup_result = self._lookup_external_hit_tokens(request, num_computed_tokens)
        # 无结果或命中为 0 视为 miss；hit_length 已是裁剪到可复用边界的 token 数。
        if lookup_result is None or not lookup_result.hit_length:
            return 0, False
        num_external_hit_tokens = lookup_result.hit_length

        # 保留裁剪前的原始命中长度：保存时要据此跳过池里已有的前缀，避免重复写。
        store_skip_tokens = num_external_hit_tokens
        if self.use_eagle and not self.enable_partial_hash_hits:
            # Keep the draft model's recomputation zone intact: the
            # generation-point hidden states must be freshly computed, and the
            # local prefix-cache path already drops its trailing block
            # (drop_eagle_block). Only trim the external hit when it reaches
            # into the prompt's final granularity block, so that (local +
            # external) never covers the last block whose KV the engine will
            # rewrite during MTP draft/verify steps. Partial hits that stop on
            # an interior block boundary carry a valid mamba state snapshot
            # at that boundary and can be loaded as-is.
            # The final granularity block starts at the lcm-aligned boundary
            # containing the last token; num_tokens - lcm_block_size equals
            # that boundary only for lcm-aligned prompts and over-trims
            # unaligned prompts whose hit stops exactly on the boundary.
            # final_block_start 用 (num_tokens-1)//lcm*lcm 求“包含最后一个 token 的页起点”，
            # 比 num_tokens-lcm 更准确：未对齐 prompt 的命中若停在页边界不应被多裁。
            # 只有命中真正伸进该页时才回退一整页，且回退后不得低于本地已算前缀。
            final_block_start = (request.num_tokens - 1) // self.lcm_block_size * self.lcm_block_size
            hit_reaches_final_block = num_external_hit_tokens > final_block_start
            if hit_reaches_final_block:
                num_external_hit_tokens = max(
                    num_computed_tokens,
                    num_external_hit_tokens - self.lcm_block_size,
                )
        # 命中等于整条请求时强制减 1：最后一个 token 必须由本地计算出 logits。
        if num_external_hit_tokens == request.num_tokens:
            num_external_hit_tokens -= 1
        # 组数与可缓存组数不一致说明存在不可缓存的组（私有压缩器状态等）：
        # 这些状态只能本地整页重建，因此把命中向下取整，避免在压缩块内部恢复。
        if len(self.cacheable_group_ids) != len(self.original_block_size):
            # Private compressor state is rebuilt locally. Recompute the last
            # whole token page rather than resume inside a compressed block.
            num_external_hit_tokens = self._floor_to_cache_transfer_granularity(num_external_hit_tokens)

        # 已本地算过的前缀不需要再分配 block；只有超出本地前缀的部分才需要新分配。
        if num_external_hit_tokens < num_computed_tokens:
            need_to_allocate = 0
        else:
            need_to_allocate = num_external_hit_tokens - num_computed_tokens

        logger.info(
            "Reqid: %s, Total tokens %d, kvpool hit tokens: %d, need to load: %d",
            request.request_id,
            request.num_tokens,
            num_external_hit_tokens,
            need_to_allocate,
        )

        # 即使无需新分配，layerwise 也可能要消费已有 block 上的命中元数据；
        # 两者都不成立时直接 miss，不写 LoadSpec。
        process_hit_without_alloc = self._process_hit_without_alloc(store_skip_tokens)
        if need_to_allocate <= 0 and not process_hit_without_alloc:
            return 0, False

        # LoadSpec 同时记录“命中区间”和“保存起点”：
        #   vllm_cached_tokens 是本地已算前缀，kvpool_cached_tokens 是裁剪后可加载边界；
        #   can_load 在 update_state_after_alloc 校验通过后才置 True；
        #   kvpool_store_skip_tokens 用原始命中长度，避免把池中已有前缀再存一遍；
        #   tail_key_boundaries 记录各组末尾页的 key 边界，供组仲裁后仍能定位存储键。
        self.load_specs[request.request_id] = LoadSpec(
            vllm_cached_tokens=num_computed_tokens,
            kvpool_cached_tokens=num_external_hit_tokens,
            can_load=process_hit_without_alloc,
            kvpool_store_skip_tokens=store_skip_tokens,
            tail_key_boundaries=lookup_result.tail_key_boundaries,
        )
        logger.debug(
            "KV pool load spec created req=%s vllm_cached=%d kvpool_cached=%d "
            "need_to_allocate=%d load_async=%s use_layerwise=%s",
            request.request_id,
            num_computed_tokens,
            num_external_hit_tokens,
            need_to_allocate,
            self.load_async,
            self.use_layerwise,
        )

        # 返回需要新分配的 token 数与是否异步加载；异步时由 Core 先分配、后续步骤再补 ReqMeta。
        return need_to_allocate, self.load_async

    def _process_hit_without_alloc(self, store_skip_tokens: int) -> bool:
        """Whether to process an external hit without allocating new blocks."""
        # 基类不处理“无新分配的命中”；layerwise 子类覆盖为 store_skip_tokens>0，
        # 以便在已有 block 上直接消费命中元数据。
        return False

    def get_running_target_token_len(self, request: Request, num_new_tokens: int) -> int:
        """Choose the token length to record for a running request."""
        return min(request.num_computed_tokens + num_new_tokens, len(request.all_token_ids))

    def _running_load_spec(self, request_tracker: RequestTracker, num_current_tokens: int) -> LoadSpec | None:
        """Describe a load required by the current running step."""
        return None

    @abstractmethod
    def _lookup_external_hit_tokens(self, request: "Request", num_computed_tokens: int) -> StoreLookupResult | None:
        """Return the external cache hit using the selected transfer mode."""

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        """Decline finish-time tails unless the transfer mode supports them."""
        return False

    # 【阅读提示】分配完成后登记请求与目标 block 表（按 group 归一化），
    # 并校验 num_external_tokens == kvpool_cached - vllm_cached。
    # 校验通过才置 can_load=True；load_async 时把 req_id 放入待加载集合，
    # 供 build_connector_meta 生成异步加载的 ReqMeta。
    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        """
        Update KVConnector state after temporary buffer alloc.

        For SharedStorageConnector, update _request_needs_load
        if the CacheManager this allocated blocks for us.
        """
        # 只有存在外部 token 时才归一化传入的 block 表；否则留空，避免误用上一轮分配。
        local_block_ids: list[list[int]] = [[] for _ in self.kv_cache_group_ids]
        if num_external_tokens > 0:
            local_block_ids = normalize_block_ids_by_group(blocks.get_block_ids())

        # 无论是否有 LoadSpec 都要登记未完成请求：后续异步加载/保存都需要它。
        self._unfinished_requests[request.request_id] = (request, local_block_ids)
        # 没有 LoadSpec 说明本轮是 miss，直接返回，不创建加载计划。
        if request.request_id not in self.load_specs:
            # No KV tokens from external KV cache, return
            logger.debug(
                "KV pool update_state_after_alloc req=%s has no load spec; num_external_tokens=%d",
                request.request_id,
                num_external_tokens,
            )
            return

        # num_external_tokens=0 但保留 LoadSpec：layerwise 可能只需要命中元数据
        # （例如已有 block 覆盖前缀），不能在此时丢弃 can_load / 边界信息。
        if num_external_tokens == 0:
            # Preserve the hit policy chosen before allocation. Layerwise may
            # still need the hit metadata even when no new blocks were allocated.
            load_spec = self.load_specs[request.request_id]
            logger.debug(
                "KV pool load spec retained req=%s because num_external_tokens=0 "
                "can_load=%s vllm_cached=%d kvpool_cached=%d",
                request.request_id,
                load_spec.can_load,
                load_spec.vllm_cached_tokens,
                load_spec.kvpool_cached_tokens,
            )
            return

        # 校验 Core 传入的外部 token 数必须等于命中区间长度（kvpool - vllm）：
        # 这是分配与加载计划一致的唯一保证，不一致说明裁剪或调度对不上，必须尽早失败。
        assert (
            num_external_tokens > 0
            and num_external_tokens
            == self.load_specs[request.request_id].kvpool_cached_tokens
            - self.load_specs[request.request_id].vllm_cached_tokens
        ), (
            f"Mismatch in number of tokens: {num_external_tokens} vs "
            f"{self.load_specs[request.request_id].kvpool_cached_tokens} - "
            f"{self.load_specs[request.request_id].vllm_cached_tokens}"
            f" for request {request.request_id}"
        )

        # 校验通过才允许 worker 真正发起加载；异步模式登记 req_id 供后续步骤补发 ReqMeta。
        self.load_specs[request.request_id].can_load = True
        if self.load_async:
            self._async_loading_req_ids.add(request.request_id)
        logger.debug(
            "KV pool load spec enabled req=%s num_external_tokens=%d vllm_cached=%d kvpool_cached=%d groups=%s",
            request.request_id,
            num_external_tokens,
            self.load_specs[request.request_id].vllm_cached_tokens,
            self.load_specs[request.request_id].kvpool_cached_tokens,
            [len(blocks) for blocks in local_block_ids],
        )

    def _get_last_chunk_tokens_num(self, prompt_token_ids: list[int]) -> int:
        # 丢弃部分块时把长度向下对齐到传输粒度（只保存完整页）；
        # 否则保留原长度，让 layerwise/partial 模式保存尾块。
        if self._discard_partial_chunks:
            return self._floor_to_cache_transfer_granularity(len(prompt_token_ids))
        return len(prompt_token_ids)

    def _build_req_meta(
        self,
        request_tracker: RequestTracker,
        block_hashes,
        load_spec: LoadSpec | None,
        prompt_token_ids: list[int],
        skip_save: bool | None,
    ):
        # layerwise 尾块仍需要上一步的 checkpoint，因此用 prefill_end_tokens 作为
        # “最后块”判据；整块模式按是否丢弃部分块对齐 prompt 长度。
        if self.layerwise_offload:
            # A trailing partial chunk still needs the previous step's checkpoint.
            last_chunk_tokens_num = request_tracker.prefill_end_tokens or len(prompt_token_ids)
        else:
            last_chunk_tokens_num = self._get_last_chunk_tokens_num(prompt_token_ids)
        # is_last_chunk 由 tracker 当前长度是否覆盖最后块决定；skip_save 来自调用方，
        # 若同时带 can_load 的 load_spec，from_request_tracker 会强制跳过保存。
        return ReqMeta.from_request_tracker(
            request_tracker,
            self.cache_transfer_granularity,
            load_spec=load_spec,
            skip_save=skip_save,
            block_hashes=block_hashes,
            is_last_chunk=request_tracker.token_len >= last_chunk_tokens_num,
            discard_partial_chunks=self._discard_partial_chunks,
            original_block_size=self.original_block_size,
            kv_cache_group_families=self.kv_cache_group_families,
            save_partial_block=self.layerwise_offload,
            hash_block_size=self.hash_block_size,
            enable_partial_hash_hits=self.enable_partial_hash_hits,
        )

    def _process_new_request(
        self,
        request: Request,
        scheduler_output: SchedulerOutput,
        force_skip_save: bool,
    ) -> ReqMeta | None:
        # Model Runner V2 会用 scheduled_new_reqs 重建完整 block 表：先清抢占标记，
        # 让下一次 RUNNING 增量在完整表上追加，而不是从 delta 重建丢失保存进度。
        # Model Runner V2 resumes through scheduled_new_reqs with a full block
        # table. Clear the marker so the next RUNNING delta extends this table
        # instead of rebuilding the tracker from the delta and resetting save
        # progress.
        self._preempted_req_ids.discard(request.req_id)
        # 取出本轮命中计划；new 请求只在这一步消费一次。
        load_spec = self.load_specs.pop(request.req_id, None)
        # 本步后的总长度 = 已完成 token + 本步调度 token。
        num_tokens_to_compute = request.num_computed_tokens + scheduler_output.num_scheduled_tokens[request.req_id]
        # 未登记过的请求被当作 new 调度属于状态不一致，直接报错。
        request_tuple = self._unfinished_requests.get(request.req_id)
        if request_tuple is None:
            raise ValueError(
                f"Request {request.req_id} is not in _unfinished_requests, but it is scheduled as a new request"
            )
        request_real = request_tuple[0]
        # block 表按组归一化，同时保留原始 Request（含 block_hashes/all_token_ids）。
        block_ids_by_group = normalize_block_ids_by_group(request.block_ids)
        previous_tracker = self._request_trackers.get(request.req_id)
        # 重建 tracker：num_saved_tokens 归零表示本请求尚未保存；只有开启 kv events
        # 才复制 token_ids；GVA 偏移从上一轮继承，保持层内地址连续。
        prefill_tokens = _new_req_prefill_tokens(request)
        request_tracker = RequestTracker(
            req_id=request.req_id,
            token_len=num_tokens_to_compute,
            allocated_block_ids_by_group=block_ids_by_group,
            num_saved_tokens=0,
            token_ids=(prefill_tokens[:num_tokens_to_compute].copy() if self.enable_kv_events else None),
            num_prompt_tokens=len(request.prompt_token_ids),
            prefill_end_tokens=len(prefill_tokens),
            block_gvas=(previous_tracker.block_gvas.copy() if previous_tracker else []),
            gva_block_offset=(previous_tracker.gva_block_offset if previous_tracker else 0),
            num_mamba_speculative_blocks_by_group=self.num_mamba_speculative_blocks_by_group,
            block_sizes=self.grouped_block_size,
        )
        self._request_trackers[request.req_id] = request_tracker
        # 生成 ReqMeta：带 load_spec 时本步先加载，force_skip_save 由角色决定是否禁写。
        return self._build_req_meta(
            request_tracker,
            request_real.block_hashes,
            load_spec,
            prefill_tokens,
            force_skip_save,
        )

    def _process_preempted_cached_request(
        self,
        new_block_ids,
        req_id: str,
        i: int,
        cached_reqs,
        scheduler_output: SchedulerOutput,
        force_skip_save: bool,
    ) -> ReqMeta | None:
        # 被抢占后重新调度同样拿到完整 block 表：清标记并重建 tracker，与 new 的区别是
        # token 源用 all_token_ids（可能已解码），prefill_end 取全长。
        new_block_ids_by_group = normalize_block_ids_by_group(new_block_ids)
        self._preempted_req_ids.discard(req_id)
        load_spec = self.load_specs.pop(req_id, None)
        request_tuple = self._unfinished_requests.get(req_id)
        if request_tuple is None:
            raise ValueError(
                f"Request {req_id} is not in _unfinished_requests, but it is scheduled as a preempted cached request"
            )
        request_real = request_tuple[0]
        num_tokens_to_compute = request_real.num_computed_tokens + scheduler_output.num_scheduled_tokens[req_id]
        previous_tracker = self._request_trackers.get(req_id)
        request_tracker = RequestTracker(
            req_id=req_id,
            token_len=num_tokens_to_compute,
            allocated_block_ids_by_group=new_block_ids_by_group,
            num_saved_tokens=0,
            token_ids=(request_real.all_token_ids[:num_tokens_to_compute].copy() if self.enable_kv_events else None),
            num_prompt_tokens=len(request_real.prompt_token_ids),
            prefill_end_tokens=len(request_real.all_token_ids),
            block_gvas=(previous_tracker.block_gvas.copy() if previous_tracker else []),
            gva_block_offset=(previous_tracker.gva_block_offset if previous_tracker else 0),
            num_mamba_speculative_blocks_by_group=self.num_mamba_speculative_blocks_by_group,
            block_sizes=self.grouped_block_size,
        )
        self._request_trackers[req_id] = request_tracker
        return self._build_req_meta(
            request_tracker,
            request_real.block_hashes,
            load_spec,
            list(request_real.all_token_ids),
            force_skip_save,
        )

    def _process_running_cached_request(
        self,
        new_block_ids,
        req_id: str,
        i: int,
        cached_reqs,
        scheduler_output: SchedulerOutput,
        force_skip_save: bool,
    ) -> ReqMeta | None:
        # 普通 decode 只有在 save_decode_cache 或 layerwise_offload 时才需要每步保存，
        # 否则直接返回，避免每个 decode step 产生无意义任务。
        # Reused buffers must save every step; otherwise only explicit
        # save_decode_cache keeps Decode increments.
        req_tuple = self._unfinished_requests.get(req_id)
        num_computed_tokens = cached_reqs.num_computed_tokens[i]
        request_tracker = self._request_trackers.get(req_id)
        if request_tracker is None:
            raise ValueError(f"Request {req_id} is not in _request_trackers, but it is scheduled to be cached")
        # 用 prefill 结束位置区分 prefill 与 decode 阶段；decode 且不允许保存时提前退出。
        prefill_end_tokens = request_tracker.prefill_end_tokens or request_tracker.num_prompt_tokens or 0
        is_decoding = num_computed_tokens >= prefill_end_tokens
        if is_decoding and not self.save_decode_cache and not self.layerwise_offload:
            return None
        # 用请求自身的 computed tokens 与调度增量计算本步目标长度，避免重复计入。
        num_new_tokens = scheduler_output.num_scheduled_tokens[req_id]
        # 正常路径下请求一定在未完成表中；缺失说明 tracker 与调度状态不同步。
        if req_tuple:
            request = req_tuple[0]
            # The scheduler rolls this back when speculative tokens are rejected.
            num_current_tokens = request.num_computed_tokens
            target_token_len = self.get_running_target_token_len(request, num_new_tokens)
            new_token_ids = request.all_token_ids[num_current_tokens:target_token_len]
            if request_tracker.token_ids is not None and new_token_ids:
                request_tracker.token_ids.extend(new_token_ids)
            request_tracker.token_len = target_token_len
        else:
            raise ValueError(f"Request {req_id} is not in _unfinished_requests, but it is scheduled to be cached")
        # 有新 block 时按旧 computed tokens 定位起点，把增量并入 tracker 的组表。
        if new_block_ids is not None:
            request_tracker.update(new_block_ids, request.num_computed_tokens)
        self._sync_swa_block_ids(request_tracker)
        # running 阶段一般不再产生外部加载计划，子类可覆盖 _running_load_spec。
        load_spec = self._running_load_spec(request_tracker, num_current_tokens)
        # A consumer skips Prefill writes, including KV received over PD.
        # Its first Decode save may restore missing Prefill ancestors in the pool.
        # consumer 默认跳过 Prefill 写入（由 PD 传输负责）；只有 decode 且开启
        # save_decode_cache 时才允许补存，避免把未落地的前缀当成可写。
        skip_save = force_skip_save and not (is_decoding and self.save_decode_cache)
        meta = self._build_req_meta(
            request_tracker,
            request.block_hashes,
            load_spec,
            request.prompt_token_ids,
            skip_save,
        )
        # 记录本步开始前的已算前缀，供 worker 区分任务覆盖的增量范围。
        if meta is not None:
            meta.computed_prefix_tokens = num_current_tokens
        return meta

    def _sync_swa_block_ids(self, tracker: RequestTracker) -> None:
        """Use the current request table rather than retained SWA block IDs."""
        # SWA 组的 block 会被 Core 复用/搬移，tracker 中的旧表可能已失效，
        # 必须每步用 KV cache manager 的当前表覆盖，避免保存到已回收的 block。
        if not self.swa_group_ids:
            return
        assert self._kv_cache_manager is not None
        current_ids = self._kv_cache_manager.get_block_ids(tracker.req_id)
        for group_id in self.swa_group_ids:
            if group_id < len(current_ids) and group_id < len(tracker.allocated_block_ids_by_group):
                tracker.allocated_block_ids_by_group[group_id][:] = current_ids[group_id]

    def _process_async_load_request(
        self,
        request_id: str,
        request: Request,
        block_ids: list[list[int]],
    ) -> ReqMeta | None:
        # 取出待异步加载请求的计划；已被消费说明加载已开始或取消，直接跳过。
        load_spec = self.load_specs.pop(request_id, None)
        if not load_spec:
            return None
        # 命中长度若恰好是 prompt-1 且非整页，补 1 以覆盖到边界，保证加载完成后
        # tracker 长度与 block 表对齐。
        num_tokens_to_compute = load_spec.kvpool_cached_tokens
        if (num_tokens_to_compute % self._block_size != 0) and (
            num_tokens_to_compute == len(request.prompt_token_ids) - 1
        ):
            num_tokens_to_compute = num_tokens_to_compute + 1
        # 异步加载不走 new/cached 分支，这里重建 tracker；block 表用分配时保存的副本。
        previous_tracker = self._request_trackers.get(request_id)
        request_tracker = RequestTracker(
            req_id=request_id,
            token_len=num_tokens_to_compute,
            allocated_block_ids_by_group=block_ids,
            num_saved_tokens=0,
            num_prompt_tokens=len(request.prompt_token_ids),
            prefill_end_tokens=len(request.prompt_token_ids),
            block_gvas=(previous_tracker.block_gvas.copy() if previous_tracker else []),
            gva_block_offset=(previous_tracker.gva_block_offset if previous_tracker else 0),
            num_mamba_speculative_blocks_by_group=self.num_mamba_speculative_blocks_by_group,
            block_sizes=self.grouped_block_size,
        )
        self._request_trackers[request_id] = request_tracker
        # 生成只带 load 的 ReqMeta；skip_save=None 表示不强制跳过保存，交给后续规则决定。
        return ReqMeta.from_request_tracker(
            request_tracker,
            self.cache_transfer_granularity,
            load_spec=load_spec,
            skip_save=None,
            block_hashes=request.block_hashes,
            discard_partial_chunks=self._discard_partial_chunks,
            original_block_size=self.original_block_size,
            kv_cache_group_families=self.kv_cache_group_families,
            hash_block_size=self.hash_block_size,
        )

    # 【阅读提示】构造本步 AscendConnectorMetadata：
    #   1) 清理 finished / preempted 的 tracker、LoadSpec、未完成请求；
    #   2) 对 scheduled_new_reqs / scheduled_cached_reqs 生成 ReqMeta；
    #   3) 对未调度但仍在异步加载的请求补发 ReqMeta（_process_async_load_request）；
    #   4) 非 layerwise 再补 boundary-state offload 与当前 save block 表；
    #   5) 逐条 retain_blocks_for_save，钉住保存源 block。
    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> AscendConnectorMetadata:
        """Attach the connector metadata to the request object.

        This function should NOT modify other fields in the scheduler_output
        except the `kv_connector_metadata` field.
        Also, calling this function will reset the state of the connector.
        """
        # consumer 默认不写 Prefill 结果（由 PD 传输负责），force_skip_save 是保存侧默认值。
        force_skip_save = self.kv_role == "kv_consumer"

        # 清理已结束请求：若其 LoadSpec 仍可加载且仍在异步集合中，说明计划从未下发，
        # 需要通知 worker 取消；随后删除 tracker / 未完成记录 / 抢占标记。
        cancelled_load_req_ids = set()
        for finished_req_id in scheduler_output.finished_req_ids:
            load_spec = self.load_specs.pop(finished_req_id, None)
            if load_spec is not None and load_spec.can_load and finished_req_id in self._async_loading_req_ids:
                # Core is waiting for receive completion once it hands us the
                # destination pages. A spec still present here was never sent.
                cancelled_load_req_ids.add(finished_req_id)
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)
            self._preempted_req_ids.discard(finished_req_id)

        # 被抢占请求的 tracker 与异步标记一并清理：抢占后 block 可能被回收，旧计划失效。
        for req_id in scheduler_output.preempted_req_ids:
            self._preempted_req_ids.update(scheduler_output.preempted_req_ids)
            self._request_trackers.pop(req_id, None)
            self._unfinished_requests.pop(req_id, None)
            self._async_loading_req_ids.discard(req_id)

        # 元数据携带抢占集合与待异步加载集合，cancelled 集合让 worker 释放等待中的接收。
        meta = AscendConnectorMetadata(
            scheduler_output.preempted_req_ids,
            self._async_loading_req_ids.copy(),
            cancelled_load_req_ids=cancelled_load_req_ids,
        )

        # new 请求：重建 tracker 并生成 ReqMeta（可能同时带 load）。
        for request in scheduler_output.scheduled_new_reqs:
            req_meta = self._process_new_request(request, scheduler_output, force_skip_save)
            if req_meta is not None:
                meta.add_request(req_meta)

        # 只有可写端才处理 cached 请求；无新 block 且没有任何需要边界检查的特性时跳过，
        # 因为 decode 的 block 通常在填充前一步就已分配。
        cached_reqs = scheduler_output.scheduled_cached_reqs
        if self.can_put:
            for i, req_id in enumerate(cached_reqs.req_ids):
                new_block_ids = cached_reqs.new_block_ids[i]
                # A decode block is normally allocated before the step that
                # fills it. Decode offload must therefore inspect boundary
                # steps even when this tick allocated no new block.
                if (
                    not new_block_ids
                    and not self.tp_mismatch
                    and not self.layerwise_offload
                    and not self.save_decode_cache
                    and not self.enable_partial_hash_hits
                ):
                    continue
                # 被抢占后重新调度的请求走“完整表重建”分支；没有新 block 时无保存需求。
                if req_id in self._preempted_req_ids:
                    if not new_block_ids:
                        continue
                    req_meta = self._process_preempted_cached_request(
                        new_block_ids,
                        req_id,
                        i,
                        cached_reqs,
                        scheduler_output,
                        force_skip_save,
                    )
                # 普通 running 请求：增量更新 tracker 并决定是否产生保存任务。
                else:
                    req_meta = self._process_running_cached_request(
                        new_block_ids,
                        req_id,
                        i,
                        cached_reqs,
                        scheduler_output,
                        force_skip_save,
                    )
                if req_meta is not None:
                    meta.add_request(req_meta)

        # 处理“未调度但仍在异步加载”的请求：先从全集里剔除本步 new 与 cached 请求，
        # 单元素时用一次成员判断，多元素时按大小选择直接差集或稀疏交集，避免复制大 batch。
        if self._unfinished_requests:
            # Index unfinished IDs instead of copying a potentially large decode
            # batch. Keep the original dictionary order when processing them.
            unscheduled_request_ids = set(self._unfinished_requests)
            unscheduled_request_ids.difference_update(req.req_id for req in scheduler_output.scheduled_new_reqs)
            if len(unscheduled_request_ids) == 1:
                # A single membership check needs no index of cached IDs.
                request_id = next(iter(unscheduled_request_ids))
                if request_id in cached_reqs.req_ids:
                    unscheduled_request_ids.clear()
            elif unscheduled_request_ids:
                if len(unscheduled_request_ids) >= len(cached_reqs.req_ids):
                    unscheduled_request_ids.difference_update(cached_reqs.req_ids)
                else:
                    # Sparse lookups can finish once all unfinished IDs match.
                    unscheduled_request_ids.difference_update(unscheduled_request_ids.intersection(cached_reqs.req_ids))
            for request_id, (request, block_ids) in self._unfinished_requests.items():
                if request_id in unscheduled_request_ids:
                    req_meta = self._process_async_load_request(request_id, request, block_ids)
                    if req_meta is not None:
                        meta.add_request(req_meta)

        # layerwise 的 block 表来自 tracker，不能消费 Core 的独立 checkpoint，提前返回。
        # Layerwise transfer uses the request tracker's block tables. Only
        # bulk transfer can consume and pin Core's standalone checkpoints.
        if self.use_layerwise:
            return meta

        # 非 layerwise：先处理 Core 交出的 boundary checkpoint（Mamba 状态），
        # 再用当前 block 表替换 tracker 镜像中的保存源。
        state = getattr(scheduler_output, "kv_connector_block_state", None)
        if state is not None and state.boundary_state_offloads and self.can_put:
            self._handle_boundary_state_offloads(state.boundary_state_offloads, meta)
        self._apply_current_save_block_ids(meta, scheduler_output)
        # Finish-time sources were pinned before request cleanup and do not
        # require a current block table.
        # 先挂上 finish 时已钉住的部分尾块任务（其源 block 已保留，无需当前表）。
        for req_meta in self._finished_partial_tail_metas.values():
            meta.add_request(req_meta)
        self._finished_partial_tail_metas.clear()
        # 最后逐条钉住保存源，确保 worker 发送期间 block 不被回收。
        for req_meta in meta.requests:
            self.retain_blocks_for_save(req_meta)
        return meta

    def _handle_boundary_state_offloads(
        self, offloads: dict[str, list[tuple[int, int, int]]], meta: AscendConnectorMetadata
    ) -> None:
        """Attach Core's exact checkpoint sources, creating boundary-only jobs as needed."""
        coord = self.cache_coordinator
        assert coord is not None
        # 已有保存任务的请求复用其 ReqMeta；否则需要为“只有边界状态”的请求新建任务。
        save_metas = {req.req_id: req for req in meta.requests if req.can_save}
        for req_id, entries in offloads.items():
            tracker = self._request_trackers.get(req_id)
            request = self._unfinished_requests.get(req_id)
            if tracker is None or request is None or not self.can_put:
                continue
            # 只接受 Mamba 组、block>0 且边界不超过 prompt 末尾的条目，其余视为无效。
            accepted = [
                BoundaryPut(group, block, boundary)
                for group, block, boundary in entries
                if group in coord.mamba_group_ids
                and block > 0
                and boundary <= (tracker.prefill_end_tokens or tracker.num_prompt_tokens or 0)
            ]
            if not accepted:
                continue
            # 没有正常保存范围时新建 can_save 任务，token_len_chunk=0 表示只发布边界状态。
            req_meta = save_metas.get(req_id)
            if req_meta is None:
                req_meta = ReqMeta(
                    req_id=req_id,
                    token_len_chunk=0,
                    can_save=True,
                    block_hashes=list(request[0].block_hashes),
                    num_prompt_tokens=tracker.num_prompt_tokens,
                    completed_token_len=tracker.token_len,
                )
                meta.add_request(req_meta)
                save_metas[req_id] = req_meta
            # 边界源是精确 block，后续 retain_blocks_for_save 会逐个钉住。
            req_meta.boundary_puts = accepted

    def _apply_current_save_block_ids(self, meta: AscendConnectorMetadata, output: SchedulerOutput) -> None:
        """Replace tracker mirrors with Core's current tables for save jobs."""
        # 保存任务必须使用 Core 当前的 block 表：tracker 镜像可能已被复用/搬移。
        save_metas = [req for req in meta.requests if req.can_save]
        if not save_metas:
            return
        # 缺少 block state 属于状态不一致（Core 未提供当前表），直接断言失败。
        state = output.kv_connector_block_state
        assert state is not None, "Current block tables are required for AscendStore jobs"
        for req_meta in save_metas:
            block_ids = state.get_block_ids(req_meta.req_id)
            assert block_ids is not None, f"Missing Core save block table: {req_meta.req_id}"
            req_meta.block_ids_by_group = [list(group) for group in block_ids]

    def retain_blocks_for_save(self, req_meta: ReqMeta) -> None:
        """Bulk transfers override this hook to retain their save sources."""
        # 基类不钉住任何 block；整块模式在子类中用 InFlightSaveBlockTracker 实现。
        return None

    def has_pending_push_work(self) -> bool:
        return False

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """Update requests whose external loads have finished."""
        if connector_output.finished_recving:
            self._async_loading_req_ids.difference_update(connector_output.finished_recving)

    # 【阅读提示】基类恒返回 (False, None)：不通过 connector 延迟释放请求。
    # 整块保存的延迟由 InFlightSaveBlockTracker 按 worker 完成事件 quorum 控制，
    # 因此这里释放 token ownership 是安全的。
    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Release request ownership; bulk save events hold their own block references."""
        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Release request ownership across all groups."""
        # 全组版本与单组一致：持有引用的保存任务自己负责延迟释放，这里立即归还所有权。
        return False, None

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        self._block_pool = gpu_block_pool

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        self._kv_cache_manager = kv_cache_manager

    def reset_store(self) -> bool:
        """Drain the send queue and ``remove_all`` when no in-flight blocks are held."""
        # 只有在没有待加载请求、且除 null block 外的 block 都已归还时才允许 remove_all，
        # 否则清空存储会让仍在传输的 block 悬空。
        stale_ids = bool(self._async_loading_req_ids)
        # True when any block besides the null block is still held.
        if self._block_pool is None:
            blocks_still_referenced = True
        else:
            used = self._block_pool.num_gpu_blocks - self._block_pool.get_num_free_blocks()
            blocks_still_referenced = used != 1
        if stale_ids and blocks_still_referenced:
            logger.error(
                "AscendStore reset_store refused; blocks still referenced loading_req_ids=%s",
                self._async_loading_req_ids,
            )
            return False
        # 只剩“过期的加载标记”而没有 block 被持有时，可以安全清掉这些标记再 reset。
        if stale_ids:
            self._async_loading_req_ids.clear()

        # 惰性创建 lookup client 并发送 reset；NACK/异常都视为失败，不影响调度状态。
        if self.client is None:
            self.client = LookupKeyClient(self.vllm_config)
        try:
            ok = self.client.reset()
            if ok:
                logger.info("AscendStore reset via remove_all succeeded.")
            else:
                logger.warning("AscendStore reset returned NACK from worker.")
            return ok
        except Exception as e:
            logger.error("AscendStore reset_store RPC failed: %s", e)
            return False


class KVPoolScheduler(BaseKVPoolScheduler):
    """Scheduler for whole-block KV pool transfers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig | None = None,
    ) -> None:
        super().__init__(vllm_config, use_layerwise, kv_cache_config)
        # 记录外部加载失败的请求（HiSparse 下不再重试）；in-flight tracker 按 world_size
        # 等待所有 rank 的完成事件 quorum，并单独跟踪 SWA 组的延迟释放。
        self._failed_external_load_req_ids: set[str] = set()
        self._in_flight_save_blocks = InFlightSaveBlockTracker(
            vllm_config.parallel_config.world_size, self.swa_group_ids
        )

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        # 只有 HiSparse 布局才把失败请求加入黑名单：普通模式下失败可由 Core 重调度恢复。
        if connector_output.failed_recving and has_hisparse_cache_layout(self.kv_cache_config):
            for request_id in self._async_loading_req_ids & connector_output.failed_recving:
                request_and_blocks = self._unfinished_requests.get(request_id)
                if request_and_blocks is not None and not request_and_blocks[0].is_finished():
                    self._failed_external_load_req_ids.add(request_id)
        # worker 回报的完成事件在这里结算，累计到 world_size 后释放对应的保存源 block。
        super().update_connector_output(connector_output)
        meta = connector_output.kv_connector_worker_meta
        if isinstance(meta, AscendStoreKVConnectorWorkerMetadata) and self._block_pool is not None:
            self._in_flight_save_blocks.complete(meta.completed_events, self._block_pool)

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        # 请求正常结束（或释放）时清除失败标记，避免 req_id 复用时误判。
        self._failed_external_load_req_ids.discard(request.request_id)
        return super().request_finished_all_groups(request, block_ids)

    def has_pending_push_work(self) -> bool:
        # 有未完成的保存任务时，调度器需要保持推进，避免请求被永久挂起。
        return self._in_flight_save_blocks.has_pending_work()

    def reset_store(self) -> bool:
        # 仍有被 tracker 持有的 block 时拒绝 reset，防止清空正在发送的源。
        tracker = self._in_flight_save_blocks
        if tracker.has_tracked_blocks():
            logger.error(
                "AscendStore reset_store refused; in-flight saves still track sending_events=%s sending_blocks=%s",
                list(tracker.sending_events),
                list(tracker.sending_blocks),
            )
            return False
        return super().reset_store()

    def retain_blocks_for_save(self, req_meta: ReqMeta) -> None:
        """Retain checkpoint sources and live SWA blocks for the bulk save."""
        # 部分尾块保存需要额外发布非 Mamba 组的 KV（Mamba 组由 Core 的 boundary put
        # 覆盖），追加到已有边界源前面，再统一交给 tracker 钉住。
        if req_meta.can_save and req_meta.event_id is None and self.cache_coordinator is not None:
            if tail := self._partial_tail_non_mamba_puts(req_meta):
                req_meta.boundary_puts = [*tail, *(req_meta.boundary_puts or [])]
        # 统一钉住所有保存源：boundary_puts + 普通保存范围的 SWA block。
        self._in_flight_save_blocks.retain(
            req_meta,
            self._block_pool,
        )

    def _partial_tail_non_mamba_puts(self, req_meta: ReqMeta) -> list[BoundaryPut]:
        """Locate the non-Mamba blocks a partial-tail save publishes.

        A later request resumes at the prompt's Mamba checkpoint (``boundary``)
        only if both pieces of KV are stored:

        - Mamba groups: the state at ``boundary``, handed off by Core as a
          boundary put of its own, so Mamba groups are not listed here.
        - Other groups: the KV from the last LCM-aligned normal save up to
          ``boundary`` plus the group's EAGLE proof margin (``proof_end``).
          Each block is keyed by the hash at its end, clipped to ``proof_end``.

        Groups whose proof is not computed yet are omitted. For example, with
        LCM 16, blocks of 4 tokens, and a checkpoint at 44, the full-attention
        blocks are 8-10, keyed at 36, 40 and 44.

        A Mamba state handed off at any other position, i.e. a shared-prefix
        junction (``--enable-mamba-shared-prefix-checkpoint``), adds no puts here.
        """
        coord = self.cache_coordinator
        assert coord is not None
        # 找出 Mamba 组中非整页的 boundary put：只有这些“页内 checkpoint”才需要补发
        # 非 Mamba 的注意力 KV；整页边界由正常保存覆盖。
        mamba_tails = [
            put.num_tokens
            for put in req_meta.boundary_puts or []
            if put.group_id in coord.mamba_group_ids and put.num_tokens % self.grouped_block_size[put.group_id]
        ]
        # 触发条件：存在页内 Mamba checkpoint，或本任务被标记为要发布 prompt 尾块。
        # The tail is due on the save that first covers the prompt, or when Mamba
        # hands off its checkpoint state.
        if not mamba_tails and not req_meta.publish_partial_tail:
            return []
        prompt_tokens = req_meta.num_prompt_tokens
        completed = req_meta.completed_token_len
        assert prompt_tokens is not None and completed is not None
        hash_block_size = coord.hash_block_size
        # Core drops the Mamba checkpoint whenever EAGLE block drop is on,
        # whichever groups carry the eagle flag.
        # boundary 是 Core 认为可复用的 Mamba checkpoint 位置：0.34 用 Mamba 预填充位置，
        # 新版用可复用前缀长度，二者都受 lookahead/hash 粒度影响。
        if vllm_version_is("0.34.0"):
            boundary = get_mamba_prefill_checkpoint_position(prompt_tokens, hash_block_size, coord.use_eagle)
        else:
            boundary = get_reusable_prefix_length(prompt_tokens, coord.num_hash_lookahead_tokens, hash_block_size)
        # Any other sub-block Mamba hand-off is a shared-prefix junction. Its
        # attention KV, EAGLE proof included, ends on an attention block end no
        # later than this checkpoint's proof, so normal and prompt-tail saves
        # store it.
        # 非“发布尾块”模式下，只有 boundary 恰好是 Mamba 页内 checkpoint 时才继续；
        # 其他位置属于共享前缀 junction，正常保存已覆盖其注意力 KV。
        if not req_meta.publish_partial_tail and boundary not in mamba_tails:
            return []
        # 边界必须在 hash 范围内，且从最近一个 lcm 对齐点开始补块。
        num_hashes = len(req_meta.block_hashes)
        if boundary == 0 or boundary // hash_block_size > num_hashes:
            return []
        start = boundary // coord.lcm_block_size * coord.lcm_block_size
        puts: list[BoundaryPut] = []
        # 逐组补发：跳过 Mamba 组与不可缓存组；proof_end 加上 EAGLE 证明余量，
        # 未算完或超出 hash 数的组先跳过；按块尾 hash 裁剪到 proof_end。
        # Ascend keeps original group IDs; exclude non-cacheable groups here
        # rather than renumbering the block tables as Mooncake Store does.
        for group_id in self.cacheable_group_ids:
            if group_id in coord.mamba_group_ids:
                continue
            proof_end = boundary + coord.eagle_proof_margin_by_group.get(group_id, 0)
            if proof_end > completed or proof_end // hash_block_size > num_hashes:
                continue
            # 从 start 对应的块下标开始，直到覆盖 proof_end 的最后一个块。
            block_size = self.grouped_block_size[group_id]
            group_blocks = req_meta.block_ids_by_group[group_id]
            for block_idx in range(start // block_size, cdiv(proof_end, block_size)):
                if block_idx >= len(group_blocks):
                    break
                block_id = group_blocks[block_idx]
                if block_id == NULL_BLOCK_ID:
                    continue
                # 块尾 hash 裁剪到 proof_end；NULL block 不发布。
                num_tokens = min((block_idx + 1) * block_size, proof_end)
                puts.append(BoundaryPut(group_id, block_id, num_tokens))
        return puts

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        """Queue and pin a finish-time tail for the next connector step."""
        # 不能写池或没有尾块条目时直接拒绝；tracker 不存在/block 表为空说明未真正分配。
        if not self.can_put or not partial_tail_offloads:
            return False
        tracker = self._request_trackers.get(request.request_id)
        if tracker is None or not any(block_ids):
            return False
        # 同一请求的多个尾块必须共享同一个 boundary，否则无法组成一致快照；
        # 边界超过 prefill 末尾说明数据还没算完，拒绝。
        boundaries = {boundary for _, _, boundary in partial_tail_offloads}
        if len(boundaries) != 1:
            raise ValueError("Partial-tail offloads for one request must share a boundary")
        boundary_tokens = next(iter(boundaries))
        assert tracker.prefill_end_tokens is not None
        if boundary_tokens > tracker.prefill_end_tokens:
            return False

        coord = self.cache_coordinator
        assert coord is not None
        # 只接受 Mamba 组且非 NULL 的条目：非 Mamba 的注意力 KV 由
        # _partial_tail_non_mamba_puts 补，Core 不应重复交接。
        mamba_puts: list[BoundaryPut] = []
        for group_id, block_id, boundary in partial_tail_offloads:
            # Ascend retains Core's group IDs instead of remapping Store groups.
            if group_id not in coord.mamba_group_ids:
                return False
            if block_id == NULL_BLOCK_ID:
                return False
            mamba_puts.append(BoundaryPut(group_id, block_id, boundary))
        # 构造只含边界源的 ReqMeta，completed_token_len 取当前已算 token 数。
        req_meta = ReqMeta(
            req_id=request.request_id,
            token_len_chunk=0,
            can_save=True,
            block_ids_by_group=[list(group) for group in block_ids],
            block_hashes=list(request.block_hashes),
            num_prompt_tokens=request.num_prompt_tokens,
            completed_token_len=request.num_computed_tokens,
            boundary_puts=mamba_puts,
        )
        # 先补非 Mamba 的注意力证明，再拼上 Mamba 状态，形成一个完整可恢复快照。
        req_meta.boundary_puts = [*self._partial_tail_non_mamba_puts(req_meta), *mamba_puts]
        assert request.request_id not in self._finished_partial_tail_metas
        # 该任务没有普通保存范围，只钉住精确边界源；随后暂存到 finish 表，等下一步
        # build_connector_meta 统一挂到元数据上。
        # This job has no normal save range. Pin only its exact boundary sources.
        self._in_flight_save_blocks.retain(req_meta, self._block_pool)
        self._finished_partial_tail_metas[request.request_id] = req_meta
        # The store job owns exact block refs, so request cleanup need not wait.
        return False

    # 【阅读提示】整块模式的命中查询：按丢弃/压缩组策略把 prompt 长度裁到
    # 传输粒度，再用 request.block_hashes 走 LookupKeyClient（惰性创建/重建）。
    # hbm_hit_tokens 会把本地已算前缀并入池命中的可达性判定。
    def _lookup_external_hit_tokens(self, request: Request, num_computed_tokens: int) -> StoreLookupResult | None:
        # Core may reschedule the request with zero computed tokens after an
        # import failure. A key can still be visible to lookup while GET fails.
        # 导入失败后 Core 可能以 0 已算 token 重新调度：lookup 仍可能看到 key，但 GET
        # 会失败，直接返回 miss 避免重复失败。
        if request.request_id in self._failed_external_load_req_ids:
            return None
        # 查询长度：先预留末尾 lookahead token，再按传输模式决定对齐方式。
        num_prompt_tokens = len(request.prompt_token_ids)
        prompt_token_len = self._max_pool_prefix_tokens(num_prompt_tokens)
        # 存在不可缓存组（如私有压缩器状态）：只能整页恢复，长度向下对齐到传输粒度。
        if len(self.cacheable_group_ids) != len(self.original_block_size):
            # Private compressor state is rebuilt from a whole token page.
            token_len = self._floor_to_cache_transfer_granularity(min(prompt_token_len, max(num_prompt_tokens - 1, 0)))
        # partial hits 允许停在 hash 边界，直接用未对齐长度查询。
        elif self.enable_partial_hash_hits:
            token_len = prompt_token_len
        else:
            # 整页模式：丢弃部分块时向下对齐到整页，否则保留原长度交给 worker 裁尾。
            token_len = (
                self._floor_to_cache_transfer_granularity(prompt_token_len)
                if self._discard_partial_chunks
                else prompt_token_len
            )
        # 不足一页或本地已算超过查询长度时无需查询。
        if token_len < self.cache_transfer_granularity or num_computed_tokens >= token_len:
            return None
        # client 惰性创建；连接关闭后重建，避免 ZMQ 失效导致永久 miss。
        if self.client is None or self.client.closed:
            self.client = LookupKeyClient(self.vllm_config)
        # 查询时把本地已算 token 作为 hbm_hit_tokens 传入，让可达性判定把本地前缀并入。
        return self.client.lookup(
            token_len,
            request.block_hashes,
            self.kv_cache_group_ids,
            hbm_hit_tokens=num_computed_tokens,
        )
