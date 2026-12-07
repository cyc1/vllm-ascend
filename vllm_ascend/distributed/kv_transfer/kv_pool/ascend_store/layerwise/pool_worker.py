# =============================================================================
# 【源码阅读导读】Layerwise 池化 Worker
#
# 文件职责：
#   实现逐层注册、保存、加载：prepare_layerwise_step 准备本 step 任务，
#   save_kv_layer/wait_for_layer_load 推进层游标，管理共享 buffer 复用。
#
# 在整体链路中的位置：
#   AscendStoreConnector 在 use_layerwise=True 时创建本 worker。
#
# 阅读顺序 / 关键类：
#   1. _init_layerwise_config / _build_group_layer_builders；
#   2. prepare_layerwise_step；
#   3. save_kv_layer / _process_save_for_layer_batch；
#   4. wait_for_layer_load / wait_for_layer_reuse；
#   5. DSpark draft KV 的保存/恢复。
#
# 关键概念：
#   - layer cursor：当前处理到第几层；
#   - sync_save_event：保证源层写完后目标层才能复用；
#   - owner：KVPP/PCP 下只有 owner 负责该层。
#
# 注意：
#   - 层钩子必须与 attention 的写完成事件对齐，不能提前读半写数据。
# =============================================================================

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pcp_group,
    get_tp_group,
)
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
)

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    get_attention_load_gate,
    reset_attention_load_gate,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    get_backend_class,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    require_aligned_batch_results,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.session_tracker import (
    LayerwiseSessionTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import (
    DSparkPrefixCache,
    DSparkPrefixKeys,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KVTransferThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
    KVCacheStoreLayerSendingThread,
    KVCacheStoreLayerSendingThreadBase,
    LayerBatchBuilder,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LayerwiseCacheConfig,
    get_layerwise_kv_cache_specs,
    get_layerwise_reuse_layout,
    has_shared_kv_sources,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBlockRange,
    LayerLoadTask,
    LayerTransferTask,
    SharedBlockData,
    get_partial_block_index,
    masked_block_runs,
    sliding_window_pages,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import make_data_plane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    ReqMeta,
    block_hash_to_str,
    get_block_hashes,
    get_group_block_size,
    infer_dcp_mismatch_info,
    is_kv_save_role,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker

if TYPE_CHECKING:
    from .planes.block_key_offload import BlockKeySnapshot


class LayerwiseKVPoolWorker(BaseKVPoolWorker):
    # 构造 layerwise worker：并行、metadata、后端与事件由基类和下方分步初始化。
    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig | None = None,
    ) -> None:
        super().__init__(vllm_config, use_layerwise, kv_cache_config)
        # MultiConnector 组合场景注入：接收线程据此释放外部连接器占用的槽位。
        self.external_slot_release_waiter: Callable[[int], None] | None = None
        # 记录已成功开启 put 的 key，失败或撤销时用于回滚，避免泄漏远端对象。
        self._put_started_keys: set[str] = set()
        # 保护 _put_started_keys：send 线程与 worker 主线程都会增删。
        self._put_started_keys_lock = threading.Lock()
        # 串行化 get 会话的开启与关闭，避免与接收线程的清理交错。
        self._load_session_lock = threading.Lock()
        # 加载中止闸门：任一 rank 传输失败后置位，等待方尽快退出而不是空等。
        self._layer_load_aborted = threading.Event()
        # 按请求跟踪 get 会话引用计数，区分可重试释放与终态释放。
        self._layerwise_session_tracker = LayerwiseSessionTracker()
        # 本 step 的请求集合：终态释放时按请求批量结束会话。
        self._current_layerwise_request_ids: set[str] = set()
        # 本 step 的 last-chunk 请求：非 offload 路径只在它们完成时释放。
        self._current_layerwise_last_chunk_req_ids: set[str] = set()
        # (tag, req_id, group_id, start_block, end_block) -> runs, cleared per
        # step in process_layer_data(). masked_block_runs inputs are
        # layer-invariant, so only the first layer pays the O(blocks) scan.
        # 键含 tag 与起止：同一请求在 save/load、不同区间上的结果不能混用。
        self._masked_runs_cache: dict[tuple[str, str, int, int, int], list[tuple[int, int]]] = {}
        # DSpark 联合前缀键：仅在 configure 成功后非 None。
        self._dspark_prefix_keys: DSparkPrefixKeys | None = None
        # DSpark 前缀缓存伴生对象：target/draft 共用同一 store，独立于普通层池。
        self.dspark_prefix_cache: DSparkPrefixCache | None = None
        # 构建层/组映射、预取参数与事件容器。
        self._init_layerwise_config()

    def _init_kv_transfer_config(self, vllm_config, extra_config, use_layerwise, kv_cache_config) -> None:
        # 后端名缺省 mooncake，决定可用的数据面能力。
        backend_name = extra_config.get("backend", "mooncake").lower()
        # 按名字解析后端类；None 表示没有远端后端。
        self.layerwise_backend = get_backend_class(backend_name)
        # 数据面由后端声明：block_key 面向对象，gva 面向地址。
        self.layerwise_data_plane = (
            self.layerwise_backend.layerwise_data_plane if self.layerwise_backend is not None else None
        )
        # block_key：每个 block/rank 一个远端对象，层写入是对象内区间。
        self.use_block_key_layerwise = self.layerwise_data_plane == "block_key"
        # gva：先分配地址再按地址拷贝，层偏移体现在地址上。
        self.use_layerwise_transfer = self.layerwise_data_plane == "gva"
        # 文本模型若声明 kv_source_layer_ids，则多层共享同一份 KV。
        self.has_shared_kv = has_shared_kv_sources(vllm_config)
        # Limit early submission to eager forward with independent KV sources.
        # 提前尾层保存只在 eager forward 下安全：图捕获会重放 hook 调用。
        self._enable_early_tail_save = (
            use_layerwise
            and backend_name == "memcache"
            and not self.has_shared_kv
            and vllm_config.model_config.enforce_eager
        )
        # 本 step 已开启的 get key：get_finished 统一删租约，避免跨 step 悬挂。
        self._step_load_keys: set[str] = set()
        # Request ID -> cache group ID -> request block index -> private pool key.
        # layerwise offload 的私有快照键：请求→组→block→private key。
        self._snapshot_keys: dict[str, dict[int, dict[int, str]]] = {}
        # 快照所属 batch：换 batch 后旧快照不可复用。
        self._snapshot_batch_id: str | None = None
        # block_key 后端的同构快照，按对象键记录。
        self._block_key_snapshots: dict[str, dict[int, dict[int, BlockKeySnapshot]]] = {}
        # 基类完成并行/metadata/后端初始化；之后才能确定可缓存组。
        super()._init_kv_transfer_config(vllm_config, extra_config, use_layerwise, kv_cache_config)
        # block_key 且多组时走 hybrid 布局，每组独立统计 block。
        self.block_key_hybrid = self.use_block_key_layerwise and self.use_hybrid
        # DSpark draft 层：由前缀缓存伴生对象负责，不进入普通层池。
        self._dspark_draft_layer_names = set(getattr(kv_cache_config, "dspark_draft_layer_names", ()))
        # DFlash draft 层仅在 GVA 传输下延后到 finish_forward 处理。
        self.dflash_draft_layer_names = (
            frozenset(getattr(kv_cache_config, "dflash_draft_layer_names", ()))
            if self.use_layerwise_transfer
            else frozenset()
        )
        # 标记 speculator 是否已写出 draft KV，wait_for_save 据此补存。
        self._dflash_save_pending = False
        # 私有 KV 状态必须能按对象寻址，否则会与普通层地址混淆。
        if (
            self.backend_name != "memcache"
            and not self.use_block_key_layerwise
            and len(self.cacheable_group_ids) != len(self.original_block_size)
        ):
            raise ValueError("AscendStore private KV state requires Mooncake block-key or non-layerwise transfer")
        # 后端绑定的层键布局：必须与 scheduler 命中检查使用同一布局。
        self.layerwise_keys = (
            self.layerwise_backend.bind_layerwise_keys(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                model_name=self.model_name,
                use_hybrid=self.use_hybrid,
                grouped_block_size=self.grouped_block_size,
            )
            if self.layerwise_backend is not None and self.layerwise_data_plane is not None
            else None
        )
        # The plane routes the plane-specific parts of each transfer step; it
        # resolves worker helpers at call time, so post-init flag adjustments
        # in tests keep affecting it.
        # 注册数据面，后续 prepare_sessions/finish_sessions 都经它分发。
        self._data_plane = make_data_plane(self)

    def _compute_use_hybrid(self, vllm_config, kv_cache_groups) -> bool:
        # block_key 多组必须走 hybrid：层内需要按组统计 block 与布局。
        return super()._compute_use_hybrid(vllm_config, kv_cache_groups) or (
            self.use_block_key_layerwise and kv_cache_groups is not None and len(kv_cache_groups) > 1
        )

    def _get_num_local_layers(self) -> int:
        # block_key 下每层载荷按对象切分，层数跟随 key 层数；GVA+PP 用投影后的层数。
        if not self.use_block_key_layerwise and self.pp_size > 1:
            return self.layerwise_key_layers or self.num_layers
        return self.num_layers

    def _init_key_head_config(self, model_config) -> None:
        # 先让基类确定 head/tp 关系，再做 layerwise 的额外校验。
        super()._init_key_head_config(model_config)
        # layerwise 收发线程未实现 TP mismatch 的 strided 子键，直接拒绝。
        if self.tp_mismatch:
            raise ValueError(
                f"TP mismatch (local_tp={self.tp_size}, peer_tp={self.peer_tp_size}) "
                "is not supported with layerwise KV transfer (use_layerwise=True). "
                "The layerwise threads do not implement TP-mismatch handling."
            )
        # DCP 下 tp_rank 必须与 dcp_rank 对应，否则各 rank 的 shard 偏移会错位。
        if self.dcp_size > 1 and self.pcp_size == 1:
            expected_dcp_rank = self.tp_rank % self.dcp_size
            if expected_dcp_rank != self.dcp_rank:
                raise ValueError(
                    f"Layerwise DCP rank mapping mismatch: tp_rank={self.tp_rank}, "
                    f"dcp_size={self.dcp_size} maps to dcp_rank={expected_dcp_rank}, "
                    f"but the DCP group reports {self.dcp_rank}."
                )
        # Both PD sides must derive the same GVA shard layout.
        # PD 两侧必须用同一 dcp/pcp，才能推导出相同的 GVA 分片布局。
        if self.kv_role in ("kv_producer", "kv_consumer") and infer_dcp_mismatch_info(
            self.kv_role, self._extra_config, self.dcp_size, self.pcp_size
        ):
            peer_role = "prefill" if self.kv_role == "kv_consumer" else "decode"
            raise ValueError(
                f"Decode-context-parallel mismatch in PD-disaggregation "
                f"(local dcp_size={self.dcp_size}, local pcp_size={self.pcp_size}, "
                f"peer role={peer_role}) is not supported with layerwise KV "
                f"transfer. Both the producer and consumer must use the same "
                f"dcp_size/pcp_size so the layerwise GVA shard layout is consistent."
            )

    def _init_layerwise_config(self) -> None:
        # reuse layout 非空表示存在层间共享 buffer 的 offload 方案。
        reuse_layout = get_layerwise_reuse_layout(self.kv_cache_config)

        # Build mapping: physical_layer -> [(group_id, layer_idx_in_group), ...]
        # layer_idx_in_group is the index of the physical layer within the
        # group (not the index in layer_names). Multiple cache names at the
        # same physical layer are treated as entries of one layer.
        # physical_layer_to_group_layers：物理层→该层参与的组与组内序号。
        self.physical_layer_to_group_layers: dict[int, list[tuple[int, int]]] = {}
        # 全局层号→本 stage 连续局部层号，供 hook 游标与任务下标使用。
        self._global_to_local_layer: dict[int, int] = {}
        # 按组记录共享了 buffer 的层；load 时需要恢复而不是当作常驻。
        self._reused_layers_by_group: dict[int, set[int]] = {}
        # Mamba 等循环状态层：每个 TP rank 都要保存自己的状态分片。
        self._recurrent_layers: set[int] = set()
        # 先快照本 stage 层数，后续可能因布局空洞被修正。
        stage_num_layers = self.num_layers
        # DFlash draft 层名集合（GVA 模式才可能非空）。
        dflash_draft_names = set(getattr(self, "dflash_draft_layer_names", ()))
        # draft 层起点：target hook 停止推进后由此接管。
        self._dflash_draft_start_layer: int | None = None
        # Defaults for partial initialization (unit tests construct the worker
        # without the full _init_parallelism_info path).
        # 单测或部分初始化不经过完整并行推导，这里给安全缺省。
        if not hasattr(self, "layerwise_key_layers"):
            self.layerwise_key_layers = 0
            self.layerwise_key_layer_offset = 0

        # Layerwise pool-key layer addressing. Without pipeline parallel the
        # key space is the local layer range [0, num_layers) with offset 0
        # (identical to previous releases). With PP>1 each stage emits global
        # layer ids derived from its actual stage start, so producers and
        # consumers share one global layer key space regardless of which
        # stage computed the layer.
        # PP>1：键层数取本 stage 层数，偏移取本 stage 起始全局层号。
        if getattr(self, "pp_size", 1) > 1 and getattr(self, "total_layers", None) is not None:
            # producer/consumer 因此落在同一全局键空间，不关心谁算了哪层。
            self.layerwise_key_layers = self.num_layers
            self.layerwise_key_layer_offset = self.pp_layer_offset
            # 打印 stage 的全局层区间，便于核对 PP 切分。
            logger.info(
                "Layerwise PP key space: stage %d/%d writes global layers [%d, %d) (total %d).",
                self.pp_rank,
                self.pp_size,
                self.layerwise_key_layer_offset,
                self.layerwise_key_layer_offset + self.num_layers,
                self.total_layers,
            )
        # 无 PP：本地层号即全局层号，偏移为 0。
        else:
            self.layerwise_key_layers = self.num_layers
            self.layerwise_key_layer_offset = 0

        # 有 cache config 时，基于真实组/层布局修正映射。
        if self.kv_cache_config is not None:
            # DSpark draft 层名来自 kv_cache_config。
            draft_names = getattr(self, "_dspark_draft_layer_names", ())
            # 展开每组 spec 到逐层 spec，用于识别 Mamba 等特殊层。
            layer_specs = get_layerwise_kv_cache_specs(self.kv_cache_config)
            # target_specs 先排除 draft，后续再决定 draft 归属。
            target_specs = {name: spec for name, spec in layer_specs.items() if name not in draft_names}
            if draft_names and reuse_layout is None and getattr(self, "_dspark_prefix_keys", None) is None:
                # Draft KV stays in the pool and must be saved after the speculator writes it.
                # 这类 draft 层转交 DFlash 的延后保存路径，仍在普通池对象中。
                dflash_draft_names.update(draft_names)
                self._dspark_draft_layer_names = draft_names = set()
                target_specs = layer_specs
            # 收集去重后的物理层号，draft 层暂不计入 target 层集合。
            physical_layers = {
                self._extract_physical_layer_index(layer_name)
                for group_spec in self.kv_cache_config.kv_cache_groups
                for layer_name in group_spec.layer_names
                if layer_name not in draft_names
            }
            # PP 下上游 stage 的层会以镜像形式落到本 stage，需单独识别。
            incoming_mirrors = set()
            # 共享 KV 时，前序层的数据在本 stage 也需要被服务。
            if getattr(self, "has_shared_kv", False):
                # PP>1：小于本 stage 起点的层是上游镜像。
                if self.pp_size > 1 and self.pp_layer_end is not None:
                    # 本 stage 起点之前的层不参与本地 forward。
                    start = self.pp_layer_offset
                    # 小于本 stage 起点的层视为上游镜像，本 stage 不参与其 forward。
                    incoming_mirrors = {layer for layer in physical_layers if layer < start}
                    # 从执行集合剔除镜像层，避免重复分配与重复 hook。
                    physical_layers.difference_update(incoming_mirrors)
                    # 执行集合改为本 stage 的真实区间 [start, end)，层数随之为本地层数。
                    physical_layers.update(range(start, self.pp_layer_end))
                    self.num_layers = len(physical_layers)
                else:
                    # Execution layers include holes; group ordinals stay dense.
                    # 按完整 hidden layer 范围补齐，保证空洞也有编号且组序稠密。
                    physical_layers.update(range(getattr(self.hf_config, "num_hidden_layers", self.num_layers)))
                    # 层数取最大物理层号+1，而不是去重后的个数。
                    self.num_layers = max(physical_layers) + 1
            # 只有存在物理层时才建立映射。
            if physical_layers:
                # 排序后依次编号：全局物理层号→本 stage 连续局部层号。
                self._global_to_local_layer = {
                    global_layer: local_layer for local_layer, global_layer in enumerate(sorted(physical_layers))
                }
                # PP receive writes incoming mirrors before the first local forward.
                # Service their prefix transfers there without inventing a callback.
                # PP 接收镜像层在首次 forward 前写入，统一映射到局部层 0。
                self._global_to_local_layer.update(dict.fromkeys(incoming_mirrors, 0))
                # 只有逐层模式才需要识别循环状态层。
                if getattr(self, "use_layerwise", False) or self.use_layerwise_transfer:
                    # MambaSpec 层不是普通 KV，保存/恢复规则不同。
                    self._recurrent_layers = {
                        self._global_to_local_layer[self._extract_physical_layer_index(name)]
                        for name, spec in target_specs.items()
                        if isinstance(spec, MambaSpec)
                    }
                # 物理层数可能多于 num_layers（空洞/MTP/草稿层）。
                effective_num_layers = max(self.num_layers, len(physical_layers))
                # 以两者较大者为准，避免按层循环时漏掉尾部层。
                if effective_num_layers != self.num_layers:
                    # 层数变化时打印，便于定位布局不一致。
                    logger.info(
                        "KVPoolWorker: updated num_layers %d -> %d from cache group layout.",
                        self.num_layers,
                        effective_num_layers,
                    )
                    self.num_layers = effective_num_layers
                # Connector defers these DFlash/DSpark layers to finish_forward and wait_for_save.
                # 只保留同时出现在 target_specs 与延期保存名单中的层。
                self.dflash_draft_layer_names = frozenset(target_specs.keys() & dflash_draft_names)
                # 初始化 draft 层索引，并校验它们位于目标层之后。
                self._init_dflash_draft_layers(self.dflash_draft_layer_names)
        # 多组模型需要按组建立组内层序。
        if self.kv_cache_config is not None and self.num_kv_cache_groups > 1:
            # 逐组遍历，只处理可缓存组。
            for group_id, group_spec in enumerate(self.kv_cache_config.kv_cache_groups):
                # 不可缓存组不参与池化，直接跳过。
                if group_id not in self.cacheable_group_ids:
                    continue
                # 收集该组内参与池化的物理层（排除 draft）。
                physical_layers = set()
                for layer_name in group_spec.layer_names:
                    # draft 层由伴生对象或延后路径处理，不占用组序号。
                    if layer_name in draft_names:
                        continue
                    # 转成本地层号，保证与 hook 游标同一坐标系。
                    physical_layer = self._extract_physical_layer_index(layer_name)
                    physical_layers.add(self._global_to_local_layer[physical_layer])
                # 组内按本地层号排序后重新编号：局部层号→组内稠密序号。
                phys_to_layer_idx = {
                    physical_layer: layer_index for layer_index, physical_layer in enumerate(sorted(physical_layers))
                }

                # Add one entry per unique physical layer (no duplicates)
                # 每个物理层只登记一次，避免同层多 cache 名造成重复任务。
                for physical_layer, layer_idx_in_group in phys_to_layer_idx.items():
                    # setdefault 保留已有条目，允许同层被多个组引用。
                    existing = self.physical_layer_to_group_layers.setdefault(physical_layer, [])
                    # 条目包含组 id 与组内序号，二者共同定位一层载荷。
                    entry = (group_id, layer_idx_in_group)
                    # 去重：同一 (组, 序号) 不重复追加。
                    if entry not in existing:
                        existing.append(entry)

                # 逐层模式下打印组布局，核对组内层数与物理层数。
                if getattr(self, "use_layerwise", False) or self.use_layerwise_transfer:
                    logger.info(
                        "layerwise group %d: %d layer_names, %d unique physical layers",
                        group_id,
                        len(group_spec.layer_names),
                        len(phys_to_layer_idx),
                    )

        # load 任务：本层需要从池里取回的区间，由 process_layer_data 每 step 重建。
        self.layer_load_tasks: list[list[LayerTransferTask]] = [[] for _ in range(self.num_layers)]
        # save 任务：本层需要写回池的区间。
        self.layer_save_tasks: list[list[LayerTransferTask]] = [[] for _ in range(self.num_layers)]
        # load 完成事件在线程启动时创建；此处先置 None 以支持部分初始化。
        self.layer_load_finished_events: list[threading.Event] | None = None
        # save 完成事件：发送线程置位，复用门与 step 栅栏等待。
        self.layer_save_finished_events: list[threading.Event] | None = None

        # 层游标：下一个待提交预取的层，以及当前 forward 层。
        self.next_layer_to_submit = 0
        # 默认无层间复用；reuse layout 存在时再开启。
        self.layerwise_offload = False
        # prefetch_layer_map：层→它复用的源层，接收线程据此等待源层写完。
        self.prefetch_layer_map: dict[int, tuple[int, ...]] = {}
        # 有 reuse layout 时，把全局索引的布局映射到本 stage 局部索引。
        if reuse_layout is not None:
            self.prefetch_layer_map = self._remap_layout_to_stage_local(
                reuse_layout.prefetch_layer_map, self._global_to_local_layer
            )
            # 只要存在层复用就进入 offload 语义：buffer 可被后续层覆盖。
            self.layerwise_offload = reuse_layout.has_layer_reuse
            # 预取层数由布局给出，控制读窗口深度。
            self.num_prefetch_layers = reuse_layout.num_prefetch_layers
            # 逐组找出共享了 buffer 的局部层。
            for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups):
                # 组内被复用的 cache 名映射为局部层号集合。
                layers = {
                    self._global_to_local_layer[reuse_layout.cache_layer_indices[name]]
                    for name in group.layer_names
                    if name in reuse_layout.reused_cache_names
                }
                if layers:
                    # 记录该组复用层，load/save 据此决定是否需要恢复。
                    self._reused_layers_by_group[group_id] = layers
        # 无 reuse layout 但是 GVA：从额外配置解析预取参数。
        elif self.use_layerwise_transfer:
            # stage 层区间限定解析范围，PP 下不越界。
            stage_start = self.layerwise_key_layer_offset
            stage_layers = range(stage_start, stage_start + stage_num_layers)
            total_layers = getattr(self, "total_layers", None)
            base_layers = getattr(self.hf_config, "num_hidden_layers", stage_num_layers)
            # 解析出的预取层数用于读窗口。
            layerwise_settings = LayerwiseCacheConfig.parse(
                total_layers if isinstance(total_layers, int) else base_layers,
                self._extra_config,
                stage_layers=stage_layers,
            )
            self.num_prefetch_layers = layerwise_settings.num_prefetch_layers
        # 默认预取 2 层，是带宽与显存的常见折中。
        else:
            self.num_prefetch_layers = 2
            # 仅逐层模式读取用户的预取配置。
            if self.use_layerwise:
                # bool 是 int 子类，必须显式拒绝以免 True/False 被当成 1/0。
                prefetch_layers = self._extra_config.get("layerwise_prefetch_layers", 2)
                if isinstance(prefetch_layers, bool):
                    raise ValueError("layerwise_prefetch_layers must be a positive integer")
                # 把配置转成 int，失败统一报可读错误。
                try:
                    self.num_prefetch_layers = int(prefetch_layers)
                except (TypeError, ValueError) as exc:
                    raise ValueError("layerwise_prefetch_layers must be a positive integer") from exc
                # 预取层数必须为正，否则窗口不会前进。
                if self.num_prefetch_layers <= 0:
                    raise ValueError("layerwise_prefetch_layers must be a positive integer")
        # NPU 事件在线程启动时创建：记录源层写完的时点。
        self.sync_save_events: list[torch.npu.Event] | None = None

        # 打印关键配置，便于排查层数与组映射异常。
        logger.info(
            "layerwise config: num_layers=%d num_groups=%d physical_layer_to_group_layers_sample=%s",
            self.num_layers,
            self.num_kv_cache_groups,
            {k: v for k, v in list(self.physical_layer_to_group_layers.items())[:3]},
        )

    def _init_dflash_draft_layers(self, draft_names: frozenset[str]) -> None:
        # Only ordinary-pool layers participate; companion caches own the rest.
        # DSpark attention hooks and SWA caches name the same physical layer differently.
        # draft 层物理索引集合；hook 与 SWA cache 的命名差异在此统一。
        self.dflash_draft_layer_indices = frozenset(self._extract_physical_layer_index(name) for name in draft_names)
        # 转成本地层号，与游标/任务下标对齐。
        draft_layers = {self._global_to_local_layer[layer] for layer in self.dflash_draft_layer_indices}
        # 没有 draft 层时无需记录起点。
        if not draft_layers:
            return
        # draft 层必须位于 target 层之后。
        first_draft_layer = min(draft_layers)
        # 从起点到末尾必须连续，否则延后加载无法按区间推进。
        if draft_layers != set(range(first_draft_layer, self.num_layers)):
            # 不连续说明布局不符合预期，直接报错而不是静默跳过。
            raise ValueError("DFlash draft layers must follow target layers in the pool")
        # 记录起点，load_dflash_draft_kv 从这里接管。
        self._dflash_draft_start_layer = first_draft_layer

    # 全局布局→stage 局部布局：hook 与任务只使用局部层号。
    @staticmethod
    def _remap_layout_to_stage_local(
        prefetch_layer_map: dict[int, tuple[int, ...]],
        global_to_local: dict[int, int],
    ) -> dict[int, tuple[int, ...]]:
        """Translate a global-indexed reuse layout to stage-local indices."""
        return {
            global_to_local[layer]: tuple(global_to_local[source] for source in sources)
            for layer, sources in prefetch_layer_map.items()
        }

    def _build_group_layer_builders(self) -> list[LayerBatchBuilder]:
        # 每组一个 builder，负责把 block 选择翻译成地址/大小/GVA。
        builders = []
        # Sync layerwise_key_layers with the (possibly updated) num_layers.
        # When num_kv_cache_groups == 1 and extra layers (e.g. MTP or
        # spec-decode draft layers) are present, num_layers is updated in
        # register_kv_caches to include them; the key layer count must follow
        # or those extra layers are skipped during the save/load lifecycle. A
        # pool object owns a stage-local payload; hook counts stay local under PP.
        # block_key 全量、单组无 PP、GVA+PP 三种情况都要让键层数跟随当前层数。
        if (
            self.use_block_key_layerwise
            or (self.num_kv_cache_groups == 1 and getattr(self, "pp_size", 1) == 1)
            or (self.use_layerwise_transfer and getattr(self, "pp_size", 1) > 1)
        ):
            # 统一以 num_layers 为准，后续 builder 的层数也由此派生。
            self.layerwise_key_layers = self.num_layers
        # 逐组构造 builder。
        for group_id in range(self.num_kv_cache_groups):
            # 组层数缺失时退回全局层数，避免越界。
            group_num_layers = self.group_num_layers.get(group_id, self.num_layers)
            # block_key 用对象内各 cache 长度之和；GVA 用对齐后的分配大小。
            group_page_size = (
                sum(self.group_block_len[group_id])
                if self.use_block_key_layerwise
                else self._global_group_alloc_size(group_id)
            )
            # Byte offsets within each GVA object:
            #   PP: stages have distinct keys, so no PP byte offset is added.
            #   DCP (shard-major): ranks sharing head_or_tp_rank (put_step>1)
            #       hold different context shards of the same logical block
            #       and share ONE region; shard d's payload starts at d * shard_stride
            #       within [d * shard_stride, (d+1) * shard_stride), where the stride
            #       is the group byte total aligned up to the GVA hugepage
            #       size (unaligned strides yield misaligned GVA addresses).
            #       With put_step == 1 every rank owns a distinct region key
            #       and no shard separation is needed.
            # 默认对象内没有额外字节偏移。
            layer_byte_offset = 0
            # 取该组各 cache 的页内长度；为空说明布局未注册。
            gbl = self.group_block_len.get(group_id) or []
            # 只有 GVA 且组内有层时才需要计算偏移。
            if not self.use_block_key_layerwise and gbl and group_num_layers > 0:
                # DCP 且存在 head 复制时，多个 rank 共享同一 region。
                if self.dcp_size > 1 and self.put_step > 1:
                    # Derive shard origins from the same aligned allocation size.
                    # 分片步长由同一对齐分配大小推导，保证与分配一致。
                    shard_stride = group_page_size // self.dcp_size
                    # 本 rank 的 DCP shard 下标。
                    shard_idx = self.dcp_rank
                    # 把本分片起点累加进层字节偏移。
                    layer_byte_offset += shard_idx * shard_stride
            # builder 绑定该组的页大小、层数与字节偏移。
            builders.append(
                LayerBatchBuilder(
                    self.token_database,
                    group_page_size,
                    group_num_layers,
                    group_id=group_id,
                    layer_byte_offset=layer_byte_offset,
                )
            )
        return builders

    def configure_dspark_prefix_cache(self, keys: DSparkPrefixKeys) -> None:
        # 装配 DSpark 前缀键，并重置 draft 层归属。
        self._dspark_prefix_keys = keys
        self._dspark_draft_layer_names = set(getattr(self.kv_cache_config, "dspark_draft_layer_names", ()))
        # configure 只在有完整 layout 后调用，此时 cache config 必须存在。
        assert self.kv_cache_config is not None
        # Companion objects own draft-only groups; retain original group IDs
        # and the existing cacheability policy for the ordinary target pool.
        # 过滤掉所有层都属于 draft 的组，这些组归伴生对象所有。
        self.cacheable_group_ids = [
            group_id
            for group_id in self.cacheable_group_ids
            if any(
                name not in self._dspark_draft_layer_names
                for name in self.kv_cache_config.kv_cache_groups[group_id].layer_names
            )
        ]
        # A non-reuse initial plan may have included draft physical layers.
        # Reset the target hook extent before rebuilding its separate view.
        # 重新统计非 draft 层的物理层数，撤销初始计划中的 draft 层。
        self.num_layers = len(
            {
                self._extract_physical_layer_index(name)
                for group in self.kv_cache_config.kv_cache_groups
                for name in group.layer_names
                if name not in self._dspark_draft_layer_names
            }
        )
        # 用修正后的层集合重建映射与任务容器。
        self._init_layerwise_config()

    def shutdown(self) -> None:
        # 重复 shutdown 直接返回。
        if self._closed:
            return
        # 先停收发线程，避免关 store 时还有 in-flight 传输。
        threads = [thread for thread in (self.kv_send_thread, self.kv_recv_thread) if thread is not None]
        # 逐个 stop 再统一 join，防止线程间互相等待。
        for thread in threads:
            thread.stop()
        for thread in threads:
            if thread.is_alive():
                thread.join()
        # 关闭前归还本 step 仍持有的租约。
        try:
            # 只有存在 step 租约时才需要清理。
            if self._step_load_keys:
                # 批量删除租约；失败只记录，后端 TTL 会兜底回收。
                result = self.m_store.batch_remove_lease(list(self._step_load_keys))
                if result != 0:
                    logger.error("AscendStore shutdown lease cleanup returned %s", result)
                # 清空集合，避免后续重复删除。
                self._step_load_keys.clear()
        # 无论租约清理是否成功都要关闭 store。
        finally:
            self.m_store.close()
        # 标记已关闭，后续调用幂等返回。
        self._closed = True

    # 只允许逐层传输或 offload 模式接受外部槽位释放回调。
    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]) -> bool:
        """Accept the MultiConnector composite slot-release waiter.

        Only the layerwise transfer mode has receive threads waiting on an
        externally supplied slot-release callback, so the gate lives here
        (at the data-plane consumer) instead of at the connector proxy.
        """
        # 非 layerwise/offload 直接拒绝。
        if not (self.use_layerwise_transfer or self.layerwise_offload):
            # 不支持的模式返回 False，调用方自行降级。
            return False
        self.external_slot_release_waiter = waiter
        # The receive thread snapshots the waiter at construction; if it is
        # already running, hand the waiter over directly so a late
        # registration still takes effect.
        # 接收线程在构造时快照 waiter；若已在运行需直接补写。
        if isinstance(self.kv_recv_thread, KVCacheStoreLayerRecvingThread):
            self.kv_recv_thread.external_slot_release_waiter = waiter
        # 返回 True 表示已接受该回调。
        return True

    def _start_kv_transfer_threads(self) -> None:
        # GVA 需要后端完成初始化；block_key 只校验 layerwise 能力。
        if self.use_layerwise_transfer:
            self.m_store.ensure_initialized()
        # block_key 只需确认后端支持层区间写入。
        elif self.use_block_key_layerwise:
            self.m_store.validate_layerwise_support()
        # 层数变化时重建任务列表，旧列表长度可能不匹配。
        if len(self.layer_load_tasks) != self.num_layers:
            self.layer_load_tasks = [[] for _ in range(self.num_layers)]
            self.layer_save_tasks = [[] for _ in range(self.num_layers)]
        # 线程只启动一次；重复调用直接返回。
        if self._transfer_threads_started:
            return
        # 每层 load 完成事件：接收线程置位，wait_for_layer_load 等待。
        self.layer_load_finished_events = [threading.Event() for i in range(self.num_layers)]
        # 每层 save 完成事件：发送线程置位，复用门与 step 栅栏等待。
        self.layer_save_finished_events = [threading.Event() for i in range(self.num_layers)]
        # 每层设备事件：attention 写完后 record，复用读之前 synchronize。
        self.sync_save_events = [torch.npu.Event() for i in range(self.num_layers)]
        # 只有具备写角色的 rank 才启动发送线程。
        can_save = is_kv_save_role(self.kv_role, self.save_decode_cache)
        # block_key/GVA 且有写权限时才需要 sender。
        if (self.use_block_key_layerwise or self.use_layerwise_transfer) and can_save:
            # ready 事件确保 sender 完成队列初始化后再继续。
            ready_event_sending = threading.Event()
            # sender 持有 store、token 布局、并行信息与层完成事件。
            self.kv_send_thread = KVCacheStoreLayerSendingThread(
                self.m_store,
                self.token_database,
                self.block_size,
                self.tp_rank,
                self.dcp_size,
                self.page_size_bytes,
                ready_event_sending,
                self.num_layers,
                self.layer_save_finished_events,
                self.sync_save_events,
                group_builders=self._build_group_layer_builders(),
                put_started_keys=self._put_started_keys,
                put_started_keys_lock=self._put_started_keys_lock,
                session_tracker=self._layerwise_session_tracker if self.use_block_key_layerwise else None,
                raise_on_transfer_failure=self.layerwise_offload,
                invalid_block_ids=self._invalid_block_ids,
                invalid_block_ids_lock=self._invalid_block_ids_lock,
            )
            self.kv_send_thread.start()
            # 等 sender 就绪，保证后续 add_request 不会丢。
            ready_event_sending.wait()
        # 接收线程使用独立的 ready 事件。
        ready_event = threading.Event()
        # recv 线程负责逐层 get 与复用门等待。
        self.kv_recv_thread = KVCacheStoreLayerRecvingThread(
            self.m_store,
            self.token_database,
            self.block_size,
            self.tp_rank,
            self.dcp_size,
            self.page_size_bytes,
            ready_event,
            self.layer_load_finished_events,
            self.layer_save_finished_events,
            self.sync_save_events,
            self.num_layers,
            group_builders=self._build_group_layer_builders(),
            external_slot_release_waiter=self.external_slot_release_waiter,
            save_failure_checker=(self.kv_send_thread.raise_if_failed if self.kv_send_thread is not None else None),
            invalid_block_ids=self._invalid_block_ids,
            invalid_block_ids_lock=self._invalid_block_ids_lock,
            load_abort_event=self._layer_load_aborted,
            load_session_lock=self._load_session_lock,
        )
        # 把保存熔断状态传播给 recv。
        self.kv_recv_thread.save_disabled = self._save_disabled
        # sender 同样继承熔断状态。
        if self.kv_send_thread is not None:
            self.kv_send_thread.save_disabled = self._save_disabled
        # 启动 recv 并等待其就绪。
        self.kv_recv_thread.start()
        ready_event.wait()
        # 标记线程已启动，后续调用不再重复创建。
        self._transfer_threads_started = True

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        # RecoverSSM 场景先把 cache 视图替换成自己的。
        if self.use_recoverssm:
            kv_caches = self._recoverssm_store_caches(kv_caches)
        # DSpark draft 层单独注册，避免混入普通层池统计。
        draft_names = set(getattr(self, "_dspark_draft_layer_names", ()))
        # 把 draft cache 从总集合中拆出。
        draft_caches = {name: cache for name, cache in kv_caches.items() if name in draft_names}
        # 无 draft 时全部按 target 处理。
        target_caches = (
            {name: cache for name, cache in kv_caches.items() if name not in draft_names} if draft_names else kv_caches
        )
        # block 数量以 target cache 为准，draft 由伴生对象管理。
        self._set_num_blocks(target_caches)
        # 为 draft 建立前缀缓存伴生对象（仅最后一个 PP stage）。
        self._register_dspark_prefix_cache(draft_caches)
        # 只有伴生对象存在时才把 draft cache 作为 auxiliary 传入。
        auxiliary_caches = draft_caches if getattr(self, "dspark_prefix_cache", None) is not None else None
        # 基类完成地址/stride/组元数据注册，并启动传输线程。
        self._register_kv_caches(target_caches, auxiliary_caches, draft_names)

    def _register_dspark_prefix_cache(self, draft_caches: dict[str, torch.Tensor]) -> None:
        # 前缀键存在且是最后一个 PP stage 才需要伴生对象。
        prefix_keys: DSparkPrefixKeys | None = getattr(self, "_dspark_prefix_keys", None)
        if prefix_keys is not None and self.pp_rank == self.pp_size - 1:
            # 伴生对象复用 worker 的 store 与批量拷贝回调。
            self.dspark_prefix_cache = DSparkPrefixCache(
                prefix_keys,
                self.m_store,
                self.tp_rank,
                self.block_size,
                self.hash_block_size,
                self._copy_dspark_prefix,
            )
            # 建立 draft 层名→组 id 的映射。
            assert self.kv_cache_config is not None
            # 遍历所有组，只挑 draft 层。
            layer_group_ids = {
                name: group_id
                for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups)
                for name in group.layer_names
                if name in self._dspark_draft_layer_names
            }
            # 注册 draft cache 的组、block 大小与数量。
            self.dspark_prefix_cache.register(draft_caches, layer_group_ids, self.original_block_size, self.num_blocks)

    # 复用接收线程的批量拷贝，保证方向与后端语义一致。
    def _copy_dspark_prefix(self, gvas: Any, addrs: Any, sizes: Any, direction: int) -> int:
        # 断言 recv 线程是 KVTransferThread，才能调用 _batch_copy。
        assert isinstance(self.kv_recv_thread, KVTransferThread)
        # 直接转发 gvas/addrs/sizes/direction。
        return self.kv_recv_thread._batch_copy(gvas, addrs, sizes, direction)

    # layerwise 的准备已在 bind metadata 时完成。
    def start_load_kv(self, metadata: AscendConnectorMetadata) -> None:
        # wait_for_layer_load submits loads from tasks prepared at bind.
        # A deferred call must not reset state between target and MTP.
        # 保持空实现，避免破坏 target 与 MTP 之间已推进的层游标。
        return

    # 完成或抢占请求的私有快照不再需要，及时释放内存。
    def get_finished(self, finished_req_ids: set[str], meta: AscendConnectorMetadata) -> tuple[set[str], set[str]]:
        # 只有存在快照状态时才遍历。
        if self._snapshot_keys or self._block_key_snapshots:
            # 同时处理正常完成与被抢占的请求。
            for req_id in finished_req_ids | meta.preempted_req_ids:
                # 删除请求级私有键映射。
                self._snapshot_keys.pop(req_id, None)
                # 删除 block_key 后端的快照。
                self._block_key_snapshots.pop(req_id, None)
        # 本 step 的 get 租约在 step 结束时统一释放。
        if self._step_load_keys:
            # 先排空接收线程，确保没有读还在使用这些 key。
            if self.kv_recv_thread is not None:
                self._drain_attention_transfers(full=True)
            # 取出并清空本 step 的 key 集合，避免重复删除。
            keys, self._step_load_keys = list(self._step_load_keys), set()
            # 批量删除租约；失败只告警，TTL 会回收。
            result = self.m_store.batch_remove_lease(keys)
            if result != 0:
                logger.error("AscendStore lease cleanup returned %s; backend TTL will reclaim leases", result)
        # block_key 需要释放请求终态的 get 会话。
        if self.use_block_key_layerwise:
            # 释放完成/抢占请求的终态 get 会话，避免租约悬挂。
            self._release_layerwise_requests_terminal(finished_req_ids | meta.preempted_req_ids)
        # 交给基类汇总 done/failed 集合并清理请求状态。
        return super().get_finished(finished_req_ids, meta)

    # 逐层键展开后的结果与 token 区间一一对应。
    def _build_lookup_keys(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        group_id: int,
    ) -> tuple[list[str], list[int], list[int]]:
        # 键、起点、终点三段结果分别收集，保持同一顺序。
        keys: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        # 按组遍历 token 数据库给出的 (start, end, pool_key)。
        for start, end, pool_key in self.token_database.process_tokens(
            token_len, block_hashes, kv_cache_group_id=group_id
        ):
            # 把请求级 pool key 拆成逐层 key。
            keys.extend(
                item.to_string()
                for item in pool_key.split_layers(
                    getattr(self, "layerwise_key_layers", 0) or self.num_layers,
                    getattr(self, "layerwise_key_layer_offset", 0),
                )
            )
            # 记录该段的 block 起止，供调用方建立任务。
            starts.append(start)
            ends.append(end)
        # 返回键、起点、终点三个并列结果。
        return keys, starts, ends

    # 每个 step 在 bind metadata 时调用：重建任务并重置游标。
    def prepare_layerwise_step(self, metadata: AscendConnectorMetadata) -> None:
        """Prepare per-step hook state when the runner binds metadata."""
        # 只有逐层模式才允许调用。
        assert self.use_layerwise
        # 先等上一步 save 完成，否则本步会复用尚未写完的 buffer。
        self.wait_for_previous_save()
        # 为每个请求计算可达的 save mask（前缀/滑窗/循环状态）。
        try:
            store_masks = [self._compute_reachable_store_masks(request) for request in metadata.requests]
        finally:
            # Every rank must reach the publication barrier even when local
            # mask preparation fails.
            # 只有 offload 才需要额外的集合通信对齐 mask 视图。
            if self.layerwise_offload:
                # TP 组内先对齐，避免部分 rank 提前进入下一步。
                if self.tp_size > 1:
                    get_tp_group().barrier()
                # PCP 组同样对齐。
                if self.pcp_size > 1:
                    get_pcp_group().barrier()
        # 层游标归零：本 step 从第 0 层重新开始。
        self.current_layer = 0
        # 清除 draft 延后保存标记。
        self._dflash_save_pending = False
        # 清空本 step 的 retriever 列表。
        self.layerwise_retrievers: list[Any] = []
        # 预取提交游标归零。
        self.next_layer_to_submit = 0
        # 重置 attention load gate，避免上一步的 gate 影响本步。
        reset_attention_load_gate()
        # KVPP 会跨 step 观察完成事件，必须在 bind 时清空。
        if self.use_kvpp:
            # 没有事件容器说明线程未启动，KVPP 下不应发生。
            assert self.layer_load_finished_events is not None
            # 逐层清除 load 完成事件。
            for event in self.layer_load_finished_events:
                event.clear()
        # 清除保存熔断，允许本 step 重新尝试。
        self._save_disabled.clear()
        # 接收线程存在时重新允许 load。
        if self.kv_recv_thread is not None:
            self.kv_recv_thread.load_disabled.clear()
        # 记录本 batch id，私有快照按 batch 隔离。
        self._snapshot_batch_id = metadata.snapshot_batch_id
        # 按请求生成 save/load 任务并构建共享数据。
        self.process_layer_data(metadata.requests, store_masks=store_masks)

    # 每个 (pcp, dcp, head_or_tp) 组只让一个 rank 保存与分配。
    def _is_layerwise_save_leader(self) -> bool:
        """Exactly one rank per (pcp, dcp, head_or_tp) group saves/allocates.

        Without DCP the plain ``tp_rank % put_step == 0`` dedup is correct
        because all TP ranks hold identical KV. With DCP the context is
        sharded: ranks sharing (dcp_rank, head_or_tp_rank) hold the same
        shard, while the put_step groups span DIFFERENT shards -- the plain
        dedup would drop every non-zero DCP shard from the pool. The leader
        is the smallest tp_rank inside the rank's own (dcp, head) group.
        """
        # 无 DCP：所有 TP rank 的 KV 相同，按 put_step 取模去重即可。
        if self.dcp_size <= 1:
            # put_step 内的 rank 持有同一份 head 数据，只留一个写者。
            return self.tp_rank % self.put_step == 0
        # DCP：head 组内还按 dcp_rank 切成不同上下文分片。
        head = self.tp_rank // self.put_step
        # 找出本 rank 所属 head 组中与自己同 dcp_rank 的 peers。
        peers = [
            t for t in range(head * self.put_step, (head + 1) * self.put_step) if t % self.dcp_size == self.dcp_rank
        ]
        # 找不到 peers 说明布局异常，保守地允许保存。
        if not peers:
            return True
        # 取同分片中的最小 tp_rank 作为写者，保证唯一。
        return self.tp_rank == min(peers)

    def _is_layerwise_save_owner(self, group_id: int = 0) -> bool:
        # 没有写角色时任何组都不保存。
        if not is_kv_save_role(self.kv_role, self.save_decode_cache):
            return False

        # KVPP owners persist disjoint layer shards; every owner saves.
        # KVPP 的 owner 各自持久化不重叠的层分片，必须都写。
        if getattr(self, "use_kvpp", False):
            return True

        # Each rank must save its own Mamba state shard.
        # Mamba 状态按 rank 分片，每个 rank 都要保存自己的部分。
        if group_id in self.sharded_mamba_group_ids:
            return True

        # Deduplicate PCP replicas only when DCP does not shard their KV.
        # DCP 已切分 KV 时，PCP 副本才是重复数据，非 0 pcp_rank 不写。
        if self.dcp_size == 1 and self.pcp_rank != 0:
            return False

        # 普通层由 leader 保存；align 组需要每个 rank 写自己的对齐状态。
        return self._is_layerwise_save_leader() or self.group_uses_align_state[group_id]

    def _groups_for_layerwise_transfer(self, local_layer: int) -> list[tuple[int, int]]:
        # block_key 下组内层序与物理层号是两套坐标。
        if self.use_block_key_layerwise:
            # The map and buffer builders both use stage-local physical layer
            # indices. A group's dense layer index is a third, distinct axis.
            # 单组且非 KVPP：局部层号就是组内序号。
            if self.num_kv_cache_groups == 1 and not getattr(self, "use_kvpp", False):
                return [(0, local_layer)]
            # 否则查物理层→(组, 组内序号) 的映射。
            groups = self.physical_layer_to_group_layers.get(local_layer)
            # 映射缺失通常意味着该层由伴生对象或其他 stage 负责。
            if groups is None:
                # KVPP/共享 KV 允许缺层；普通模式缺层是布局错误。
                if getattr(self, "use_kvpp", False) or getattr(self, "has_shared_kv", False):
                    return []
                # 缺层时报错，避免静默少传一层。
                raise RuntimeError(f"Mooncake layerwise: no KV cache group for local layer {local_layer}")
            # 只保留可缓存组，非缓存组不产生任务。
            return [(group_id, layer_idx) for group_id, layer_idx in groups if group_id in self.cacheable_group_ids]
        # GVA groups use stage-local indices too; PP offsets apply to pool keys and remote addresses.
        # KVPP/共享 KV 下允许某些局部层没有注册组。
        skip_unregistered = getattr(self, "use_kvpp", False) or getattr(self, "has_shared_kv", False)
        # 查不到时普通模式退回单组层号，特殊模式返回空。
        return self.physical_layer_to_group_layers.get(local_layer, [] if skip_unregistered else [(0, local_layer)])

    def _masked_block_runs_cached(
        self,
        tag: str,
        request: ReqMeta,
        group_id: int,
        start_block: int,
        end_block: int,
        mask: Sequence[bool] | None,
    ) -> list[tuple[int, int]]:
        # masked_block_runs is O(end_block - start_block); the layer loop
        # calls it with identical (mask, range) for every layer, so memoize
        # per step. start_block/end_block stay in the key: the load path
        # varies them across independent layers.
        # 构造 step 级缓存键：tag 区分类别，区间保证不同层不会误共享。
        key = (tag, request.req_id, group_id, start_block, end_block)
        # 先查缓存，命中则直接复用上一次的扫描结果。
        runs = self._masked_runs_cache.get(key)
        if runs is None:
            # 未命中才做 O(区间) 扫描，并写回本 step 的缓存。
            runs = masked_block_runs(mask, start_block, end_block)
            self._masked_runs_cache[key] = runs
        return runs

    # 完整键必须与 scheduler 命中检查使用同一后端布局。
    def _make_layerwise_full_key(self, group_id: int, block_hash_hex: str) -> str:
        """Use the backend-bound layout shared with scheduler hit checks."""
        # 没有键布局说明后端未绑定，调用即错误。
        assert self.layerwise_keys is not None
        # 参数顺序由后端定义：组、hash、head/tp、pp、pcp、dcp。
        return self.layerwise_keys.make_full_key(
            group_id,
            block_hash_hex,
            self.metadata[group_id].head_or_tp_rank,
            self.pp_rank,
            self.pcp_rank,
            self.dcp_rank,
        )

    # 部分键额外包含请求 id 与结束 token，保证请求私有。
    def _make_layerwise_partial_key(
        self,
        request: ReqMeta,
        group_id: int,
        block_index: int,
        end_token: int,
    ) -> str:
        """Use the backend-bound layout shared with full-key construction."""
        assert self.layerwise_keys is not None
        return self.layerwise_keys.make_partial_key(
            self.model_name,
            request.req_id,
            group_id,
            block_index,
            end_token,
            self.metadata[group_id].head_or_tp_rank,
            self.pp_rank,
            self.pcp_rank,
            self.dcp_rank,
        )

    # 只有存在复用层的组才可能需要从快照恢复。
    def _get_layerwise_load_snapshot(
        self,
        request: ReqMeta,
        group_id: int,
        num_computed_tokens: int,
        block_hashes: Sequence[BlockHash],
    ) -> tuple[int, Callable[[int], tuple[str, bool] | None]] | None:
        # 非复用组直接保持常驻，无需额外加载。
        if group_id not in self._reused_layers_by_group:
            # Resident pages remain available for the running request.
            return None

        # 已计算的完整 block 数。
        full_blocks = num_computed_tokens // self.grouped_block_size[group_id]
        # 取出该请求在该组的私有快照映射。
        snapshot = self._snapshot_keys.get(request.req_id, {}).get(group_id, {})

        # 返回池键以及它是否是公共键。
        def get_saved_key(block_idx: int) -> tuple[str, bool] | None:
            """Return the pool key and whether it is public."""
            # 落在 hash 边界内的 block 用公共 full key。
            if block_idx < full_blocks and block_idx < len(block_hashes):
                block_hash = block_hash_to_str(block_hashes[block_idx])
                # 公共键可被其他请求命中，因此标记 public=True。
                return self._make_layerwise_full_key(group_id, block_hash), True
            # 超出 hash 边界的尾部 block 只能查私有快照。
            private_key = snapshot.get(block_idx)
            if private_key is not None:
                # 私有键不可公共命中，标记 public=False。
                return private_key, False
            # 两者都没有说明保存缺失，记录错误并返回 None。
            logger.error("No saved KV page for request %s group %d block %d", request.req_id, group_id, block_idx)
            return None

        return full_blocks, get_saved_key

    # 批量探测池中缺失的 key；失败时按缺失处理。
    def _probe_pool_missing_keys(self, keys: list[str], exists, error_context: str) -> list[str]:
        """Batched existence probe returning the keys not yet in the pool.

        Shared by both layerwise data planes. Failing open (treat as missing)
        is intentional: an unreadable pool costs hits or transfer bandwidth,
        while a bogus skip would cost the blocks themselves. Keys are returned
        in input order, duplicates preserved; callers deduplicate when the
        probe pattern, not the key list, must stay minimal.
        """
        # 空输入直接返回，避免无意义的 RPC。
        if not keys:
            return []
        # 调用批量 exists 得到与 keys 对齐的状态列表。
        try:
            states = exists(keys)
            # 长度不一致说明后端违约，不能错位解释结果。
            if len(states) != len(keys):
                raise RuntimeError(
                    f"{error_context} existence check returned unexpected number of states: "
                    f"expected={len(keys)}, actual={len(states)}"
                )
            # state!=1 视为缺失；保持输入顺序与重复项。
            return [key for key, state in zip(keys, states, strict=True) if int(state) != 1]
        # 探测异常时保守地认为全部缺失。
        except Exception as exc:
            logger.error(
                "%s existence check failed keys=%d error=%s; treating all as missing", error_context, len(keys), exc
            )
            return keys

    # 丢弃池中已可读的 key，避免重复开启写会话。
    def _filter_pool_existing_keys(self, keys: list[str]) -> list[str]:
        """Drop keys whose block is already readable in the pool.

        A block-key backend may reject overwriting a committed object: the put
        session start fails for that key and a following range write can make
        the readable object unusable. The layerwise save path must therefore
        never open a session over a key that is already complete.

        This mirrors ``KVCacheStoreSendingThread._get_missing_indices``, which
        is what keeps the non-layerwise path immune to both repeat requests
        sharing a prefix and concurrent prefill ranks writing the same keys.

        Returns the subset of ``keys`` that is safe to start a session for.
        Failing open (treat as missing) is intentional: an unreadable pool costs
        hits, while a bogus skip would cost the blocks themselves.
        """
        # 空输入直接返回。
        if not keys:
            return []
        # 后端若声明 put 前必须 exists，才做过滤。
        if not getattr(self.m_store, "requires_exists_before_put", True):
            # 不支持该约束时原样返回。
            return keys
        # exists 不可用时再退回 batch_is_exist。
        exists = getattr(self.m_store, "exists", None)
        if not callable(exists):
            exists = getattr(self.m_store, "batch_is_exist", None)
        # 两者都不可用时无法判断，保持原样。
        if not callable(exists):
            return keys
        # 批量探测缺失 key，失败时按缺失处理。
        return self._probe_pool_missing_keys(keys, exists, "Block-key pool")

    # 批量开启 put 会话；结果必须与 keys 严格对齐。
    def _start_layerwise_put_keys(self, keys: list[str], object_size: int) -> list[int]:
        if not keys:
            return []
        # 对齐校验防止后端少返回或乱序导致 key 与结果错配。
        return require_aligned_batch_results(
            "batch_put_start", keys, self.m_store.batch_put_start(keys, [object_size] * len(keys))
        )

    # 批量开启 get 会话，同样要求结果对齐。
    def _start_layerwise_get_keys(self, keys: list[str]) -> list[int]:
        if not keys:
            return []
        # 对齐校验是租约正确释放的前提。
        return require_aligned_batch_results("batch_get_start", keys, self.m_store.batch_get_start(keys))

    # 对象大小取第 0 组的块页总长；缺失时用单页大小。
    def _layerwise_object_size_bytes(self) -> int:
        # block_len 为空说明布局未注册，退回 page_size_bytes。
        group_block_len = getattr(self, "group_block_len", {}).get(0, [])
        object_size = sum(group_block_len) if group_block_len else self.page_size_bytes
        # 非正大小无法分配，直接报错。
        if object_size <= 0:
            raise RuntimeError(f"Layerwise object size must be positive, got {object_size}")
        return object_size

    # 撤销已开启但未完成的 put，避免泄漏远端对象。
    def _queue_layerwise_revoke_keys(self, keys: list[str]) -> None:
        if not keys:
            return
        # 交给发送线程按提交顺序撤销，防止与 in-flight 写竞争。
        try:
            assert isinstance(self.kv_send_thread, KVCacheStoreLayerSendingThread)
            self.kv_send_thread.add_revoke_request(keys)
        # 撤销失败时至少清掉本地记录，允许后续重试。
        except Exception as exc:
            logger.error("Failed to queue layerwise revoke keys=%s error=%s", keys, exc)
            # 加锁更新已开启 key 集合。
            with self._put_started_keys_lock:
                self._put_started_keys.difference_update(keys)

    # 结束本 step 的 get 会话（释放租约）。
    def _end_layerwise_load_keys(self, keys: list[str]) -> None:
        if not keys:
            return
        # 去重：同一 key 可能被多个请求或层引用。
        keys = list(dict.fromkeys(keys))
        try:
            # batch_get_end 失败只记录，租约仍由 TTL 兜底。
            result = self.m_store.batch_get_end(keys)
            if result != 0:
                logger.error("Layerwise batch_get_end failed keys=%s result=%s", keys, result)
        # 异常同样只记录，不能阻断 step 收尾。
        except Exception as exc:
            logger.error("Layerwise batch_get_end raised keys=%s error=%s", keys, exc)

    # 可重试释放：请求可能还有后续 chunk 继续使用这些会话。
    def _release_layerwise_requests_for_retry(self, req_ids: set[str]) -> None:
        # 与接收线程的会话操作串行化。
        with self._load_session_lock:
            # 由 tracker 算出可安全结束的 key 再统一 batch_get_end。
            self._end_layerwise_load_keys(self._layerwise_session_tracker.release_for_retry(req_ids))

    # 终态释放：请求结束或抢占，会话不再复用。
    def _release_layerwise_requests_terminal(self, req_ids: set[str]) -> None:
        with self._load_session_lock:
            self._end_layerwise_load_keys(self._layerwise_session_tracker.release_terminal(req_ids))

    # 开启失败的 key 按请求回滚，避免引用计数泄漏。
    def _release_failed_layerwise_get_attempts(self, request_ids_by_key: dict[str, set[str]]) -> None:
        # 同样在会话锁内完成释放。
        with self._load_session_lock:
            keys = self._layerwise_session_tracker.release_failed_get_attempts(request_ids_by_key)
            self._end_layerwise_load_keys(keys)

    # 批量开启本 step 的 get 会话；空列表直接返回。
    def _open_layerwise_get_sessions(self, request_key_slots: list[tuple[ReqMeta, str, int, int | None]]) -> None:
        if not request_key_slots:
            return
        # 去重后的 key 列表，保持首次出现顺序。
        keys = list(dict.fromkeys(key for _, key, _, _ in request_key_slots))
        # 记录每个 key 被哪些请求引用，供引用计数使用。
        request_ids_by_key: dict[str, set[str]] = {}
        # 逐槽位收集请求 id。
        for request, key, _, _ in request_key_slots:
            request_ids_by_key.setdefault(key, set()).add(request.req_id)
        # 批量开启；异常时整批失败。
        try:
            results = self._start_layerwise_get_keys(keys)
        # 失败时回滚已记录的重试尝试。
        except Exception as exc:
            logger.error("Layerwise batch_get_start failed keys=%s error=%s", keys, exc)
            # 先按请求回滚已记录的 get 尝试，避免引用计数泄漏。
            self._release_failed_layerwise_get_attempts(request_ids_by_key)
            # 把失败的 block 标记为无效，scheduler 不会复用。
            self._record_invalid_blocks_ids([block_id for _, _, block_id, _ in request_key_slots])
            # 逐个清空请求上的 key 槽位，后续不再尝试加载这些块。
            for request, _, _, slot in request_key_slots:
                if slot is None:
                    # slot 为 None：清空尾部 partial 的 last key。
                    request.load_last_block_key = None
                else:
                    # 否则清空普通 block 的对应槽位。
                    request.load_block_keys[slot] = None
            return

        # 建立 key→结果的映射。
        results_by_key = dict(zip(keys, results, strict=True))
        # 逐 key 记录成功或失败，供后续重试/终态释放。
        for key, result in results_by_key.items():
            self._layerwise_session_tracker.record_get_result(key, request_ids_by_key[key], succeeded=result == 0)
        # 按请求对象聚合本次可加载的 key。
        request_load_keys: dict[int, list[str]] = {}
        # seen 用于同一请求内去重。
        request_seen_keys: dict[int, set[str]] = {}
        # 用对象 id 做键，避免不同请求 req_id 相同时混淆。
        requests_by_id: dict[int, ReqMeta] = {}
        # 逐槽位处理结果。
        for request, key, block_id, slot in request_key_slots:
            # 用对象 id 作为聚合键，避免 req_id 相同时混淆不同请求。
            request_identity = id(request)
            # 记录请求对象，最后统一回写 load_keys。
            requests_by_id[request_identity] = request
            # 初始化该请求的 key 列表（幂等）。
            request_load_keys.setdefault(request_identity, [])
            # 初始化同一请求内的去重集合。
            request_seen_keys.setdefault(request_identity, set())
            # 结果为 0 表示 get 会话开启成功。
            if results_by_key[key] == 0:
                # 同一 key 在一个请求内只加入一次。
                if key not in request_seen_keys[request_identity]:
                    # 加入该请求的可加载 key 列表。
                    request_load_keys[request_identity].append(key)
                    # 标记该 key 已加入，避免重复传输。
                    request_seen_keys[request_identity].add(key)
                continue
            # 失败：标记该 block 无效。
            self._record_invalid_blocks_ids([block_id])
            # 尾部 partial 失败时清空 last key。
            if slot is None:
                request.load_last_block_key = None
            # 普通 block 失败时清空对应槽位。
            else:
                request.load_block_keys[slot] = None
        # 把聚合结果写回请求，传输线程据此构造地址。
        for request_identity, request in requests_by_id.items():
            # load_keys 是该请求本 step 真正可读的键。
            request.load_keys = request_load_keys[request_identity]

    # 把本层、本组要保存的区间翻译成 LayerTransferTask。
    def _process_save_for_layer_batch(
        self,
        requests: list[ReqMeta],
        layer_id: int,
        group_id: int = 0,
        layer_idx_in_group: int = 0,
    ) -> None:
        # MLA replicas share a writer; recurrent state is saved by every TP rank.
        # 非 owner 不保存：MLA 副本共用写者，Mamba 由各 rank 自写。
        if not self._is_layerwise_save_owner(group_id):
            return
        # 该组的 block 大小（可能被 DCP 缩放）。
        block_size = get_group_block_size(self.grouped_block_size, group_id)
        # 收集本层本组的请求级 block 区间。
        request_block_ranges = []
        # 无法保存的请求（如分配失败）直接跳过。
        for request in requests:
            if request.can_save is None or not request.can_save:
                continue
            # block-key offload：block 与 key 已在会话准备阶段确定。
            if self.use_block_key_layerwise and self.layerwise_offload:
                # 起点来自 save_key 的 block 偏移。
                start = request.save_key_block_offset
                # 终点由 key 数量决定。
                end = start + len(request.save_block_keys)
                # 尾部 partial 单独成块。
                tail = request.partial_block_index if request.save_last_block_key else None
                # 即使没有完整 block，只要有 partial 也要建任务。
                if end > start or tail is not None:
                    # 把 key 区间交给任务，不再重新计算 hash。
                    request_block_ranges.append(LayerBlockRange(request, start, end, tail))
                continue
            # 普通路径：起点由 save_start_token 换算成 block。
            save_start_block = request.save_start_token // block_size
            # 取该组按 hash 粒度切分的 block hash。
            group_block_hashes = get_block_hashes(
                request.block_hashes,
                block_size,
                self.hash_block_size,
            )
            # 计算尾部尚未对齐的 partial block 下标。
            partial_block_index = get_partial_block_index(
                request.target_token_len,
                block_size,
                len(group_block_hashes),
                self.layerwise_offload,
            )
            # 计算完整 block 的排他终点。
            save_end_block = self._layerwise_save_full_end(request, block_size, partial_block_index)
            # External hits already have full keys. A previous-step hit may
            # instead use snapshots, which still need promotion to full keys.
            # previous-step 命中依赖快照，仍需提升为完整键。
            if request.load_spec is not None and not request.load_spec.layerwise_previous_step:
                # 按 load_spec 收紧起点，避免重复写已命中前缀。
                save_start_block = request.load_spec.clamp_save_start(save_start_block, block_size)
            # partial 下标缺省时沿用 request 上已有的值。
            if partial_block_index is None:
                partial_block_index = request.partial_block_index
            # 已分配 block 数：优先用 numpy 视图，缺失时退回 list。
            num_allocated_blocks = (
                len(request.block_ids_by_group_np[group_id])
                if request.block_ids_by_group_np is not None and group_id < len(request.block_ids_by_group_np)
                else len(request.block_ids_by_group[group_id])
            )
            # 保存终点不能超过已分配 block 数。
            save_end_block = min(save_end_block, num_allocated_blocks)
            # 起点也不能超过终点，保证区间合法。
            save_start_block = min(save_start_block, save_end_block)
            # partial 块若未真正分配，则丢弃。
            if partial_block_index is not None and partial_block_index >= num_allocated_blocks:
                partial_block_index = None
            # 取该组的 store mask，控制哪些 block 可写。
            group_store_mask = (
                request.store_masks[group_id]
                if request.store_masks is not None and group_id < len(request.store_masks)
                else None
            )
            # 把 mask 转换为连续可写区间，并做 step 级缓存。
            block_runs = self._masked_block_runs_cached(
                "save", request, group_id, save_start_block, save_end_block, group_store_mask
            )
            # 既无完整区间也无 partial 时无需任务。
            if not block_runs and partial_block_index is None:
                continue
            # 逐区间生成任务，partial 只挂在最后一个区间上。
            for run_idx, (run_start_block, run_end_block) in enumerate(block_runs):
                # The trailing partial block rides on the last run (or on its
                # own zero-length range) so it is transferred exactly once.
                # 判断是否为最后一个区间。
                is_last_run = run_idx == len(block_runs) - 1
                # partial 只随最后一个区间传输，保证恰好一次。
                request_block_ranges.append(
                    LayerBlockRange(
                        request=request,
                        start_block=run_start_block,
                        end_block=run_end_block,
                        partial_block_index=partial_block_index if is_last_run else None,
                    )
                )
            # 只有 partial、没有完整区间时单独建一个零长度区间。
            if not block_runs and partial_block_index is not None:
                request_block_ranges.append(
                    LayerBlockRange(
                        request=request,
                        start_block=partial_block_index,
                        end_block=partial_block_index,
                        partial_block_index=partial_block_index,
                    )
                )
        # 有区间要传时才创建任务。
        if request_block_ranges:
            self.layer_save_tasks[layer_id].append(
                LayerTransferTask(
                    layer_id=layer_id,
                    block_ranges=request_block_ranges,
                    group_id=group_id,
                    layer_idx_in_group=layer_idx_in_group,
                    use_key_major_ranges=self.use_block_key_layerwise,
                    final_group_layer=layer_idx_in_group
                    == getattr(self, "group_num_layers", {}).get(group_id, self.num_layers) - 1,
                )
            )

    # 计算该组完整 block 的排他终点。
    def _layerwise_save_full_end(self, request: ReqMeta, block_size: int, partial_block_index: int | None) -> int:
        """Return the exclusive end of the group's full-block save range."""
        # 默认取 save_end_token 对应的 block。
        end = request.save_end_token // block_size
        # offload 下保存到 target_token_len，覆盖本 step 新算的 KV。
        if self.use_layerwise_transfer and self.layerwise_offload:
            # 终点按 block 对齐。
            end = request.target_token_len // block_size
            # 有 partial 时终点不能越过它，partial 走单独通道。
            if partial_block_index is not None:
                end = min(end, partial_block_index)
        return end

    # 返回尚未提交到池的 key 子集。
    def _pool_keys_missing(self, keys: list[str]) -> set[str]:
        """Return the subset of ``keys`` not yet committed in the pool.

        The check is medium-agnostic on purpose: a block committed on any
        medium (DRAM or SSD) does not need re-saving, and the load path
        rewarms SSD blocks on read. Fails open (treats check errors as
        missing) so an unreadable pool costs transfer bandwidth, never the
        blocks themselves.
        """
        # 空输入直接返回。
        if not keys:
            return set()
        # 去重后探测，减少 RPC 体积。
        unique_keys = list(dict.fromkeys(keys))
        # 探测失败按缺失处理，最多浪费带宽。
        return set(self._probe_pool_missing_keys(unique_keys, self.m_store.batch_is_exist, "Pool"))

    # 共享 block 数据只构建一次，再挂到所有层任务上。
    def _build_shared_save_data(self) -> None:
        """Build shared block data once and attach to all layer save tasks.

        For the layerwise send thread (KVCacheStoreLayerSendingThread):
        pre-computes SharedBlockData via LayerBatchBuilder.build_shared().

        In multi-group mode, shared data is built per-group because each
        group has different block_ranges (different effective_block_size).
        """
        # 先剔除明确不可保存请求的区间。
        for tasks in self.layer_save_tasks:
            for task in tasks:
                task.block_ranges = [br for br in task.block_ranges if br.request.can_save is not False]
        # 只有发送线程支持共享数据时才需要构建。
        if isinstance(self.kv_send_thread, KVCacheStoreLayerSendingThread):
            # 收集所有 save key，用于最后一批完成后统一发布。
            all_save_keys: list[str] = []
            # 逐组构建：不同组的 block 区间与块大小不同。
            for group_id in range(self.num_kv_cache_groups):
                # 找该组的第一个任务作为共享数据模板。
                first_task = None
                for layer_id in range(self.num_layers):
                    for task in self.layer_save_tasks[layer_id]:
                        if task.group_id == group_id:
                            first_task = task
                            break
                    if first_task:
                        break
                # 该组没有任务时跳过。
                if first_task is None:
                    continue
                # 由 builder 预计算 block id/GVA 等不变部分。
                shared = self.kv_send_thread.build_shared_data(first_task)
                # 共享数据可能为空（没有有效 block）。
                if shared is not None:
                    # 收集该组所有 save key。
                    all_save_keys.extend(shared.save_keys)
                    # 把共享数据挂到该组所有层任务。
                    for layer_id in range(self.num_layers):
                        for task in self.layer_save_tasks[layer_id]:
                            if task.group_id == group_id:
                                # 同一份 block 选择被所有层复用，避免重复计算。
                                task.shared_block_data = shared
            # 扫描所有任务，确定最后一个承接发布键的任务。
            last_task = None
            for tasks in self.layer_save_tasks:
                # 逐个任务先清空旧的发布键，防止上一步残留。
                for task in tasks:
                    task.write_finish_keys.clear()
                    # 记录最后一个有共享数据的任务。
                    if task.shared_block_data is not None:
                        last_task = task
            # 存在任务时才需要发布。
            if last_task is not None:
                # 最后完成的那层负责发布所有 save key。
                last_task.write_finish_keys.extend(dict.fromkeys(all_save_keys))

    # 返回续跑运行中请求所需的逻辑页区间。
    def _get_continuation_window_pages(
        self, request: ReqMeta, end: int
    ) -> list[tuple[int, int, Sequence[int] | np.ndarray, slice]]:
        """Return logical page ranges needed to resume each rotating sliding-window group."""
        # This calculation uses the spec page size. AscendStore also scales
        # sliding-window group page sizes under DCP, so require DCP=1 here.
        # 该计算使用 spec 页大小，因此只在 DCP=1 时启用。
        if not self.layerwise_offload or self.cache_coordinator is None or self.dcp_size != 1:
            # 没有 offload/coordinator 或 DCP!=1 时不做续跑窗口。
            return []
        # 没有复用层或没有 prompt token 时无需计算。
        if not self._reused_layers_by_group or end <= 0 or not request.num_prompt_tokens:
            return []
        # 优先使用 numpy block 视图，减少转换开销。
        blocks: Sequence[Sequence[int] | np.ndarray] = request.block_ids_by_group
        if request.block_ids_by_group_np is not None:
            blocks = request.block_ids_by_group_np
        pages = []
        # 遍历 coordinator 的 attention 组。
        for spec, groups, manager in self.cache_coordinator.attention_groups:
            # 只处理滑窗管理器。
            if manager is not SlidingWindowManager:
                continue
            # 按保留 token 数计算窗口页区间。
            window = sliding_window_pages(end, spec.num_retained_tokens, spec.block_size)
            for group in groups:
                # 只保留被复用的组。
                if group not in self._reused_layers_by_group:
                    continue
                # 取该组的 block id 数组。
                ids = blocks[group]
                # 记录组、页大小、id 数组与窗口切片。
                pages.append((group, spec.block_size, ids, window))
        return pages

    # 窗口终点必须有已分配页，否则无法恢复。
    @staticmethod
    def _validate_window_endpoint(
        request: ReqMeta, group: int, ids: Sequence[int] | np.ndarray, window: slice, *, private_tail: bool = False
    ) -> None:
        # private_tail 允许终点由私有快照覆盖。
        if (window.start < window.stop or private_tail) and (window.stop > len(ids) or ids[window.stop - 1] == 0):
            # 终点越界或为 0 都视为非法。
            raise ValueError(f"Window endpoint has no allocated page: request={request.req_id} group={group}")

    # 把滑窗页并入 mask，可选保留 checkpoint 页。
    def _apply_sliding_window_masks(
        self,
        request: ReqMeta,
        windows: Sequence[tuple[int, int, Sequence[int] | np.ndarray, slice]],
        masks: list[Sequence[bool] | None],
        *,
        include_checkpoint: bool,
    ) -> None:
        """Select allocated live-window pages and optionally retain checkpoint pages."""
        # 有私有尾部时需要放宽终点校验。
        private_tail = include_checkpoint and (
            request.target_token_len > len(request.block_hashes) * self.hash_block_size
        )
        # 逐窗口处理。
        for group, block_size, ids, window in windows:
            # 先校验终点页已分配。
            self._validate_window_endpoint(request, group, ids, window, private_tail=private_tail)
            # 新建全 False mask。
            mask = np.zeros(len(ids), dtype=np.bool_)

            # 需要保留 checkpoint 页时先叠加。
            if include_checkpoint:
                # checkpoint mask 可能缺失，此时按已分配页处理。
                checkpoint = masks[group]
                # 限制到 save 终点，避免写到未来页。
                limit = min(len(ids), request.save_end_token // block_size)
                # 无 checkpoint mask：只要求 block 已分配。
                if checkpoint is None:
                    np.not_equal(ids[:limit], 0, out=mask[:limit])
                else:
                    # checkpoint mask 也不能超过实际长度。
                    limit = min(limit, len(checkpoint))
                    # Skip checkpoint pages before the save range used by allocation and transfer tasks.
                    # 起点由 save_start_token 换算。
                    start = request.save_start_token // block_size
                    # previous-step 命中时按 load_spec 收紧起点，避免重复写。
                    if request.load_spec is not None and not request.load_spec.layerwise_previous_step:
                        start = request.load_spec.clamp_save_start(start, block_size)
                    # 起点有效时才叠加区间。
                    if start < limit:
                        # 把 checkpoint 位复制到 mask。
                        mask[start:limit] = np.fromiter(
                            checkpoint[start:limit] if start else checkpoint, dtype=np.bool_, count=limit - start
                        )
                        # 同时要求 block 已分配。
                        mask[start:limit] &= np.not_equal(ids[start:limit], 0)

            # 最后并入 live window 页。
            np.not_equal(ids[window], 0, out=mask[window])
            # 写回该组 mask。
            masks[group] = cast(Sequence[bool], mask)

    # 为前缀复用与运行中请求续跑选择要保存的页。
    def _compute_reachable_store_masks(
        self,
        request: ReqMeta,
    ) -> tuple[Sequence[bool] | None, ...] | None:
        """Select pages for prefix reuse and for continuation of a running request.

        Start with the coordinator's checkpoint mask. Rotating sliding-window
        groups also save the live pages the next step will need.
        """
        # block-key hybrid 的保存边界必须与 coordinator 的完整粒度对齐。
        if getattr(self, "block_key_hybrid", False) and request.can_save and request.save_end_token > 0:
            if self.cache_coordinator is None or request.save_end_token % self.cache_transfer_granularity:
                raise ValueError("Block-key hybrid saves require a coordinator-aligned full-block boundary")
            return self.token_database.store_mask(request.save_end_token, request.num_prompt_tokens)
        # 默认不加额外 mask。
        masks = None
        # 有 coordinator 且保存点是完整传输粒度时才构建。
        if (
            self.cache_coordinator is not None
            and request.save_end_token > 0
            and request.save_end_token % self.cache_transfer_granularity == 0
        ):
            try:
                # token 数据库负责前缀可达性判断。
                masks = self.token_database.store_mask(request.save_end_token, request.num_prompt_tokens)
            # 断言失败转成可读错误并带上请求与位置。
            except AssertionError as exc:
                raise RuntimeError(
                    f"Invalid pool store mask for request {request.req_id} at {request.save_end_token} tokens"
                ) from exc
        # align 组需要额外的状态页处理。
        align_groups = getattr(self, "group_uses_align_state", [])
        # 只有能保存且能写时才需要续跑窗口。
        windows = (
            self._get_continuation_window_pages(request, request.target_token_len)
            if request.can_save and self.can_put
            else []
        )
        # 既无窗口也无 align 组时直接返回。
        if not windows and not any(align_groups):
            return masks
        # 在已有 mask 基础上扩展为逐组列表。
        result: list[Sequence[bool] | None] = list(masks) if masks is not None else [None] * self.num_kv_cache_groups
        # 有滑窗时先叠加滑窗 mask。
        if windows:
            self._apply_sliding_window_masks(request, windows, result, include_checkpoint=True)
        # Mamba align slots can be null even when their token range is
        # reachable. They do not contain a state snapshot. Do not allocate
        # readable pool keys or copy block zero for these holes; the
        # non-layerwise path applies the same skip_null_blocks rule.
        # 逐组处理 align 状态。
        for group_id, uses_align in enumerate(align_groups):
            # 非 align 组不特殊处理。
            if not uses_align:
                continue
            # 取该组 block id 列表。
            block_ids = request.block_ids_by_group[group_id]
            # 保存原始 mask，后续在其上收紧。
            original_mask = result[group_id]
            # 默认按 save 终点计算 block 数。
            num_blocks = request.save_end_token // self.grouped_block_size[group_id]
            # offload 下按完整保存终点计算。
            if self.layerwise_offload:
                num_blocks = self._layerwise_save_full_end(request, self.grouped_block_size[group_id], None)
            # An aligned prefill chunk ends with a real recurrent checkpoint,
            # even when it is not the final prompt replay boundary. Keep that
            # checkpoint before the next chunk moves/reuses its state slots.
            # 对齐的 prefill chunk 末尾是真实循环状态 checkpoint，需在槽位复用前保留。
            chunk_checkpoint = (
                request.num_prompt_tokens is not None
                and request.target_token_len == num_blocks * self.grouped_block_size[group_id]
                and (self.layerwise_offload or request.save_end_token % self.cache_transfer_granularity == 0)
                and 0 < request.target_token_len < request.num_prompt_tokens
            )
            # numpy 路径：构造可达 mask。
            if request.block_ids_by_group_np is not None:
                # 取该组 numpy block 视图。
                block_ids_array = request.block_ids_by_group_np[group_id]
                # 可用长度不能超过实际分配。
                present = min(num_blocks, len(block_ids_array))
                # 新建全 False 数组。
                reachable: np.ndarray = np.zeros(num_blocks, dtype=np.bool_)
                # 无原始 mask 时，前 present 个页全部可达。
                if original_mask is None:
                    reachable[:present] = True
                # 有原始 mask 时按交集处理。
                else:
                    # 取 mask 与原数组的较短长度。
                    mask_end = min(present, len(original_mask))
                    # 复制原始 mask 前缀。
                    reachable[:mask_end] = original_mask[:mask_end]
                    # chunk checkpoint 且刚好覆盖所有已分配页时保留最后一页。
                    if chunk_checkpoint and num_blocks == present:
                        reachable[num_blocks - 1] = True
                # 再与已分配 block 求交，null block 不可达。
                reachable[:present] &= block_ids_array[:present] != 0
                # 写回该组 mask。
                result[group_id] = cast(Sequence[bool], reachable)
                continue
            # list 路径：逐 block 判断是否可保存。
            result[group_id] = [
                index < len(block_ids)
                and block_ids[index] != 0
                and (
                    original_mask is None
                    or (index < len(original_mask) and original_mask[index])
                    or (chunk_checkpoint and index == num_blocks - 1)
                )
                for index in range(num_blocks)
            ]
        # 返回逐组 mask 元组。
        return tuple(result)

    # 把本层、本组要加载的区间翻译成 LayerTransferTask。
    def _process_load_for_layer_batch(
        self,
        requests: list[ReqMeta],
        layer_id: int,
        group_id: int = 0,
        layer_idx_in_group: int = 0,
    ) -> None:
        # 该组 block 大小。
        block_size = get_group_block_size(self.grouped_block_size, group_id)
        # 复用层必须恢复，即使请求看起来已在本地常驻。
        reuses_buffer = self.layerwise_offload and layer_id in self._reused_layers_by_group.get(group_id, ())
        request_block_ranges = []
        for request in requests:
            if self.use_block_key_layerwise:
                # Block-key sessions retain committed block ownership across
                # chunked-prefill steps.  A later chunk can therefore have no
                # new load_spec while still needing to restore the previously
                # committed prefix into its newly allocated local blocks.
                # 会话跨 chunk 保留已提交块所有权；后续 chunk 无新 load_spec 仍需恢复前缀。
                if (
                    self.layerwise_offload
                    and request.load_spec is not None
                    and request.load_spec.layerwise_previous_step
                    and not reuses_buffer
                ):
                    continue
                # 取出该组每个 block 对应的 load key。
                keys = request.load_block_keys
                # 找到第一个非 None 的起点。
                start_block = next((index for index, key in enumerate(keys) if key is not None), None)
                # 全为 None 说明本层没有可加载块。
                if start_block is None:
                    continue
                # 从尾部找最后一个非 None，确定真实终点。
                trailing_empty = next(index for index, key in enumerate(reversed(keys)) if key is not None)
                # 构造 block 区间，尾部 None 不参与传输。
                request_block_ranges.append(
                    LayerBlockRange(
                        request=request,
                        start_block=start_block,
                        end_block=len(keys) - trailing_empty,
                    )
                )
                continue
            # 没有可用 load_spec 时跳过。
            if request.load_spec is None or not request.load_spec.can_load:
                continue
            # 池侧可加载 token 数。
            cached_tokens = request.load_spec.kvpool_cached_tokens
            # 非 EAGLE 时用 pool_hit_tokens 作为缓存 token。
            if not getattr(self, "use_eagle", False):
                cached_tokens = request.load_spec.pool_hit_tokens
            if (
                getattr(self, "use_eagle", False)
                and request.load_spec.kvpool_cached_tokens == request.target_token_len - 1
            ):
                # Full-hit path: the trailing block is recomputed and will be
                # re-stored by the normal save path, so never skip it here.
                logger.debug(
                    "Reqid: %s full-hit tail recompute path, tail block will be re-stored",
                    request.req_id,
                )
            # 取该组按 hash 粒度切分的 block hash。
            group_block_hashes = get_block_hashes(
                request.block_hashes,
                block_size,
                self.hash_block_size,
            )
            # 复用层从 0 开始恢复；否则从已缓存 token 处继续。
            load_start_block = request.load_spec.vllm_cached_tokens // block_size if not reuses_buffer else 0
            # 缓存 token 对应的完整 block 数。
            cached_full_blocks = cached_tokens // block_size
            # 不能超过实际存在的 hash 数。
            full_blocks = min(cached_full_blocks, len(group_block_hashes))
            # 默认没有 partial 块。
            partial_block_index = None
            # offload 且 previous-step：续跑请求的加载规则不同。
            if self.layerwise_offload and request.load_spec.layerwise_previous_step:
                # 非复用层无需恢复，直接跳过。
                if not reuses_buffer:
                    continue
                # 复用层要恢复全部缓存块。
                full_blocks = cached_full_blocks
                # 尾部不完整块单独处理。
                partial_block_index = self._resolve_layerwise_load_partial(cached_tokens, block_size)
            # 取该组的 partial GVA，缺失时退回 last_block_gva。
            partial_gva = (
                request.partial_load_gva_per_group[group_id]
                if group_id < len(request.partial_load_gva_per_group)
                else request.last_block_gva
            )
            # 没有有效 partial GVA 时取消 partial 传输。
            if partial_gva is None or partial_gva <= 0:
                partial_block_index = None
            # partial 落在起点之前时无意义。
            if partial_block_index is not None and partial_block_index < load_start_block:
                partial_block_index = None
            # 取该组 load mask。
            group_load_mask = (
                request.load_masks[group_id]
                if request.load_masks is not None and group_id < len(request.load_masks)
                else None
            )
            # 把 mask 转成连续区间，step 级缓存。
            block_runs = self._masked_block_runs_cached(
                "load", request, group_id, load_start_block, full_blocks, group_load_mask
            )
            # A preserved partial snapshot may now sit on a hash boundary
            # after speculative rollback.  It must be transferred exactly
            # once through the partial GVA, not also as a full-key block.
            # partial 落在完整块区间内时才需要拆分。
            if partial_block_index is not None and partial_block_index < full_blocks:
                # 收集拆分后的区间。
                split_runs = []
                # 逐区间检查。
                for run_start, run_end in block_runs:
                    # partial 不在该区间内则原样保留。
                    if partial_block_index < run_start or partial_block_index >= run_end:
                        split_runs.append((run_start, run_end))
                        continue
                    # 保留区间左侧部分。
                    if run_start < partial_block_index:
                        split_runs.append((run_start, partial_block_index))
                    # 保留区间右侧部分。
                    if partial_block_index + 1 < run_end:
                        split_runs.append((partial_block_index + 1, run_end))
                block_runs = split_runs
            # 既无区间也无 partial 时跳过。
            if not block_runs and partial_block_index is None:
                continue
            # 逐区间建任务，partial 只挂在最后一段。
            for run_idx, (run_start_block, run_end_block) in enumerate(block_runs):
                # The trailing partial block rides on the last run (or on its
                # own zero-length range) so it is transferred exactly once.
                # 判断是否最后一段。
                is_last_run = run_idx == len(block_runs) - 1
                # 构造区间对象。
                request_block_ranges.append(
                    LayerBlockRange(
                        request=request,
                        start_block=run_start_block,
                        end_block=run_end_block,
                        partial_block_index=partial_block_index if is_last_run else None,
                    )
                )
            # 只有 partial 时单独建零长度区间。
            if not block_runs and partial_block_index is not None:
                request_block_ranges.append(
                    LayerBlockRange(
                        request=request,
                        start_block=partial_block_index,
                        end_block=partial_block_index,
                        partial_block_index=partial_block_index,
                    )
                )
        # 有区间才创建任务。
        if request_block_ranges:
            self.layer_load_tasks[layer_id].append(
                LayerTransferTask(
                    layer_id=layer_id,
                    block_ranges=request_block_ranges,
                    group_id=group_id,
                    layer_idx_in_group=layer_idx_in_group,
                    use_key_major_ranges=self.use_block_key_layerwise,
                    final_group_layer=layer_idx_in_group
                    == getattr(self, "group_num_layers", {}).get(group_id, self.num_layers) - 1,
                )
            )

    # 返回上一步末尾的不完整块下标。
    @staticmethod
    def _resolve_layerwise_load_partial(cached_tokens: int, block_size: int) -> int | None:
        """Return the incomplete block at the end of the previous step."""
        # 只有未对齐时才存在 partial。
        if cached_tokens % block_size:
            # 按 block 大小取整得到下标。
            return cached_tokens // block_size
        return None

    # 把传输失败转换成可见错误，防止使用半加载状态。
    def _check_hybrid_load_errors(self) -> None:
        # Memcache reports invalid blocks through the existing scheduler policy.
        # 非 offload 的 GVA 依赖 scheduler 的 invalid block 策略。
        if self.use_layerwise_transfer and not self.layerwise_offload:
            return
        # offload 下完成事件在失败时也会置位，不能只看事件。
        if self.layerwise_offload:
            # Completion events also fire on failure. Reused buffers no longer
            # have a resident copy to fall back to after a failed PUT or GET.
            # 保存或加载被熔断时立即中止。
            if self._save_disabled.is_set() or (self.kv_recv_thread and self.kv_recv_thread.load_disabled.is_set()):
                # 置位 abort，唤醒所有等待方。
                self._layer_load_aborted.set()
                # 抛出错误，阻止 attention 使用不完整 KV。
                raise RuntimeError("Layerwise transfer failed; refusing incomplete KV/state")
        # A hybrid block ID can belong to SWA, compressed KV or compressor
        # state. Do not feed partially restored state to the attention kernel.
        # 加锁读取失败集合。
        with self._invalid_block_ids_lock:
            # 存在无效 block 或 offload 失败请求时中止。
            if self._invalid_block_ids or (self.layerwise_offload and self._failed_requests):
                # 置位 abort。
                self._layer_load_aborted.set()
                # 抛出错误。
                raise RuntimeError("Layerwise transfer failed; refusing incomplete KV/state")

    # 构建 load 共享元数据，同时保留复用层的按层选择。
    def _build_shared_load_data(self) -> None:
        """Share load metadata, preserving layer-specific selections for reuse."""
        # 只有接收线程是 layer 版时才支持共享。
        if not isinstance(self.kv_recv_thread, KVCacheStoreLayerRecvingThread):
            return
        # 普通逐层存储：每组的 load 范围相同。
        if not self.layerwise_offload:
            # Ordinary layerwise storage has the same load range per group.
            # Preserve its single-build path without selection snapshots.
            # 普通逐层存储每组 load 范围相同，可单次构建共享，无需选择快照。
            for group_id in range(self.num_kv_cache_groups):
                first_task = None
                for layer_id in range(self.num_layers):
                    for task in self.layer_load_tasks[layer_id]:
                        if task.group_id == group_id:
                            first_task = task
                            break
                    if first_task:
                        break
                # 该组没有任务时跳过。
                if first_task is None:
                    continue
                # 构建共享 block 数据。
                shared = self.kv_recv_thread.build_shared_data(first_task)
                if shared is not None:
                    # 挂到该组所有层任务。
                    for layer_id in range(self.num_layers):
                        for task in self.layer_load_tasks[layer_id]:
                            if task.group_id == group_id:
                                task.shared_block_data = shared
            return
        # offload：不同层可能选择不同区间，按选择分组共享。
        for group_id in range(self.num_kv_cache_groups):
            # 以 (key-major, ranges) 作为共享键。
            shared_by_ranges: dict[
                tuple[bool, tuple[tuple[int, int, int, int | None], ...]], SharedBlockData | None
            ] = {}
            # 逐层遍历任务。
            for layer_id in range(self.num_layers):
                for task in self.layer_load_tasks[layer_id]:
                    # 跳过其他组。
                    if task.group_id != group_id:
                        continue
                    # Independent layers retain local prefix KV, while reused
                    # layers must restore it, including any partial block.
                    # Request identity also matters: different requests can
                    # select the same logical range but different blocks/GVAs.
                    # 把每个区间的请求 id/起止/partial 编成元组。
                    ranges = tuple(
                        (id(r.request), r.start_block, r.end_block, r.partial_block_index) for r in task.block_ranges
                    )
                    # 共享键由 key-major 标志与区间元组组成。
                    key = (task.use_key_major_ranges, ranges)
                    # 首次遇到该选择时才构建。
                    if key not in shared_by_ranges:
                        # 由接收线程的 builder 计算共享数据。
                        shared = self.kv_recv_thread.build_shared_data(task)
                        # 构建失败时允许为 None。
                        if shared is not None:
                            # The builder reuses scratch arrays on the next
                            # call; retain each selection's own snapshot.
                            # builder 复用 scratch 数组；为每个选择复制快照，避免被下一次构建覆盖。
                            shared.block_ids_arr = shared.block_ids_arr.copy()
                            # GVA 数组存在时同样复制。
                            if shared.block_gvas_arr is not None:
                                shared.block_gvas_arr = shared.block_gvas_arr.copy()
                        # 缓存该选择的共享数据。
                        shared_by_ranges[key] = shared
                    # 挂到任务上。
                    task.shared_block_data = shared_by_ranges[key]

    # 为前缀命中或 cached_tokens 续跑选择要加载的页。
    def _compute_reachable_load_masks(
        self,
        request: ReqMeta,
        cached_tokens: int,
    ) -> tuple[Sequence[bool] | None, ...] | None:
        """Select pages for a prefix hit or for continuation at cached_tokens."""
        # 没有缓存 token 时无需 mask。
        if cached_tokens <= 0:
            return None
        # block-key hybrid 必须由 coordinator 判断可达性。
        if getattr(self, "block_key_hybrid", False):
            # 缺少 coordinator 直接报错，避免误加载。
            if self.cache_coordinator is None:
                raise ValueError("Block-key hybrid loads require a reachability coordinator")
            # 使用 token 数据库的 load mask。
            return self.token_database.load_mask(request.block_hashes, cached_tokens)
        # 无 coordinator 时不加 mask。
        if self.cache_coordinator is None:
            masks = None
        else:
            # 有 coordinator 时构建 load mask。
            try:
                # 断言失败转成可读错误。
                masks = self.token_database.load_mask(request.block_hashes, cached_tokens)
            except AssertionError as exc:
                raise RuntimeError(
                    f"Invalid pool load mask for request {request.req_id} at {cached_tokens} tokens"
                ) from exc
        # 只有 offload 的 previous-step 请求需要续跑窗口。
        if not self.layerwise_offload or request.load_spec is None or not request.load_spec.layerwise_previous_step:
            return masks
        # 计算续跑所需滑窗页。
        windows = self._get_continuation_window_pages(request, cached_tokens)
        # 找出需要恢复状态的复用组。
        reused_state_groups = [
            group_id
            for group_id, uses_align in enumerate(self.group_uses_align_state)
            if uses_align and group_id in self._reused_layers_by_group
        ]
        # 既无窗口也无状态组时直接返回。
        if not windows and not reused_state_groups:
            return masks
        # 扩展为逐组结果。
        result: list[Sequence[bool] | None] = list(masks) if masks is not None else [None] * self.num_kv_cache_groups
        # 有滑窗时叠加窗口页。
        if windows:
            # 加载不保留额外 checkpoint。
            self._apply_sliding_window_masks(request, windows, result, include_checkpoint=False)
        # Mamba restores one state snapshot. At an aligned endpoint the mask
        # selects the last full page. GVA handles a partial page separately.
        # 逐组处理复用状态。
        for group_id in reused_state_groups:
            # 取该组 block id 列表。
            block_ids = request.block_ids_by_group[group_id]
            # 新建全 False mask。
            mask = [False] * len(block_ids)
            # 按组页大小拆分完整块与尾部。
            full_blocks, tail_tokens = divmod(cached_tokens, self.grouped_block_size[group_id])
            # 最后一个完整块下标。
            last_full_block = full_blocks - 1
            # 只有恰好对齐且该页已分配时才选它。
            if tail_tokens == 0 and 0 <= last_full_block < len(block_ids) and block_ids[last_full_block] != 0:
                mask[last_full_block] = True
            # 把该组 mask 写回结果。
            result[group_id] = mask
        # 返回逐组 mask 元组。
        return tuple(result)

    # 在复用 KV buffer 之前完成所有待保存的层。
    def wait_for_previous_save(self) -> None:
        """Complete pending saves before reusing KV buffers."""
        # 没有记录过已保存层时无需等待。
        if not self._attention_saved_layers:
            return
        # 等待发送线程完成最后一批层。
        assert self.kv_send_thread is not None
        # 以本地层数为界，覆盖 target 与 draft 层。
        self._wait_for_final_layer_save(self._get_num_local_layers())
        # 清空已保存标记，下一步重新记录。
        self._attention_saved_layers.clear()

    # 准备本 step 的逐层 save/load 任务与共享数据。
    def process_layer_data(
        self, requests: list[ReqMeta], *, store_masks: list[tuple[Sequence[bool] | None, ...] | None] | None = None
    ) -> None:
        # mask→runs 缓存只在一个 step 内有效。
        self._masked_runs_cache.clear()
        # Keep this method safe for direct callers as well as metadata binding.
        # Worker threads may still own the lists from the preceding step.
        # worker 线程可能还持有上一步的列表，必须重建为新对象。
        self.layer_save_tasks = [[] for _ in range(self.num_layers)]
        # 重建 load 任务列表。
        self.layer_load_tasks = [[] for _ in range(self.num_layers)]
        # 没有请求时任务为空。
        if not requests:
            return
        # Mooncake uses the projected stage-local cache layout, including any
        # draft layers. The GVA plane retains its existing PP key count.
        # 本地层数决定任务列表长度。
        num_local = self._get_num_local_layers()
        # 调用方未提供 mask 时现场计算。
        if store_masks is None:
            store_masks = [self._compute_reachable_store_masks(request) for request in requests]
        # 把 mask 写回请求，供后续 save/load 共用。
        for request, masks in zip(requests, store_masks, strict=True):
            request.store_masks = masks
        # 数据面准备本 step 的会话与传输目标，并返回按组视图。
        group_requests = self._data_plane.prepare_sessions(requests)
        # 逐本地层生成 save 任务。
        for local_layer in range(num_local):
            # 每层可能属于多个组（同层多 cache）。
            for group_id, layer_idx_in_group in self._groups_for_layerwise_transfer(local_layer):
                self._process_save_for_layer_batch(
                    group_requests.get(group_id, requests), local_layer, group_id, layer_idx_in_group
                )
        # 为本 step 的 save 任务构建共享 block 数据。
        self._build_shared_save_data()
        # 逐层生成 load 任务。
        for local_layer in range(num_local):
            # 同样按组展开。
            for group_id, layer_idx_in_group in self._groups_for_layerwise_transfer(local_layer):
                self._process_load_for_layer_batch(
                    group_requests.get(group_id, requests), local_layer, group_id, layer_idx_in_group
                )
        # block-key offload：常驻层可能无需恢复就结束该组。
        if self.use_block_key_layerwise and self.layerwise_offload:
            # A resident layer can finish a group without needing a restore.
            # 按组收集最后一个 load 任务，后面的层会覆盖前面的。
            last_loads = {task.group_id: task for tasks in self.layer_load_tasks for task in tasks}
            # 把它们标记为组内最后一层。
            for task in last_loads.values():
                # 确保组会话在最后一个实际任务处结束。
                task.final_group_layer = True
        # 为 load 任务构建或共享元数据。
        self._build_shared_load_data()
        # offload 下先检查失败，再允许 attention 使用。
        if self.layerwise_offload:
            # 失败会抛错并置位 abort。
            self._check_hybrid_load_errors()

    # attention 窗口结束时执行一次传输策略排空。
    def _finish_attention_window(self) -> None:
        # 按 backend 策略排空队列。
        try:
            self._drain_attention_transfers()
        # 标记加载中止。
        except Exception:
            # 标记加载中止，唤醒等待方。
            self._layer_load_aborted.set()
            # 释放本 step 打开的会话，避免泄漏。
            self._data_plane.finish_sessions()
            # 继续抛出，让上层 fail fast。
            raise

    # 在 cache 写完后把本层 PUT 入队，但不推进层游标。
    def _submit_layer_save(self, layer_id: int) -> None:
        """Queue this layer's PUT after its cache writes, without advancing the layer."""
        # 同一层可能被 attention 与尾层回调各提交一次，需要去重。
        if layer_id in self._attention_saved_layers:
            return
        # 事件数组在线程启动后才存在。
        assert self.sync_save_events is not None
        # 保存完成事件必须存在。
        assert self.layer_save_finished_events is not None
        # 没有发送线程说明不可写。
        assert self.kv_send_thread is not None
        # 收窄类型，便于调用 sender 的扩展接口。
        send_thread = cast(KVCacheStoreLayerSendingThreadBase, self.kv_send_thread)
        # 发送线程已失败时立即抛出，避免继续入队。
        send_thread.raise_if_failed()
        # 记录源层写完成事件：复用读在目标层之前 synchronize 它。
        self.sync_save_events[layer_id].record()
        # 标记本层已提交，防止重复。
        self._attention_saved_layers.add(layer_id)
        # 取本层任务。
        tasks = self.layer_save_tasks[layer_id]
        # 没有任务时也要让等待方前进。
        if not tasks:
            # 直接置位完成事件。
            self.layer_save_finished_events[layer_id].set()
            return
        # 逐任务登记请求，写入完成后才允许报告 finished。
        for task in tasks:
            # 逐区间登记。
            for block_range in task.block_ranges:
                # 按请求 id 登记到发送线程。
                send_thread.add_stored_request(block_range.request.req_id)
        # 整批任务入队，由 sender 按提交顺序消费。
        send_thread.add_request(tasks)

    # 尾层保存在 attention 进入时触发，避免与计算争用。
    def _submit_tail_save_at_attention(self, layer_id: int) -> None:
        # 只有当前层匹配时才提交。
        if layer_id == self.current_layer:
            # 复用 _submit_layer_save 的去重逻辑。
            self._submit_layer_save(layer_id)

    def _drain_attention_transfers(self, drain_recv: bool | None = None, full: bool = False) -> None:
        """Apply the configured transfer policy at an attention boundary.

        The LOAD queue is deliberately left running. Every load this rank needs
        is already guaranteed complete by ``wait_for_layer_load`` before the
        layer consumes it, and the rest of that queue is exactly the prefetch
        issued for layers L+1..L+P to overlap with the compute currently in
        flight. Draining it here therefore waited, on every single layer, for
        transfers that were scheduled early on purpose, which is what pinned the
        fence at ~900 ms per layer and made layerwise slower than the
        non-layerwise bulk path. MemCache layerwise loads start after the
        current layer's connector wait, or at the attention boundary for
        callers that use the upstream wait wrapper. Neither path quiesces the
        load queue here.

        The SAVE queue is bounded rather than drained. A committed block-key
        object is unreadable until the put session ends, so a put that is
        still open while the next collective launches cannot expose a partial
        block to any reader; the cost of waiting for it here is purely that the
        transfer stops overlapping compute. Letting the send thread run a bounded
        number of layers behind the compute stream keeps the ranged puts off the
        critical path, and ordering is preserved because that thread still
        consumes the queue in submission order. The step fence drains all saves,
        including earlier PUTs when the final layer has no save task.

        ``full`` drains the selected queues to zero, defaulting to both queues
        for teardown. Each layer waits for its own GET before compute, so the
        final layer has already consumed this step's receiver tasks. Step
        completion only drains writers before resetting save completion events.
        """
        # 后端存在才能读取 fence 策略。
        assert self.layerwise_backend is not None
        # full 且未指定 recv 时默认两个队列都排空。
        if full and drain_recv is None:
            # full 语义：recv 与 send 都清零。
            drain_recv = True
        # 否则由后端决定 step 栅栏是否包含 recv。
        elif drain_recv is None:
            drain_recv = self.layerwise_backend.fence_drains_recv()
        # 默认只处理 send。
        channels = [("send", self.kv_send_thread)]
        # 需要时把 recv 放在前面先排空。
        if drain_recv:
            channels.insert(0, ("recv", self.kv_recv_thread))
        # 逐通道处理。
        for channel, thread in channels:
            # 通道未创建时跳过。
            if thread is None:
                continue
            # full/recv 必须清零；send 只保留后端允许的积压。
            backlog_limit = 0 if (full or channel != "send") else self.layerwise_backend.send_fence_backlog()
            # 取线程的请求队列。
            queue = thread.request_queue
            # unfinished_tasks 由队列计数器维护。
            with queue.all_tasks_done:
                # 超过允许积压时等待。
                while queue.unfinished_tasks > backlog_limit:
                    # 等待期间持续检查失败。
                    thread.raise_if_failed()
                    # 短超时轮询，便于及时感知失败。
                    queue.all_tasks_done.wait(timeout=0.1)
            # 排空后再次检查失败。
            thread.raise_if_failed()
        # recv 被排空后才检查加载错误。
        if drain_recv and self.kv_recv_thread is not None:
            # Errors are still surfaced per layer by wait_for_layer_load.
            # 错误会以 runtime error 抛出。
            self._check_hybrid_load_errors()

    # 把当前窗口内就绪的层 load 任务提交给接收线程。
    def _submit_ready_layer_loads(self, compute_boundary: torch.npu.Event | None = None) -> None:
        # 接收线程必须已启动。
        assert self.kv_recv_thread is not None
        recv_thread = self.kv_recv_thread

        # 提交单层 load，返回是否真的入队。
        def submit_layer_load(layer_id: int, boundary: torch.npu.Event | None) -> bool:
            # 复用源层：本层要等这些源层写完才能覆盖共享 buffer。
            reuse_sources = self.prefetch_layer_map.get(layer_id, ())
            # 既无任务也无复用关系时无需提交。
            if not self.layer_load_tasks[layer_id] and not reuse_sources:
                return False
            # 默认不加 gate。
            load_gate = None
            # 非当前层且无共享 KV 时才用 attention gate。
            if (
                self.layer_load_tasks[layer_id]
                and layer_id != self.current_layer
                and not getattr(self, "has_shared_kv", False)
            ):
                # 取 attention 进入闸门，确保不会早于 attention 读源层。
                load_gate = get_attention_load_gate()
            # 入队 LayerLoadTask；wait_for_save_layers 即共享 buffer 的复用门。
            recv_thread.add_request(
                LayerLoadTask(  # type: ignore[arg-type]
                    wait_for_save_layers=reuse_sources,
                    transfer_tasks=self.layer_load_tasks[layer_id],
                    layer_id=layer_id,
                    load_gate=load_gate,
                    compute_boundary=boundary,
                )
            )
            return True

        # 共享 KV 模型的预取窗口由源层位置决定。
        if getattr(self, "has_shared_kv", False):
            # 读取模型声明的共享源层列表。
            assert self.hf_config is not None
            # 默认窗口到当前层为止。
            source_layers = self.hf_config.kv_source_layer_ids
            # 已到最后源层时允许再前瞻一层。
            window_end = self.current_layer
            # 尾层 SWA 与 draft 需要保持一层领先。
            if self.current_layer >= source_layers[-1]:
                # Keep tail SWA and draft loads one layer ahead.
                # 已到最后源层：多放一层，覆盖尾层 SWA 与 draft。
                window_end += 1
            # 起点或源层位置需要把中间的 SWA 与未来源层一并纳入。
            elif self.current_layer == 0 or self.current_layer in source_layers:
                # Submit intervening SWA along with the shared sources in the window.
                # 收集未来源层，并按前瞻层数决定窗口终点。
                future_sources = [layer for layer in source_layers if layer > self.current_layer]
                sources_ahead = 2 if self._shared_read_ahead_enabled() else 1
                window_end = future_sources[min(sources_ahead, len(future_sources)) - 1]
        # 普通模式：窗口=当前层+预取层数。
        else:
            window_end = self.current_layer + self.num_prefetch_layers
        # 不能越过最后一层。
        window_end = min(window_end, self.num_layers - 1)
        # draft 起点决定 target/draft 的窗口分界。
        draft_start = getattr(self, "_dflash_draft_start_layer", None)
        # draft 层存在时才限制窗口。
        if draft_start is not None:
            # Draft context load runs after target attention has stopped creating gates.
            # target 阶段窗口不进入 draft 层，在 draft 起点前截断。
            if self.current_layer < draft_start:
                window_end = min(window_end, draft_start - 1)
            # 到达 draft 边界后只推进当前层。
            else:
                # draft 层由后续 load_dflash_draft_kv 接管。
                window_end = self.current_layer
        # 提交窗口内所有尚未提交的层。
        while self.next_layer_to_submit <= window_end:
            # 下一个待提交层。
            layer_id = self.next_layer_to_submit
            # 游标前进，保证每层只提交一次。
            self.next_layer_to_submit += 1
            # 真正入队时才消耗 compute boundary。
            if submit_layer_load(layer_id, compute_boundary):
                compute_boundary = None

    # KVPP 观察层加载完成，但不推进 attention 游标。
    def wait_for_layer_load_ready(self, layer_name: str) -> None:
        # layer_name 可能带前缀，先转物理层号。
        physical_layer = self._extract_physical_layer_index(layer_name)
        # 再映射到 stage 局部层号。
        layer_id = self._global_to_local_layer.get(physical_layer)
        # 映射缺失说明该层不属于本 stage。
        if layer_id is None:
            # 有映射表时直接返回，说明本 stage 不负责该层。
            if self._global_to_local_layer:
                return
            # 没有映射表时按物理层号兜底。
            layer_id = physical_layer
        # 层号越界时无需等待。
        if not 0 <= layer_id < len(self.layer_load_tasks):
            return
        # 没有接收线程说明不可加载。
        if self.kv_recv_thread is None:
            # 报错而不是静默返回。
            raise RuntimeError("kv_recv_thread is not initialized")
        # 先检查线程是否已失败。
        self.kv_recv_thread.raise_if_failed()
        # 没有任务也没有复用关系时无需等待。
        if not self.layer_load_tasks[layer_id] and layer_id not in self.prefetch_layer_map:
            return
        # 完成事件必须已创建。
        if self.layer_load_finished_events is None:
            # 缺失时说明线程未启动。
            raise RuntimeError("layer_load_finished_events is not initialized")
        # 轮询等待，超时后检查失败或中止。
        while not self.layer_load_finished_events[layer_id].wait(timeout=1):
            # 等待期间持续检查传输失败。
            self.kv_recv_thread.raise_if_failed()
            # 已被中止时立即退出。
            if self._layer_load_aborted.is_set():
                # 抛出可读错误。
                raise RuntimeError("Layerwise load aborted before KVPP broadcast")
        # 等待结束后再检查一次失败。
        self.kv_recv_thread.raise_if_failed()

    # 在 post_forward 释放 step 租约前完成 draft 读。
    def load_dflash_draft_kv(self) -> None:
        # Finish draft reads before post_forward releases the step's pool leases.
        # 没有 draft 起点说明无 draft 层。
        first_draft_layer = self._dflash_draft_start_layer
        # 无 draft 层则无事可做。
        if first_draft_layer is None:
            return
        # no_forward also calls finish_forward, without running any layer hooks.
        # 游标与提交游标都为 0 说明本 step 没跑 target。
        if self.current_layer == 0 and self.next_layer_to_submit == 0:
            return
        # target hook 必须已经推进到 draft 起点。
        if self.current_layer != first_draft_layer:
            # 否则说明 hook 序列异常，直接报错。
            raise RuntimeError("Target KV hooks did not reach the DFlash draft layer boundary")
        # 逐 draft 层推进游标并等待加载。
        for layer_id in range(first_draft_layer, self.num_layers):
            # 把游标移到该 draft 层。
            self.current_layer = layer_id
            # 等待该层 load 完成。
            self.wait_for_layer_load()
        # 把游标拨回 draft 起点。
        self.current_layer = first_draft_layer
        # 允许 speculator 写完后补存 draft KV。
        self._dflash_save_pending = self.can_put

    # 仅在 target 阶段标记了 draft 待保存时才执行。
    def save_dflash_draft_kv(self, metadata: AscendConnectorMetadata) -> None:
        # 没有待保存标记时直接返回。
        if not self._dflash_save_pending:
            return
        # This runs after the speculator has written its context KV.
        # 清除标记，避免重复保存。
        self._dflash_save_pending = False
        # 本地层数决定保存范围。
        num_local = self._get_num_local_layers()
        # 从当前游标（draft 起点）推进到末尾。
        while self.current_layer < num_local:
            # 逐层提交 save，同时推进游标。
            self.save_kv_layer(metadata)
        # 等最后一批 save 完成，供下一步复用。
        self.wait_for_previous_save()

    # 只有常驻 full-attention 页才值得额外前瞻。
    def _shared_read_ahead_enabled(self) -> bool:
        # Only extend the window for the persistent full-attention pages.
        # 三个条件同时满足才开启：共享 KV、保留运行前缀、无复用布局。
        return (
            self.has_shared_kv
            and getattr(self._data_plane, "_retain_running_prefix", False)
            and not self.prefetch_layer_map
        )

    # 等待当前层的 KV 加载完成，然后推进层游标。
    def wait_for_layer_load(self) -> None:
        # 本地层数。
        num_local = self._get_num_local_layers()
        # 游标越界说明本 step 已结束。
        if self.current_layer >= num_local:
            return
        # 完成事件必须已创建。
        assert self.layer_load_finished_events is not None
        # 接收线程必须存在。
        assert self.kv_recv_thread is not None
        # 取走并重置 attention gate：每次等待只消费一次。
        load_gate = reset_attention_load_gate()
        try:
            # 先检查之前是否有传输失败。
            self.kv_recv_thread.raise_if_failed()
            # 判断本层是否真的需要等待。
            should_wait = (
                bool(self.layer_load_tasks[self.current_layer]) or self.current_layer in self.prefetch_layer_map
            )
            # 默认不设置计算边界。
            compute_boundary = None
            # A shared-source segment can start with an empty layer. Fence
            # upcoming reads, including lookahead, only when there is work.
            # block-key hybrid 才需要显式计算边界。
            if (
                getattr(self, "block_key_hybrid", False)
                and self.next_layer_to_submit <= self.current_layer
                and (not getattr(self, "has_shared_kv", False) or any(self.layer_load_tasks))
            ):
                # Fence earlier collectives before a new read window starts.
                # 新建设备事件。
                boundary = torch.npu.Event()
                # 在当前流上记录。
                boundary.record()
                # 共享读前瞻且本层无需等待时，把事件交给排队的读。
                if self._shared_read_ahead_enabled() and not should_wait:
                    # The first queued read waits on this event. The receiver
                    # preserves submission order for all reads in the window.
                    # 接收线程按序消费；把 boundary 交给窗口内第一个读任务。
                    compute_boundary = boundary
                # 否则同步等待，确保读不早于已完成的计算。
                else:
                    # 同步事件。
                    boundary.synchronize()
            # 提交窗口内就绪的 load 任务。
            self._submit_ready_layer_loads(compute_boundary)
            # 需要等待本层完成。
            if should_wait:
                # 轮询完成事件。
                while not self.layer_load_finished_events[self.current_layer].wait(timeout=10):
                    # 等待期间检查失败。
                    self.kv_recv_thread.raise_if_failed()
                    # 打印长等待日志，便于定位慢层。
                    logger.info("Layerwise %d load not done, keep waiting", self.current_layer)
                # 完成后再次检查失败。
                self.kv_recv_thread.raise_if_failed()
            # 不需要等待时也要释放外部槽位。
            elif self.external_slot_release_waiter is not None:
                # 通知外部（如 MultiConnector）该层槽位可复用。
                self.external_slot_release_waiter(self.current_layer)
            # offload/hybrid 下必须检查加载错误。
            if getattr(self, "layerwise_offload", False) or getattr(self, "block_key_hybrid", False):
                self._check_hybrid_load_errors()
        # 异常路径统一清理。
        except Exception:
            # 确保 abort 事件已置位。
            if hasattr(self, "_layer_load_aborted"):
                # 唤醒所有等待方。
                self._layer_load_aborted.set()
            # hybrid 还要取消 gate。
            if getattr(self, "block_key_hybrid", False):
                # 取消后等待方不会卡在 gate 上。
                load_gate.cancel()
                # Range calls must finish before releasing their get sessions.
                # 排空全部队列。
                with suppress(Exception):
                    # 忽略排空中的次生异常，保留原始错误。
                    self._drain_attention_transfers(full=True)
            # block-key 需要显式结束会话。
            if getattr(self, "use_block_key_layerwise", False):
                # 释放本 step 打开的会话。
                self._data_plane.finish_sessions()
            # 重新抛出原始异常。
            raise
        # 提前尾层保存：最后一层非循环层且有任务时启用。
        if (
            self._enable_early_tail_save
            and self.can_put
            and self.current_layer == num_local - 1
            and self.current_layer not in self._recurrent_layers
            and self.layer_save_tasks[self.current_layer]
        ):
            # 记录当前层。
            layer_id = self.current_layer
            # 在 attention 进入时触发尾层保存。
            load_gate.on_attention_enter = lambda: self._submit_tail_save_at_attention(layer_id)
        # KVPP can observe completion after attention; reset at the next bind.
        # KVPP 需要在 attention 之后观察完成。
        if not self.use_kvpp:
            # 非 KVPP 可以直接在本层结束时清除事件。
            self.layer_load_finished_events[self.current_layer].clear()
        # block-key hybrid 或 KVPP+block-key 需要显式请求完成。
        if (
            getattr(self, "block_key_hybrid", False) or (self.use_kvpp and self.use_block_key_layerwise)
        ) and self.current_layer == self.num_layers - 1:
            # The final model layer can have no reachable load rows. Completion
            # belongs to the whole request, not whichever group happens to end here.
            # 完成属于整个请求，而非恰好在这层结束的组；遍历 last-chunk 请求。
            for req_id in self._current_layerwise_last_chunk_req_ids:
                # 向接收线程报告请求完成。
                self.kv_recv_thread.set_finished_request(req_id)
        # block-key 在中止或最后一层时结束会话。
        if getattr(self, "use_block_key_layerwise", False) and (
            self._layer_load_aborted.is_set() or self.current_layer == self.num_layers - 1
        ):
            # 由数据面统一结束会话。
            self._data_plane.finish_sessions()
        # 纯 load consumer 没有 save hook 推进游标。
        if hasattr(self, "kv_role") and not is_kv_save_role(self.kv_role, getattr(self, "save_decode_cache", False)):
            # 因此在这里推进层游标。
            self.current_layer += 1

    # 保存当前层：提交 PUT 并推进层游标。
    def save_kv_layer(self, connector_metadata: AscendConnectorMetadata) -> None:
        # 本地层数。
        num_local = self._get_num_local_layers()
        # 当前层号。
        layer_id = self.current_layer
        # 越界说明本 step 已完成。
        if layer_id >= num_local:
            return
        # 提交本层任务（内部会去重与记录设备事件）。
        self._submit_layer_save(layer_id)
        # hybrid 需要显式排空发送积压。
        if self.block_key_hybrid:
            # Apply the send backlog policy after this layer's put is enqueued.
            # 避免写落后计算太多。
            self._finish_attention_window()
        # 最后一层且 block-key offload 时等待保存完成。
        if layer_id == num_local - 1 and self.use_block_key_layerwise and self.layerwise_offload:
            # 保证下一步复用 buffer 前数据已写完。
            self._wait_for_final_layer_save(num_local)
        # 推进层游标。
        self.current_layer += 1

    # step 结束时排空保存，并重置下一步的完成事件。
    def _wait_for_final_layer_save(self, num_local: int) -> None:
        """Drain step saves before rearming completion events for the next step."""
        assert self.layer_save_finished_events is not None
        save_finished_events = self.layer_save_finished_events
        # step 栅栏必须排空所有 save，包括前面遗留的 PUT。
        self._drain_attention_transfers(drain_recv=False, full=True)
        # offload 下同时检查加载错误。
        if getattr(self, "layerwise_offload", False):
            self._check_hybrid_load_errors()
        # 逐层清除 save 完成事件。
        for event in save_finished_events[:num_local]:
            # 为下一步重新布防。
            event.clear()
