# =============================================================================
# 【源码阅读导读】AscendStoreConnector：KV Pool 连接器门面
#
# 文件职责：
#   实现 vLLM 的 KVConnectorBase_V1，把 vLLM 的 scheduler/worker 生命周期
#   hook 转发给 BaseKVPoolScheduler / BaseKVPoolWorker，并负责选择后端、
#   选择 layerwise 实现、做 HiSparse 等布局的兼容性校验。
#
# 在整体链路中的位置：
#   scheduler 进程：vLLM 每步调用 get_num_new_matched_tokens ->
#     update_state_after_alloc -> build_connector_meta -> request_finished；
#   worker 进程：register_kv_caches -> start_load_kv -> save_kv_layer /
#     wait_for_save -> get_finished，再回传给 scheduler。
#   本文件只做分流与转发，具体逻辑在 pool_scheduler.py / pool_worker.py。
#
# 阅读顺序 / 关键类：
#   1. __init__：role 决定创建 scheduler 还是 worker；use_layerwise 决定
#      是否使用 Layerwise* 实现；rank0 worker 额外起 LookupKeyServer。
#   2. 文件顶部的 create_kv_pool_scheduler / create_kv_pool_worker 工厂。
#   3. Scheduler Side Methods：命中查询、分配后状态、元数据构建。
#   4. Worker Side Methods：注册、加载、保存、完成轮询。
#   5. AscendStoreKVEvents：多 rank 写入同一 block 的事件 quorum。
#
# 关键概念：
#   - kv_role：kv_producer / kv_consumer / kv_both，决定能否 put、能否 lookup。
#   - can_put：kv_role 允许写或开启 save_decode_cache。
#   - backend：extra_config["backend"]（mooncake / memcache / yuanrong）。
#   - layerwise_data_plane：block_key 或 gva，决定逐层数据面用法。
#
# 注意：
#   - supports_lookahead_block_hashes 固定返回 False，EAGLE 末块裁剪由
#     coordinator 自己处理，不把 lookahead 长度透传到 store/lookup mask。
#   - 本文件不含传输细节；排查命中、保存、线程问题应进入 pool_* 文件。
# =============================================================================

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_events import (
    BlockStored,
    KVCacheEvent,
    KVConnectorKVEvents,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.forward_context import ForwardContext
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionMetadata  # type: ignore
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    get_backend_class,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import DSparkPrefixKeys
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import has_hisparse_cache_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    has_shared_kv_sources,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import (
    LayerwiseKVPoolScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import (
    LayerwiseKVPoolWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import LookupKeyServer
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendStoreKVConnectorWorkerMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import (
    AscendStoreKVConnectorStats,
    AscendStorePromMetrics,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import (
    BaseKVPoolScheduler,
    KVPoolScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker, KVPoolWorker

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorHandshakeMetadata


# 工厂按 use_layerwise 选实现；两者构造签名一致，调用方无须感知具体类。
def create_kv_pool_scheduler(
    vllm_config: VllmConfig, use_layerwise: bool, kv_cache_config: KVCacheConfig | None = None
) -> BaseKVPoolScheduler:
    # 逐层与整块实现共享基类接口，只在这里分流一次。
    scheduler_class = LayerwiseKVPoolScheduler if use_layerwise else KVPoolScheduler
    # kv_cache_config 传入供调度器计算组布局与 block 映射。
    return scheduler_class(vllm_config, use_layerwise, kv_cache_config)


# worker 侧同样分流；kv_cache_config 在 worker 上用于校验 cache 布局是否可传输。
def create_kv_pool_worker(
    vllm_config: VllmConfig,
    use_layerwise: bool,
    kv_cache_config: KVCacheConfig | None = None,
) -> BaseKVPoolWorker:
    # layerwise 的 worker 需要额外的逐层状态机。
    worker_class = LayerwiseKVPoolWorker if use_layerwise else KVPoolWorker
    return worker_class(
        vllm_config,
        use_layerwise,
        kv_cache_config,
    )


# 【阅读提示】KV 事件聚合器：同一逻辑 block 会被多个 rank 写入，
# 只有 count * group_tp_replication_factor >= num_workers 时才对外发布，
# 避免下游事件流提前看到未写完的 prefix。未达 quorum 的事件留到后续 step。
class AscendStoreKVEvents(KVConnectorKVEvents):
    """Publish a logical block once every rank that writes it has reported.

    ``group_tp_replication_factors[group_idx]`` is the number of aggregated
    workers that own other blocks of that group. A block is ready when
    ``count * factor >= num_workers``. The required count is the number of
    ranks that write its keys. Reports that arrive on later steps stay in
    the counter.
    """

    def __init__(
        self,
        num_workers: int,
        group_tp_replication_factors: Sequence[int] = (1,),
    ) -> None:
        # num_workers 是 quorum 基数，0 会让“就绪”条件恒真，必须在构造期拒绝。
        if num_workers <= 0:
            raise ValueError("num_workers must be greater than zero.")
        # factor<=0 会让阈值永远无法满足或失去意义，提前拒绝而不是运行期卡死。
        if not group_tp_replication_factors or any(factor <= 0 for factor in group_tp_replication_factors):
            raise ValueError("TP replication factors must be positive.")
        # Counter 以事件本身为键：同一逻辑 block 被多个 rank 上报时累加成计数。
        self._event_counter: Counter[KVCacheEvent] = Counter()
        # 保存基数，increment_workers 时只在原值上累加。
        self._num_workers = num_workers
        # 转成 tuple 固定下来，避免外部 list 被修改后 quorum 阈值漂移。
        self._group_tp_replication_factors = tuple(group_tp_replication_factors)

    def add_events(self, events: list[KVCacheEvent]) -> None:
        # 只接受列表：单事件误传会被 update 当可迭代对象拆开，导致计数错误。
        if not isinstance(events, list):
            raise TypeError("events must be a list of KVCacheEvent.")
        # 累加而非覆盖，后续 step 的重复上报也会计入。
        self._event_counter.update(events)

    def _replication_factor(self, event: KVCacheEvent) -> int:
        # 非 BlockStored 或未标组的事件按 1 处理，保持与旧事件类型兼容。
        if not isinstance(event, BlockStored) or event.group_idx is None:
            return 1
        # 组索引越界时回退到 1，避免配置不全触发索引异常。
        if event.group_idx < 0 or event.group_idx >= len(self._group_tp_replication_factors):
            return 1
        return self._group_tp_replication_factors[event.group_idx]

    # 一次上报可能代表多个 rank（TP 复制），用 factor 放大计数后再与 worker 总数比较。
    def _is_ready(self, event: KVCacheEvent, count: int) -> bool:
        return count * self._replication_factor(event) >= self._num_workers

    def aggregate(self) -> "AscendStoreKVEvents":
        """Keep partial quorums. Callers publish through pop_common_events."""
        # 不在聚合时丢弃未达标事件：留在计数器里等后续 step，发布交给 pop_common_events。
        return self

    def pop_common_events(self) -> list[KVCacheEvent]:
        """Remove and return events whose block writers have all reported."""
        # 先收集再删除，不能在遍历 Counter 的同时修改它。
        ready = [event for event, count in self._event_counter.items() if self._is_ready(event, count)]
        # 只删除已发布的事件；未达 quorum 的继续留在计数器中。
        for event in ready:
            del self._event_counter[event]
        return ready

    def has_events(self) -> bool:
        return bool(self._event_counter)

    def increment_workers(self, count: int = 1) -> None:
        if count <= 0:
            raise ValueError("count must be positive.")
        # worker 扩容时同步提高 quorum，否则新 rank 的上报永远凑不齐。
        self._num_workers += count

    def get_all_events(self) -> list[KVCacheEvent]:
        # elements() 按计数展开，交给上层合并时不必关心重复次数。
        return list(self._event_counter.elements())

    def get_number_of_workers(self) -> int:
        return self._num_workers

    def clear_events(self) -> None:
        # reset 后清空计数并把基数复位为 1，等待重新 increment 到实际 worker 数。
        self._event_counter.clear()
        self._num_workers = 1

    def __repr__(self) -> str:
        return f"<AscendStoreKVEvents events={self.get_all_events()}>"


class AscendStoreConnector(KVConnectorBase_V1, SupportsHMA):
    @classmethod
    def supports_lookahead_block_hashes(cls, kv_transfer_config: KVTransferConfig) -> bool:
        # AscendStore's external coordinator retains the trailing EAGLE-block
        # drop and prompt-token replay boundaries. It does not propagate the
        # core lookahead length through its store/lookup masks.
        # 返回 False：不承诺 lookahead 语义，避免命中范围与 core 的 mask 计算不一致。
        return False

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        """
        AscendStore requires PIECEWISE CUDA graph mode when layerwise
        operations are enabled.
        """
        # 逐层 load/save 与整图捕获冲突，必须 PIECEWISE；整块模式返回 False 不额外限制。
        return extra_config.get("use_layerwise", False)

    # 【阅读提示】连接器门面：role=SCHEDULER 只创建 BaseKVPoolScheduler，
    # role=WORKER 创建 BaseKVPoolWorker，并在非 layerwise 的 rank0 启动
    # LookupKeyServer 响应 scheduler 的池查询。
    # use_layerwise 决定使用 KVPool* 还是 LayerwiseKVPool* 实现；
    # can_put / backend / layerwise_data_plane 供后续 hook 快速分流。
    def __init__(self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig | None = None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        # 角色决定 put/lookup 能力，后面的 can_put 也由它派生。
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        # 连接器所有开关都集中在 extra_config，下面逐项解析并做互斥校验。
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        if "consumer_is_to_put" in extra_config:
            # 旧键已废弃：直接报错，避免用户以为配置生效而实际被忽略。
            raise ValueError("consumer_is_to_put has been replaced by save_decode_cache")
        if "consumer_is_to_load" in extra_config:
            # 同上：旧键必须显式迁移到 enable_lookup。
            raise ValueError("consumer_is_to_load has been replaced by enable_lookup")
        self.use_layerwise = extra_config.get("use_layerwise", False)
        # decode 实例也写 KV 时使用；与 kv_role 独立，共同决定 can_put。
        self.save_decode_cache = extra_config.get("save_decode_cache", False)
        # 只有逐层模式才能按层插入 attention 预取门控。
        self.supports_attention_prefetch_gate = bool(self.use_layerwise)
        # 统一小写，避免大小写导致查不到后端；未知值等到真正需要时才报错。
        self.backend_name = extra_config.get("backend", "mooncake").lower()
        # HiSparse 复用 Host 页作导入源，对传输语义有额外约束；先集中校验，失败就不创建运行对象。
        if has_hisparse_cache_layout(kv_cache_config):
            # 收集全部不兼容项，最后一次性报给用户，避免逐条试错。
            incompatibilities = []
            if self.use_layerwise or self.kv_role != "kv_both":
                # 依赖整块传输且双向读写；逐层或单向角色都会破坏导入源的生命周期。
                incompatibilities.append("requires whole-block transfers with kv_role=kv_both")
            if not extra_config.get("load_async", False):
                # Host Source 页在接收完成时才发布，必须异步加载才有发布时机。
                # HiSparse publishes imported Host Source pages on receive completion.
                incompatibilities.append("requires load_async=true")
            if extra_config.get("discard_partial_chunks", True) is not True:
                # 只保存完整 block：半块在上传时无法与 Host 页对齐。
                incompatibilities.append("requires discard_partial_chunks=true to save only complete blocks")
            # A one-token prefill chunk may take the decode path. A later
            # prefill PUT can publish that row before the deferred page copy.
            # eager_host_mirror 保证整块保存前 Host 镜像已就绪，否则 PUT 可能早于延迟页拷贝。
            hisparse_config = vllm_config.attention_config.hisparse_config
            if hisparse_config is None or not hisparse_config.eager_host_mirror:
                incompatibilities.append("requires eager_host_mirror=true for all whole-block saves")
            try:
                # 后端也带部署约束（如同机 coloc），校验失败并入不兼容列表统一报错。
                pool_backend_class = get_backend_class(self.backend_name)
                if pool_backend_class is None:
                    raise ValueError(f"unknown pool backend {self.backend_name!r}")
                # 由后端自己判断当前环境是否满足 HiSparse 的同机/资源要求。
                pool_backend_class.validate_hisparse_colocated_config()
            except (ValueError, OSError, NotImplementedError) as error:
                # 只兜住配置与环境类异常；编程错误继续上抛，便于暴露 bug。
                incompatibilities.append(str(error))
            if incompatibilities:
                # 任一条不满足都不能启动，避免运行到一半才出现数据错乱。
                raise ValueError(
                    "HiSparse with AscendStore has incompatible configuration:\n- " + "\n- ".join(incompatibilities)
                )
        # 只有 layerwise 需要后端类来选择数据面；整块模式由 worker 内的存储客户端负责。
        self.backend_class = get_backend_class(self.backend_name) if self.use_layerwise else None
        # 后端声明的数据面类型：block_key（按 block 键）或 gva（全局地址）。
        self.layerwise_data_plane = self.backend_class.layerwise_data_plane if self.backend_class is not None else None
        # block_key 与 gva 的 hook 细节不同，预先算好避免每层重复判断。
        self.use_block_key_layerwise = self.use_layerwise and self.layerwise_data_plane == "block_key"
        # 共享 KV 源（如 MLA 共享层）时一次 load 要覆盖多层，决定是否走 composite 路径。
        self.supports_composite_kv_loads = self.use_layerwise and has_shared_kv_sources(vllm_config)
        # 保存与加载同源，能力保持一致，避免一方向支持另一方向不支持。
        self.supports_composite_kv_saves = self.supports_composite_kv_loads
        # can_put 是写能力唯一判据：producer/both 天然可写；consumer 仅显式 save_decode_cache 才写。
        self.can_put = self.kv_role in ("kv_producer", "kv_both") or self.save_decode_cache

        connector_name = vllm_config.kv_transfer_config.kv_connector
        if connector_name == "MooncakeConnectorStoreV1":
            # 旧类名仍可运行，但提示迁移到 AscendStoreConnector。
            logger.warning(
                "It is recommended to use the AscendStoreConnector, "
                "as the MoonCakeStoreConnector will be removed in the future."
            )

        # 事件聚合器延迟到第一次收到 worker 事件时创建，scheduler 空跑不占资源。
        self._kv_cache_events: AscendStoreKVEvents | None = None
        # 标记本 step 是否真跑过 forward；get_finished 据此决定是否懒初始化存储。
        self._current_step_has_real_forward = False
        # Handle to the (V2) mamba hybrid model state while its per-layer
        # align pre-copy is deferred behind this connector's layerwise loads.
        # mamba/混合模型的逐层状态拷贝句柄，由 prepare_mamba_state_copy 注入。
        self._mamba_state: Any = None
        # 记录已等待完成的物理层号，避免同层多组重复等待。
        self._loaded_layer: int | None = None
        # 逐层模式必须在每层 KV load 完成后立刻拷贝 recurrent state。
        self.requires_mamba_state_copy_after_layer_load = self.use_layerwise
        # Opt in only for synchronous bulk loads, not background retrieval.
        # 整块同步加载在 load 返回后拷贝；后台异步加载不接管，交回调用方。
        self.requires_mamba_state_copy_after_load = not self.use_layerwise and not extra_config.get("load_async", False)

        # 两个角色互斥，只有一个会被创建；hook 内用 assert 保证调用方角色正确。
        self.connector_scheduler: BaseKVPoolScheduler | None = None
        self.connector_worker: BaseKVPoolWorker | None = None
        # 仅在 configure_dspark_prefix_cache 成功后置 True。
        self.dspark_prefix_cache_enabled = False

        if role == KVConnectorRole.SCHEDULER:
            # scheduler 不持有 KV 张量，只负责命中查询、元数据与延迟释放。
            assert kv_cache_config is not None
            self.connector_scheduler = create_kv_pool_scheduler(vllm_config, self.use_layerwise, kv_cache_config)
        else:
            # worker 侧创建执行体；rank0 额外承担查询服务端。
            self.connector_worker = create_kv_pool_worker(
                vllm_config,
                self.use_layerwise,
                kv_cache_config,
            )
            assert self.connector_worker is not None
            if not self.use_layerwise and vllm_config.parallel_config.rank == 0:
                # 只有非 layerwise 的 rank0 起 REP server：client 只认这一条通道，多建会端口冲突。
                self.lookup_server = LookupKeyServer(self.connector_worker, vllm_config)

    def configure_dspark_prefix_cache(self, vllm_config: VllmConfig) -> bool:
        """Opt the SFA DSpark producer into joint external prefix reuse.

        MultiConnector passes the parent config because a store child's config
        alone does not identify its SFA PD sibling. Other serving paths do not
        change their keys or layerwise hook layout.
        """
        # 只有 SFA DSpark 的 layerwise gva producer 需要联动外部前缀缓存。
        if not self.use_layerwise or self.layerwise_data_plane != "gva" or self.kv_role != "kv_producer":
            return False
        # 从配置推导 DSpark 前缀 key 布局；没有对应配置就保持默认行为。
        keys = DSparkPrefixKeys.from_config(vllm_config)
        if keys is None:
            return False
        # 先置位，下面的 scheduler/worker 配置都以此为条件。
        self.dspark_prefix_cache_enabled = True
        if self.connector_scheduler is not None:
            cast(LayerwiseKVPoolScheduler, self.connector_scheduler).dspark_prefix_keys = keys
            # Retain a final prompt block for safe target/auxiliary recompute.
            # 保留最后一个 prompt block，目标/辅助模型重算时才有安全边界。
            self.connector_scheduler.use_eagle = True
        if self.connector_worker is not None:
            # worker 侧注册 draft cache，供 restore/save 使用。
            cast(LayerwiseKVPoolWorker, self.connector_worker).configure_dspark_prefix_cache(keys)
        # 返回 True 表示父连接器应启用联合前缀复用。
        return True

    def restore_dspark_prefix(self, metadata: Any, request_id: str, offset: int, block_ids: Any) -> int:
        # 只有 worker 角色能恢复 draft KV，scheduler 调用属于误用。
        assert self.connector_worker is not None
        # 用 getattr 兼容未启用 DSpark 的 worker（属性可能不存在）。
        cache = getattr(self.connector_worker, "dspark_prefix_cache", None)
        # 按 req_id 在本次 metadata 里找回请求；找不到说明 metadata 与请求不匹配。
        request = next((request for request in metadata.requests if request.req_id == request_id), None)
        if cache is None or request is None:
            # 缺任一侧都无法定位目标 block，直接报错而不是静默跳过。
            raise RuntimeError("DSpark prefix hit has no registered draft cache or load metadata")
        # 把外部命中的 draft KV 恢复到 offset 之后的 block 上。
        return cache.restore(request, offset, block_ids)

    def save_dspark_prefix(self, metadata: Any, request_id: str, through_tokens: int, block_ids: Any) -> None:
        assert self.connector_worker is not None
        cache = getattr(self.connector_worker, "dspark_prefix_cache", None)
        request = next((request for request in metadata.requests if request.req_id == request_id), None)
        # 与 restore 对称，但保存不是正确性关键路径：缺失时静默跳过。
        if cache is not None and request is not None:
            cache.save(request, through_tokens, block_ids)

    def shutdown(self):
        """Stop store users before closing the backend's native resources."""
        try:
            if self.connector_scheduler is not None:
                # 先关 client 再关 store_scheduler：client 可能仍引用后端连接。
                client = self.connector_scheduler.client
                try:
                    if client is not None:
                        client.close()
                finally:
                    # 即使 client.close 抛错也要释放 store 侧资源。
                    self.connector_scheduler.store_scheduler.close()
        finally:
            # 无论上面成败，lookup server 与 worker 都必须关闭，最后交给基类清理。
            if hasattr(self, "lookup_server"):
                self.lookup_server.close()
            if self.connector_worker is not None:
                self.connector_worker.shutdown()
            super().shutdown()

    ############################################################
    # Scheduler Side Methods
    ############################################################

    def set_xfer_handshake_metadata_pp_aware(
        self,
        metadata: dict[tuple[int, int], "KVConnectorHandshakeMetadata"],
    ) -> None:
        """Ignore P/D handshake metadata because AscendStore handles PP via pool keys."""
        # 不使用 P/D 握手元数据：PP 信息已编码进 pool key，这里无需任何处理。
        pass

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int, bool]:
        # 转发给 scheduler：返回（可复用 token 数, 是否异步加载），core 据此跳过部分 prefill。
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        # core 分配 block 后回调，scheduler 把池命中映射到具体 block 并登记异步加载。
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        # 汇总本 step 的 load/save 计划产出 metadata，worker 侧按同一结构解析。
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        # 整块保存的 block 不在这里延迟释放：交给 InFlightSaveBlockTracker 达 quorum 后处理。
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        # HMA 多组版本：按组分别收尾，避免跨组 block 释放错位。
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished_all_groups(request, block_ids)

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        assert self.connector_scheduler is not None
        # layerwise 不支持 partial tail offload，直接拒绝；整块模式交给 scheduler 登记。
        if self.connector_scheduler.use_layerwise:
            return False
        return self.connector_scheduler.register_finished_partial_tail(request, block_ids, partial_tail_offloads)

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """
        Update KVConnector state from worker-side connectors output.

        Args:
            connector_output (KVConnectorOutput): the worker-side connectors output.
        """
        if self.connector_scheduler is not None:
            # scheduler 侧消费 worker 上报：完成事件用于释放钉住的 block。
            self.connector_scheduler.update_connector_output(connector_output)

        # Get the KV events
        kv_cache_events = connector_output.kv_cache_events
        # 只有 worker 侧产物才带事件；非本连接器的事件类型直接忽略，避免污染计数。
        if not kv_cache_events or not isinstance(kv_cache_events, AscendStoreKVEvents):
            return

        if self._kv_cache_events is None:
            # 首个批次直接接管对象，保留其 num_workers 基数。
            self._kv_cache_events = kv_cache_events
        else:
            # The retained object already counted every worker. Adding the next
            # step's worker count would raise the quorum on every poll.
            # 后续批次只并入事件，不能累加 worker 数——否则 quorum 每步抬高，事件永远发不出去。
            self._kv_cache_events.add_events(kv_cache_events.get_all_events())

    def take_events(self) -> Iterable["KVCacheEvent"]:
        """Yield blocks whose writers have all reported, and keep the rest."""
        # 只交出已达 quorum 的事件；未达的留在聚合器里等后续上报。
        if self._kv_cache_events is not None:
            # pop 会同时移出已就绪事件，未就绪的继续计数。
            ready = self._kv_cache_events.pop_common_events()
            if not self._kv_cache_events.has_events():
                # 清空后释放引用，避免长期持有空聚合器。
                self._kv_cache_events = None
            # 惰性产出，调用方可以边消费边处理。
            yield from ready

    ############################################################
    # Worker Side Methods
    ############################################################
    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]) -> bool:
        """Pure forwarder: the layerwise transfer gate is evaluated by the worker.

        The connector must not derive the gate itself — the copy here was
        dropped by #14465 while this method still read it (crashing
        MultiConnector init), and restored by #15291. Gating at the
        data-plane consumer, where the flag is already derived, makes that
        class of regression structurally impossible and supersedes the
        connector-side flag entirely.
        """
        # 只做转发：gate 条件由 worker 在数据面消费时判定，connector 不重复推导。
        if self.connector_worker is None:
            # scheduler 角色没有 worker，返回 False 表示不支持该能力。
            return False
        return self.connector_worker.set_external_slot_release_waiter(waiter)

    # 【阅读提示】worker 侧注册入口：把模型 KV cache 张量交给 worker。
    # 地址/stride 计算、BufferDescriptor 注册与收发线程启动都在
    # BaseKVPoolWorker._register_kv_caches 中完成，此处只做纯转发。
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        # 同步注册：返回后 worker 已能按 metadata 发起传输，无需再等待。
        self.connector_worker.register_kv_caches(kv_caches)

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        """Fence the previous save before this step can reuse KV blocks.

        This hook is temporarily reused for deferred KV cache save
        synchronization and will be replaced by a dedicated mechanism.
        """
        assert self.connector_worker is not None
        # 抢占会让 block 立刻复用，必须先等上一次 save 读完，否则会读到被覆盖的数据。
        self.connector_worker.wait_for_previous_save()

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        # 基类保存 metadata，后续 _get_connector_metadata 从这里取。
        super().bind_connector_metadata(connector_metadata)
        if self.use_layerwise:
            assert self.connector_worker is not None
            # Layerwise hooks need this step's tasks before target forward.
            # If scheduler_output.has_sync_kv_loads is False (e.g. save-only
            # steps), V1 calls start_load_kv after target forward, before MTP.
            # Target hooks have advanced current_layer by then, so preparing
            # the step there would reset the current layer before MTP.
            # 新 step 重置层游标，否则上一步的层号会让本步误判已加载。
            self._loaded_layer = None
            # 提前装载任务：若拖到 start_load_kv 再准备，target hook 已推进 current_layer，会被重置。
            cast(LayerwiseKVPoolWorker, self.connector_worker).prepare_layerwise_step(connector_metadata)

    # 【阅读提示】每个 step 的加载入口：worker 按 metadata 中的 LoadSpec
    # 同步 get，或投递到接收线程（load_async 时）。
    # 这里同时记录本 step 是否有真实 forward，供 get_finished 懒初始化后端存储。
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        # metadata 在上一步 bind，含每个请求的 LoadSpec 与 save 范围。
        metadata = self._get_connector_metadata()
        # 只有真实 forward 才需要懒初始化后端；空跑 step 不应触碰存储。
        self._current_step_has_real_forward = forward_context is not None
        # 打印逐请求的加载决策，便于排查“命中但没加载”。
        logger.debug(
            "KV pool connector start_load_kv metadata_requests=%d specs=%s",
            len(metadata.requests),
            [
                (
                    request.req_id,  # 请求 id
                    None if request.load_spec is None else request.load_spec.can_load,
                    # 本地 HBM 已缓存 token 数
                    None if request.load_spec is None else request.load_spec.vllm_cached_tokens,
                    # 池侧可加载 token 数
                    None if request.load_spec is None else request.load_spec.kvpool_cached_tokens,
                )
                for request in metadata.requests
            ],
        )
        # 整块模式同步 get 或投递接收线程；layerwise 只登记，真正等待在 wait_for_layer_load。
        self.connector_worker.start_load_kv(metadata)

    def wait_for_layer_load_ready(self, layer_name: str) -> None:
        """Let KVPP observe a layer's loads without advancing attention hooks."""
        # 整块模式没有逐层概念，直接返回。
        if not self.use_layerwise:
            return
        assert self.connector_worker is not None
        cast(LayerwiseKVPoolWorker, self.connector_worker).wait_for_layer_load_ready(layer_name)

    def finish_forward(self) -> None:
        # layerwise 在 target forward 结束后补加载 DFlash draft 层——它们不在 target 图内。
        if self.use_layerwise and self.has_connector_metadata():
            assert self.connector_worker is not None
            cast(LayerwiseKVPoolWorker, self.connector_worker).load_dflash_draft_kv()

    def wait_for_layer_load(self, layer_name: str) -> None:
        # 整块模式不逐层等待，直接返回。
        if not self.use_layerwise:
            return
        assert self.connector_worker is not None
        worker = cast(LayerwiseKVPoolWorker, self.connector_worker)
        # layer_name 可能带前缀，转成物理层号才能与 draft 索引、已加载层比较。
        layer = worker._extract_physical_layer_index(layer_name)
        # draft 层由 finish_forward 单独加载，这里跳过。
        if layer in getattr(worker, "dflash_draft_layer_indices", ()):
            return
        # PLE and attention can share one physical layer. Load its groups once,
        # then let each cache owner copy its own recurrent state before use.
        # 同层只等一次：多个 cache owner 各自负责自己的状态拷贝。
        if self._loaded_layer != layer:
            worker.wait_for_layer_load()
            self._loaded_layer = layer
        # Mamba state copy must run AFTER this layer's load finishes,
        # otherwise the copy would race with the in-flight layerwise load and
        # read half-loaded state. The model state no-ops for non-mamba layers
        # and for layers whose copy already ran.
        # mamba 状态拷贝必须在本层 load 完成后，否则会读到半加载的 conv/ssm state。
        if self._mamba_state is not None:
            self._mamba_state.do_mamba_copy_for_layer(layer_name)

    def prepare_mamba_state_copy(self, mamba_state_or_copy_bufs) -> bool:
        """Take over the mamba align pre-copy for this step.

        Each layer's copy is executed from :meth:`wait_for_layer_load` right
        after that layer's KV load (conv/ssm state included) completes.
        """
        # 只有逐层模式接管；其他模式返回 False，表示调用方自己拷贝。
        if not self.requires_mamba_state_copy_after_layer_load:
            return False
        # 接口不匹配直接报错，避免运行到一半才发现无法逐层拷贝。
        if not hasattr(mamba_state_or_copy_bufs, "do_mamba_copy_for_layer"):
            raise TypeError(
                "prepare_mamba_state_copy expects a mamba hybrid model state with "
                f"do_mamba_copy_for_layer, got {type(mamba_state_or_copy_bufs).__name__}"
            )
        # 保存句柄，后续每层 wait_for_layer_load 回调它。
        self._mamba_state = mamba_state_or_copy_bufs
        return True

    def finish_mamba_state_copy(self) -> None:
        # step 结束清除句柄，防止下一 step 误用已失效的 model state。
        self._mamba_state = None

    def save_kv_layer(
        self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: "AttentionMetadata", **kwargs
    ) -> None:
        # 整块模式不走逐层保存，保存由 wait_for_save 统一触发。
        if not self.use_layerwise:
            return

        if not self.can_put:
            # A load-only consumer does not publish KV.
            # 只读 consumer 没有写权限，即使 core 调到逐层 hook 也不发布。
            return
        assert self.connector_worker is not None
        worker = cast(LayerwiseKVPoolWorker, self.connector_worker)
        # 同样是物理层号，用于过滤 draft 层。
        layer = worker._extract_physical_layer_index(layer_name)
        # draft 层留给 wait_for_save 阶段统一保存，避免重复 put。
        if layer not in getattr(worker, "dflash_draft_layer_indices", ()):
            # 每个物理层调一次，worker 内部按 metadata 决定该层是否真要写。
            worker.save_kv_layer(self._get_connector_metadata())

    def has_pending_bulk_save(self) -> bool:
        """Let the parent order Host mirroring before this connector's save hook."""
        # 存在整块保存时，父连接器要先完成 Host 镜像，再调本 connector 的保存 hook。
        return (
            self.can_put
            and not self.use_layerwise
            and any(request.can_save for request in self._get_connector_metadata().requests)
        )

    # 【阅读提示】保存入口：layerwise 在这里收尾逐层 save（含 DFlash draft KV），
    # 整块模式把 can_save 的请求交给 KVCacheStoreSendingThread。
    # 只有 can_put（producer/both 或 save_decode_cache）才需要等待保存。
    def wait_for_save(self):
        if not self.can_put:
            # A load-only consumer has no store thread to wait for.
            # 没有写权限就没有 store 线程可等。
            return

        if self.use_layerwise:
            assert self.connector_worker is not None
            worker = cast(LayerwiseKVPoolWorker, self.connector_worker)
            if self.has_connector_metadata():
                # 只有绑定过 metadata 才有本 step 的任务；补保存 DFlash draft KV。
                worker.save_dflash_draft_kv(self._get_connector_metadata())
            # 逐层数据已在 save_kv_layer 发出，这里只做 draft 收尾。
            return

        assert self.connector_worker is not None
        # 整块模式阻塞等待发送线程把本 step 的 can_save 请求全部写完。
        cast(KVPoolWorker, self.connector_worker).wait_for_save(self._get_connector_metadata())

    def drain_queued_saves(self) -> None:
        worker = self.connector_worker
        # 用 getattr 探测能力：只有带队列的实现才需要 drain，不对 layerwise 强制要求。
        drain = getattr(worker, "drain_queued_saves", None)
        if drain is not None:
            drain()

    # 【阅读提示】轮询完成集合，返回 (done_sending, done_recving)。
    # 整块保存的 block 不在 request_finished 阶段延迟释放，而由 scheduler 侧
    # InFlightSaveBlockTracker 依据各 worker 上报的 completed_events 达 quorum 后释放。
    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Get the finished recving and sending requests."""
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        if self._current_step_has_real_forward:
            # 第一次真实 forward 后才初始化存储客户端，避免空跑 step 提前建连。
            try:
                self.connector_worker.m_store.ensure_initialized()
            finally:
                # 无论初始化成败都清标记，避免每步重试。
                self._current_step_has_real_forward = False
        # 返回 (done_sending, done_recving)，scheduler 用它推进延迟释放与请求收尾。
        done_sending, done_recving = self.connector_worker.get_finished(finished_req_ids, metadata)
        return done_sending, done_recving

    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        # 复用 get_finished 的轮询结果，并附加失败请求，供 core 决定重算还是报错。
        done_sending, done_recving = self.get_finished(finished_req_ids)
        assert self.connector_worker is not None
        failed = self.connector_worker.get_failed_requests()
        return KVConnectorTransferResults(
            finished_sending=done_sending, finished_recving=done_recving, failed_recving=failed
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return KV block IDs that failed to load on the worker."""
        assert self.connector_worker is not None
        # 把加载失败的 block 上报 core，触发重算或重新分配。
        return self.connector_worker.get_block_ids_with_load_errors()

    def get_kv_connector_kv_cache_events(self) -> AscendStoreKVEvents | None:
        """Return this poll's events, including an empty batch.

        An empty batch still counts this worker toward the block quorum.
        Workers that cannot publish events stay out of that count.
        """
        assert self.connector_worker is not None
        worker = self.connector_worker
        # 未开启事件或没有发送线程的 worker 不参与 quorum：返回 None，而不是发空批。
        if not getattr(worker, "enable_kv_events", False) or getattr(worker, "kv_send_thread", None) is None:
            return None
        factors = getattr(worker, "group_tp_replication_factors", (1,))
        if not isinstance(factors, tuple) or not factors:
            # 类型异常时按全 1 处理，保证 quorum 仍可计算。
            factors = (1,)
        # 每个 worker 先以 1 为基数创建；scheduler 汇总时再 increment 到全局 worker 数。
        events = AscendStoreKVEvents(num_workers=1, group_tp_replication_factors=factors)
        # 把本 step 产出的事件装进批；空批也会被计数一次，表示该 worker 已上报。
        events.add_events(list(worker.get_kv_events()))
        return events

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        assert self.connector_scheduler is not None
        # scheduler 需要 block_pool 才能 touch/free 保存中的 block。
        self.connector_scheduler.bind_gpu_block_pool(gpu_block_pool)

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        assert self.connector_scheduler is not None
        # 基类与 scheduler 都要持有 manager：前者用于通用查询，后者用于 block 表。
        self.connector_scheduler.bind_kv_cache_manager(kv_cache_manager)

    def reset_cache(self) -> bool | None:
        """Drop external Mooncake KV after a prefix-cache reset.

        Scheduler only. Drains the rank-0 send queue, then ``remove_all``
        on the Mooncake master. Caller must pause generation first so no
        new puts are enqueued during the drain. Worker role returns None.
        Mooncake layerwise is unsupported and returns False. Other backends
        keep the base-class "not implemented" result of None.
        """
        # worker 角色没有池控制权，返回 None 表示不处理。
        if self.role != KVConnectorRole.SCHEDULER:
            return None
        # 只有 mooncake 实现了 remove_all；其他后端保持基类的未实现语义。
        if self.backend_name != "mooncake":
            return None
        if self.use_layerwise:
            # 逐层模式的池句柄分散在 worker，scheduler 无法安全 drain，明确返回 False。
            logger.error("AscendStoreConnector reset_cache does not support Mooncake layerwise.")
            return False
        assert self.connector_scheduler is not None
        # 清掉旧命中，避免 reset 后仍按过期 LoadSpec 加载。
        self.connector_scheduler.load_specs.clear()
        # 半成品 quorum 一并作废，reset 后重新计数。
        self._kv_cache_events = None
        # 经 LookupKeyClient 的 RESET 通道让 rank0 drain 队列并 remove_all。
        return self.connector_scheduler.reset_store()

    def build_connector_worker_meta(self) -> AscendStoreKVConnectorWorkerMetadata | None:
        assert self.connector_worker is not None
        # 聚合 worker 侧完成/失败信息，随 KVConnectorOutput 回传 scheduler。
        return self.connector_worker.build_connector_worker_meta()

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        # scheduler 角色没有 worker 统计，返回 None。
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_stats()

    @classmethod
    def build_kv_connector_stats(cls, data: dict[str, Any] | None = None) -> KVConnectorStats:
        # 按 vLLM metrics 框架约定从 dict 反序列化统计对象。
        return AscendStoreKVConnectorStats(data=data or {})

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        # 构造 Prometheus 指标对象，label 由框架传入。
        return AscendStorePromMetrics(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )

    def has_pending_push_work(self) -> bool:
        # 供父连接器判断是否还有 push 未完成，避免提前释放或 shutdown。
        return bool(self.connector_scheduler and self.connector_scheduler.has_pending_push_work())
