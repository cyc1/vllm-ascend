# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Mooncake connector facades.

The connector classes in this module bridge vLLM's KV connector interface to
the scheduler-side and worker-side Mooncake implementations. Transfer and
scheduling details belong in those implementations rather than in this facade.

``MooncakeConnector`` remains an alias for the pull-based connector.
``MooncakeConnectorV2`` selects pull or layerwise push from extra configuration.
"""

# =============================================================================
# 【源码阅读导读】Mooncake V2 连接器门面
#
# 文件职责：
#   vLLM KVConnectorBase_V1 与 Mooncake scheduler/worker 实现之间的薄门面。
#   MooncakeConnectorV2 按 use_layerwise 自动选择 Pull 或 Push；
#   MooncakePullConnector / MooncakePushConnector 也可显式使用。
#
# 在整体链路中的位置：
#   kv_transfer/__init__.py 注册
#     -> MooncakeConnectorV2.__new__ 选择具体门面
#     -> 门面把钩子转发给 base_scheduler.py / base_worker.py 及 pull/push 实现。
#
# 阅读顺序 / 关键类：
#   1. MooncakeBaseConnector：统一的 scheduler/worker 转发；
#   2. MooncakePullConnector：D 主动 READ 的 Pull 模式；
#   3. MooncakePushConnector：D 先分配、P 按层 WRITE 的 Push 模式；
#   4. MooncakeConnectorV2.__new__：配置到具体门面的分派。
#
# 关键概念：
#   - HND layout：非 MLA 模型使用 HND，避免 D2D 传输前重排；
#   - handshake metadata：worker 注册 KV 后发布的地址/端口表；
#   - transfer_backend=memfabric：切换 GlobalMemfabricTE。
#
# 注意：
#   - 门面本身不做地址计算，真正的传输在 pull_worker/push_worker；
#   - MooncakeConnector 是 MooncakePullConnector 的向后兼容别名。
# =============================================================================

# 标准库导入：Mapping 用于握手元数据入参，TYPE_CHECKING/Any 用于前向引用与透传参数
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

# 第三方与 vLLM 上游导入：torch 张量、KV 传输配置、连接器基类与指标基类
import torch
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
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
from vllm.logger import logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput

# 本仓库导入：base 层提供 scheduler/worker 的公共实现，metadata 提供 step 级元数据
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    MooncakeBaseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import (
    MooncakeBaseConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
)
# Pull 模式的 scheduler/worker 实现，以及 memfabric 变体的 worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import (
    MooncakePullConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
    _MemFabricPullWorker,
)
# Push（layerwise）模式的 scheduler/worker 实现
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_scheduler import MooncakePushConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import MooncakePushConnectorWorker
# 统计与 Prometheus 指标实现
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import (
    MooncakeKVConnectorStats,
    MooncakePromMetrics,
)

# 仅类型检查时导入：避免运行时为这些上游类型引入额外依赖/循环导入
if TYPE_CHECKING:
    # 前向传播上下文，start_load_kv 的入参
    from vllm.forward_context import ForwardContext
    # 注意力元数据，save_kv_layer 的入参
    from vllm.v1.attention.backend import AttentionMetadata
    # KV cache block 管理器，update_state_after_alloc 的入参
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    # KV cache 结构配置，注册与初始化时使用
    from vllm.v1.kv_cache_interface import KVCacheConfig
    # 请求对象，scheduler 侧各钩子的入参
    from vllm.v1.request import Request


# 判断是否应使用 GlobalMemfabricTE 后端：必须同时满足连接器名与 extra_config 两项条件
def _uses_memfabric(transfer: KVTransferConfig) -> bool:
    # 取附加配置；为 None 时退回空字典，便于后续安全取值
    extra_config = transfer.kv_connector_extra_config or {}
    # 只有 V2 连接器且显式声明 transfer_backend=memfabric 才走 memfabric 实现
    return transfer.kv_connector == "MooncakeConnectorV2" and extra_config.get("transfer_backend") == "memfabric"


# 【阅读提示】V2 的统一门面：scheduler 侧持有 connector_scheduler，
# worker 侧持有 connector_worker；门面只做转发，真正的逻辑在 base_*/pull_*/push_*。
class MooncakeBaseConnector(KVConnectorBase_V1, SupportsHMA):
    """Common facade for the Mooncake scheduler and worker implementations."""

    # 声明支持“同一请求不同 group 命中不同长度”的发散式本地命中
    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        # Mooncake 按 group 独立记录 block，因此始终支持发散命中
        return True

    # 保存公共配置，并预留 scheduler/worker 两个实现位的挂载点
    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        # 交给 vLLM 基类保存 vllm_config、role 等公共状态
        super().__init__(vllm_config, role, kv_cache_config)
        # KV 传输配置是必需项，缺失说明没有启用 KV connector
        assert vllm_config.kv_transfer_config is not None
        # engine_id 是 P/D 互相寻址的标识，必须显式配置
        assert vllm_config.kv_transfer_config.engine_id is not None

        # 记录本 engine 的唯一标识，后续传给 scheduler/worker 实现
        self.engine_id: EngineId = vllm_config.kv_transfer_config.engine_id
        # 保存 KV cache 结构配置（block 数、group、hisparse 等参数来源）
        self.kv_cache_config = kv_cache_config
        # 保存 KV 传输配置（角色、后端、extra_config 的来源）
        self.kv_transfer_config = vllm_config.kv_transfer_config
        # scheduler 侧实现对象，由子类按 role 创建；None 表示当前进程不是 scheduler
        self.connector_scheduler: MooncakeBaseConnectorScheduler | None = None
        # worker 侧实现对象，由子类按 role 创建；None 表示当前进程不是 worker
        self.connector_worker: MooncakeBaseConnectorWorker | None = None

    # 关闭资源：只处理 scheduler 侧（worker 侧由子类各自实现）
    def shutdown(self) -> None:
        # 只有 scheduler 进程才持有该对象，存在则调用其 shutdown
        if self.connector_scheduler is not None:
            # 关闭 scheduler 侧的元数据线程/连接
            self.connector_scheduler.shutdown()

    # 【阅读提示】非 MLA 模型返回 HND，让 KV cache 的物理布局与传输布局一致，
    # 避免 D2D 传输前做一次昂贵的 reformat；MLA 没有独立 head 维，返回 None。
    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        """Use HND to avoid reformatting KV cache before D2D transfer."""
        # 没有 model config 时无法判断是否 MLA，只能回退到 vLLM 默认布局
        if vllm_config.model_config is None:
            # 只告警一次，避免每个 engine 重复刷日志
            logger.warning_once(
                "Unable to detect the current vLLM model config; falling back to the default KV cache layout."
            )
            # 返回 None 表示沿用 vLLM 默认的 KV cache 布局
            return None

        # MLA 模型的 KV cache 没有独立 head 维，HND 与 NHD 的差异无意义
        if vllm_config.model_config.use_mla:
            # MLA has no separate head dimension, so HND versus NHD does not
            # affect its transfer layout.
            return None

        # 非 MLA 模型统一设为 HND，使物理布局与 D2D 传输布局一致
        logger.info_once("MooncakeConnector is setting the KV cache layout to HND for direct D2D transfer.")
        # 返回 HND，vLLM 会据此分配 KV cache
        return "HND"

    # 告诉 vLLM 哪些 KV cache group 由传输恢复（用于 skip_zeroing 与 SWA 重放检查）
    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        # vLLM main's scheduler uses this for skip_zeroing_group_ids and for
        # the DSV4.1 SWA replay-window check; a P/D transfer restores the
        # request's own blocks, i.e. every transfer group.
        return self._kv_cache_config.transfer_group_ids

    # 查询该请求能从远端命中的 token 数（Pull 模式的调度入口）
    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int | None, bool]:
        # 防御性断言：scheduler 侧门面必须先建好 connector_scheduler
        assert self.connector_scheduler is not None
        # 转发给 scheduler 实现，返回 (可复用 token 数, 是否异步)
        return self.connector_scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    # 在 block 分配完成后记录本次外部 token 数，供后续 build_connector_meta 使用
    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        # 防御性断言：只有 scheduler 进程会调用该钩子
        assert self.connector_scheduler is not None
        # 转发给 scheduler 实现更新请求状态
        self.connector_scheduler.update_state_after_alloc(request, blocks, num_external_tokens)

    # 构建本 step 下发给 worker 的元数据
    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        # 防御性断言：scheduler 未初始化时不能构建元数据
        assert self.connector_scheduler is not None
        # 由 scheduler 实现把待传请求打包成 MooncakeConnectorMetadata
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    # 新请求进入调度时通知 scheduler 侧（用于登记请求/统计）
    def on_new_request(self, request: "Request") -> None:
        # 防御性断言：scheduler 侧对象必须存在
        assert self.connector_scheduler is not None
        # 转发新请求事件
        self.connector_scheduler.on_new_request(request)

    # 消费 worker 回传的连接器输出（主要用于请求完成/错误回收）
    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        # 防御性断言：scheduler 侧对象必须存在
        assert self.connector_scheduler is not None
        # 转发 vLLM 的连接器输出给 scheduler 实现
        self.connector_scheduler.update_connector_output(connector_output)

    # 请求结束时上报：返回 (是否异步完成, 需要回传给请求的 KV 传输参数)
    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        # 防御性断言：scheduler 侧对象必须存在
        assert self.connector_scheduler is not None
        # 单 group 的 block_id 包装成单元素元组后统一处理
        return self.connector_scheduler.request_finished(request, (block_ids,))

    # 多 group 版本的请求结束上报，直接透传嵌套 block_id
    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        # 防御性断言：scheduler 侧对象必须存在
        assert self.connector_scheduler is not None
        # 原样转发多 group block_id 给 scheduler 实现
        return self.connector_scheduler.request_finished(request, block_ids)

    # 接收 worker 注册的握手元数据（vLLM 标准钩子）
    def set_xfer_handshake_metadata(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> None:
        """Set worker handshake metadata on the scheduler."""
        # 防御性断言：只有 scheduler 进程会收到该回调
        assert self.connector_scheduler is not None
        # 转发给 scheduler 实现保存/合并元数据
        self.connector_scheduler.set_xfer_handshake_metadata(metadata)

    # 接收 PP 感知的握手元数据（多 PP rank 场景使用）
    def set_xfer_handshake_metadata_pp_aware(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> None:
        """Set PP-aware worker handshake metadata on the scheduler."""
        # 防御性断言：只有 scheduler 进程会收到该回调
        assert self.connector_scheduler is not None
        # 走 worker 来源的合并入口，按 PP/PCP/TP 拓扑组织元数据
        self.connector_scheduler.set_xfer_handshake_metadata_from_workers(metadata)

    ############################################################
    # Worker-side methods
    ############################################################

    # worker 注册 KV cache 张量地址，是发布握手元数据的前提
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        # 防御性断言：worker 侧对象必须存在
        assert self.connector_worker is not None
        # 转发给 worker 实现，记录各层 cache 的基址/形状并生成握手元数据
        self.connector_worker.register_kv_caches(kv_caches)

    # 查询已完成收发的请求集合（vLLM 在每个 step 末调用）
    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Return requests whose receive and send operations have finished."""
        # 防御性断言：worker 侧对象必须存在
        assert self.connector_worker is not None
        # 返回 (接收完成集合, 发送完成集合)；finished_req_ids 由 worker 内部自行跟踪
        return self.connector_worker.get_finished()

    # 获取更细粒度的传输结果（成功/失败/部分完成），供新版本 vLLM 使用
    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        # 防御性断言：worker 侧对象必须存在
        assert self.connector_worker is not None
        # 转发给 worker 实现构造传输结果
        return self.connector_worker.get_transfer_results()

    # 返回加载失败的 block id，供 scheduler 做降级重算
    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return block IDs whose Mooncake KV load failed."""
        # 防御性断言：worker 侧对象必须存在
        assert self.connector_worker is not None
        # 由 worker 实现汇总失败的 block id
        return self.connector_worker.get_block_ids_with_load_errors()

    # 获取连接器统计对象；worker 未初始化时返回 None 让上层跳过上报
    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        # 非 worker 进程没有统计来源，直接返回 None
        if self.connector_worker is None:
            # 返回 None 表示本进程不产出统计
            return None
        # 由 worker 实现汇总本 step 的统计
        return self.connector_worker.get_kv_connector_stats()

    # vLLM 反序列化统计时调用：用原始字典重建 Mooncake 统计对象
    @classmethod
    def build_kv_connector_stats(cls, data: dict[str, Any] | None = None) -> KVConnectorStats:
        # data 为空时传空字典，避免构造函数内部再判空
        return MooncakeKVConnectorStats(data=data or {})

    # 构建 Prometheus 指标代理对象，把传输计数/延迟暴露为监控指标
    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        # 使用 Mooncake 专属的指标实现，其余参数原样透传
        return MooncakePromMetrics(vllm_config, metric_types, labelnames, per_engine_labelvalues)

    # 开始加载 KV：把 step 级元数据交给 worker 触发实际传输
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        # 防御性断言：worker 侧对象必须存在
        assert self.connector_worker is not None
        # 确认元数据类型正确，避免把别的连接器元数据误传进来
        assert isinstance(self._connector_metadata, MooncakeConnectorMetadata)
        # 由 worker 实现按元数据发起 Pull/Push 传输
        self.connector_worker.start_load_kv(self._connector_metadata)

    # 空实现：Mooncake 不做逐层加载，因此无需等待
    def wait_for_layer_load(self, layer_name: str) -> None:
        """MooncakeConnector does not load KV cache layer by layer."""

    # 空实现：KV 保存由 Pull/Push worker 内部处理，门面不介入
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        """MooncakeConnector does not save KV cache explicitly."""

    # 空实现：保存已在 start_load_kv 中同步完成，这里无需额外等待
    def wait_for_save(self) -> None:
        """MooncakeConnector does not save KV cache explicitly."""

    # 返回本 worker 的带外握手元数据，供 scheduler 汇总后广播给对端
    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """Return this worker's out-of-band transfer handshake metadata."""
        # 防御性断言：worker 侧对象必须存在
        assert self.connector_worker is not None
        # 由 worker 实现返回其地址/端口表
        return self.connector_worker.get_handshake_metadata()


# 【阅读提示】Pull 门面：D 侧 scheduler/worker 会创建接收线程；
# 如果 transfer_backend=memfabric，worker 切换为 _MemFabricPullWorker。
class MooncakePullConnector(MooncakeBaseConnector):
    """Pull-based Mooncake KV transfer connector."""

    # 按 role 创建 Pull 模式的 scheduler 或 worker
    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        # 先完成基类公共字段的初始化
        super().__init__(vllm_config, role, kv_cache_config)

        # scheduler 进程创建 Pull scheduler（负责元数据查询与下发）
        if role == KVConnectorRole.SCHEDULER:
            # 创建并挂载 scheduler 实现
            self.connector_scheduler = self._create_scheduler(vllm_config, kv_cache_config)
        # worker 进程创建 Pull worker（真正发起 READ）
        elif role == KVConnectorRole.WORKER:
            # 创建并挂载 worker 实现
            self.connector_worker = self._create_worker(vllm_config, kv_cache_config)
        # 其他角色（例如未定义的新枚举）视为配置错误
        else:
            # 直接报错，避免静默地什么都不创建
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    # 构造 Pull scheduler，engine_id 转为字符串以匹配实现签名
    def _create_scheduler(
        self, vllm_config: VllmConfig, kv_cache_config: "KVCacheConfig"
    ) -> MooncakePullConnectorScheduler:
        # 返回 Pull 模式 scheduler 实现
        return MooncakePullConnectorScheduler(vllm_config, str(self.engine_id), kv_cache_config)

    # 构造 Pull worker，并按后端在 memfabric 与原版之间选择
    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: "KVCacheConfig") -> MooncakePullConnectorWorker:
        # 取 KV 传输配置用于判断后端类型
        transfer = vllm_config.kv_transfer_config
        # 配置必须存在，否则无法决定实现
        assert transfer is not None
        # memfabric 后端需要专用 worker（走 GlobalMemfabricTE）
        if _uses_memfabric(transfer):
            # 返回 memfabric 版 Pull worker
            return _MemFabricPullWorker(vllm_config, str(self.engine_id), kv_cache_config)
        # 默认返回基于 Mooncake TE 的 Pull worker
        return MooncakePullConnectorWorker(vllm_config, str(self.engine_id), kv_cache_config)


# 【阅读提示】Push 门面：requires_full_blocks_on_update_after_alloc=True，
# 因为 P 需要看到 D 的完整 block 表；save_kv_layer/wait_for_save 直接驱动层推 worker。
class MooncakePushConnector(MooncakeBaseConnector):
    """Layerwise Push facade with role-specific initialization."""

    # P 需要完整的 D block 表才能算出写入地址，故要求传完整 block
    requires_full_blocks_on_update_after_alloc = True
    # 支持一次保存覆盖多个 KV cache group（composite save）
    supports_composite_kv_saves = True

    # 按 role 创建 Push 模式的 scheduler 或 worker，并记录本端是否为 producer
    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        # 先完成基类公共字段的初始化
        super().__init__(vllm_config, role, kv_cache_config)

        # 取 KV 传输配置判断本端角色（P 还是 D）
        transfer_config = vllm_config.kv_transfer_config
        # 配置必须存在，否则无法判断 producer/consumer
        assert transfer_config is not None
        # 记录本端是否为 KV producer（P 侧为 True，D 侧为 False）
        self.is_producer = transfer_config.is_kv_producer
        # scheduler 进程创建 Push scheduler（负责 D 侧分配快照与 P 侧 chunk 下发）
        if role == KVConnectorRole.SCHEDULER:
            # 创建并挂载 Push scheduler 实现
            self.connector_scheduler = MooncakePushConnectorScheduler(vllm_config, str(self.engine_id), kv_cache_config)
        # worker 进程创建 Push worker（按层 WRITE KV）
        elif role == KVConnectorRole.WORKER:
            # 创建并挂载 Push worker 实现
            self.connector_worker = self._create_worker(vllm_config, kv_cache_config)
        # 其他角色视为配置错误
        else:
            # 直接报错，避免创建出不可用的门面
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    # 构造 Push worker：非 memfabric 用标准实现，memfabric 再按 hisparse 细分
    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: "KVCacheConfig") -> MooncakePushConnectorWorker:
        # 取 KV 传输配置用于判断后端类型
        transfer = vllm_config.kv_transfer_config
        # 配置必须存在，否则无法决定实现
        assert transfer is not None
        # 非 memfabric 后端：直接使用标准 Push worker
        if not _uses_memfabric(transfer):
            # 返回基于 Mooncake TE 的 Push worker
            return MooncakePushConnectorWorker(vllm_config, str(self.engine_id), kv_cache_config)

        # 延迟导入：memfabric 变体只在需要时加载，避免无谓依赖
        from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
            _HiSparsePushWorker,
            _MemFabricPushWorker,
        )

        # D 侧 consumer 且配置了 hisparse host block 数时，使用 HiSparse 变体
        if transfer.is_kv_consumer and kv_cache_config.hisparse_host_num_blocks is not None:
            # 返回 HiSparse Push worker（host 侧稀疏 KV 场景）
            return _HiSparsePushWorker(vllm_config, str(self.engine_id), kv_cache_config)
        # 其余 memfabric 场景使用普通 MemFabric Push worker
        return _MemFabricPushWorker(vllm_config, str(self.engine_id), kv_cache_config)

    # 是否支持层缓冲复用（由具体 worker 决定）
    @property
    def supports_layerwise_buffer_reuse(self) -> bool:
        # 两个条件同时成立才为 True：类型是 Push worker，且 worker 自身支持复用
        return (
            # 排除非标准 Push worker（如 memfabric / hisparse 变体）的情况
            isinstance(self.connector_worker, MooncakePushConnectorWorker)
            # 由 worker 实现声明是否支持层缓冲复用
            and self.connector_worker.supports_layerwise_buffer_reuse
        )

    # 逐层保存：门面把层名转发给 Push worker，由其按层 WRITE 到 D 侧
    def save_kv_layer(
        self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: "AttentionMetadata", **kwargs: Any
    ) -> None:
        # 断言当前 worker 是标准 Push 实现，确保接口兼容
        assert isinstance(self.connector_worker, MooncakePushConnectorWorker)
        # 触发该层的层推发送
        self.connector_worker.save_kv_layer(layer_name)

    # 等待所有层推完成（阻塞到传输队列排空）
    def wait_for_save(self) -> None:
        # 断言当前 worker 是标准 Push 实现
        assert isinstance(self.connector_worker, MooncakePushConnectorWorker)
        # 等待层推 worker 完成本请求的发送
        self.connector_worker.wait_for_save()

    # 等待指定层可被复用（层缓冲复用场景下避免覆盖仍在传输的数据）
    def wait_for_layer_reuse(self, layer_idx: int) -> None:
        # 断言当前 worker 是标准 Push 实现
        assert isinstance(self.connector_worker, MooncakePushConnectorWorker)
        # 等待该层的缓冲区释放
        self.connector_worker.wait_for_layer_reuse(layer_idx)

    # 关闭 Push 门面：先停 worker，再停 scheduler
    def shutdown(self) -> None:
        # worker 侧存在时先关闭它（停止层推线程与连接）
        if self.connector_worker is not None:
            # 断言类型正确，避免调用到不兼容对象的 shutdown
            assert isinstance(self.connector_worker, MooncakePushConnectorWorker)
            # 关闭 Push worker
            self.connector_worker.shutdown()
        # 再执行基类逻辑，关闭 scheduler 侧资源
        super().shutdown()


# 【阅读提示】V2 的工厂入口：use_layerwise=true -> Push；
# use_hisparse=true -> _HiSparseMooncakePullConnector；否则 Pull。
# __new__ 返回的是具体门面实例，不是 MooncakeConnectorV2 本身。
class MooncakeConnectorV2(MooncakeBaseConnector):
    """Select pull by default, or layerwise push via extra configuration."""

    # 工厂方法：按配置选择具体门面类并直接实例化返回
    def __new__(
        cls,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> MooncakeBaseConnector:
        # 取 KV 传输配置，用于读取 extra_config 中的模式开关
        transfer = vllm_config.kv_transfer_config
        # 配置必须存在，否则无法决定使用哪种门面
        assert transfer is not None
        # 选出具体门面类后立即实例化，调用方拿到的不是 V2 自身
        return cls._get_connector_cls(transfer)(vllm_config, role, kv_cache_config)

    # 根据 extra_config 决定门面类型：层推优先，其次 hisparse，最后默认 Pull
    @staticmethod
    def _get_connector_cls(transfer: KVTransferConfig, *, use_hisparse: bool = False) -> type[MooncakeBaseConnector]:
        # 取附加配置；为 None 时退回空字典，便于安全取值
        extra_config = transfer.kv_connector_extra_config or {}
        # 显式开启 use_layerwise 时使用 Push（P 按层 WRITE）
        if extra_config.get("use_layerwise", False):
            # 返回 Push 门面类
            return MooncakePushConnector
        # 调用方声明需要 hisparse 时使用 HiSparse 版 Pull 门面
        if use_hisparse:
            # 延迟导入，避免默认路径加载 hisparse 依赖
            from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparseMooncakePullConnector

            # 返回 HiSparse Pull 门面类
            return _HiSparseMooncakePullConnector
        # 默认使用 Pull 门面（D 主动 READ）
        return MooncakePullConnector


# Backward compatibility: MooncakeConnector is the pull-based connector.
# 向后兼容别名：旧配置中的 MooncakeConnector 等价于 Pull 门面
MooncakeConnector = MooncakePullConnector


# 对外导出的门面类清单，明确本模块的 API 边界
__all__ = [
    # 公共基类门面
    "MooncakeBaseConnector",
    # 向后兼容的 Pull 别名
    "MooncakeConnector",
    # 按配置分派的工厂门面
    "MooncakeConnectorV2",
    # Pull 门面
    "MooncakePullConnector",
    # Push 门面
    "MooncakePushConnector",
]
