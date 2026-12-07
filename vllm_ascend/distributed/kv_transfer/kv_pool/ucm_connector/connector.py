# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# 【源码阅读导读】UCM 连接器：对外部 UCM 库的薄封装与 reserved hook 分发
#
# 文件职责：
#   把 vLLM 的 KVConnectorBase_V1 接口转发给外部 `ucm.integration.vllm.ucm_connector.UCMConnector`
#   实例（下文称 dispatcher）。Ascend 仓库自身不实现 KV 传输，能力完全由 UCM 库决定；
#   本文件只解决一个问题：部分“保留钩子（reserved hook）”在 dispatcher 上未显式声明，
#   会被基类的空实现遮蔽，因此需要判断该由 dispatcher 还是其内部 `.connector` 响应。
#
# 在整体链路中的位置：
#   vLLM 以配置名 `UCMConnector` 加载本类 -> 构造时实例化外部 UCM 引擎 ->
#   常规钩子直接透传（register_kv_caches / start_load_kv / save_kv_layer ...），
#   可选钩子通过 _call_ucm_reserved_hook 做存在性探测后转发。
#   因此它位于 vLLM 连接器框架与外部 UCM 存储/传输实现之间。
#
# 阅读顺序 / 关键类：
#   1. __init__                     —— 创建外部 UCMConnector（dispatcher）
#   2. _get_ucm_delegate_for        —— 选择真正实现某个 hook 的对象
#   3. _call_ucm_reserved_hook      —— 安全调用（不存在则返回 None）
#   4. register_kv_caches           —— 登记 KV cache（后续传输的地址基础）
#   5. start_load_kv / save_kv_layer —— 前向期间按层加载/保存
#   6. get_loaded_kv_cache_group_ids / reset_cache / metrics —— 可选能力
#
# 关键概念：
#   - dispatcher：外部 UCMConnector 实例，本身可能只是转发壳；
#   - inner connector：dispatcher.connector 属性，真正实现细节的对象；
#   - reserved hook：vLLM 基类提供默认实现、但连接器可覆盖的可选接口；
#   - SupportsHMA：声明支持多 KV group 的混合分配。
#
# 注意：
#   - 未声明的 hook 必须回落到基类默认值（如 get_loaded_kv_cache_group_ids），不能返回 None；
#   - 所有方法保持“有则调用、无则忽略”，避免不同 UCM 版本触发 AttributeError。
# =============================================================================

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Optional

import torch
from ucm.integration.vllm.ucm_connector import UCMConnector
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    CopyBlocksOp,
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput

# isort: off
if TYPE_CHECKING:
    from vllm.distributed.kv_events import KVCacheEvent, KVConnectorKVEvents
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
        KVConnectorPromMetrics,
        KVConnectorStats,
        PromMetric,
        PromMetricT,
    )
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request
# isort: on


# UCMConnectorV1：vLLM KV 连接器接口的 Ascend 适配壳。
# 职责：常规钩子直接透传给外部 UCMConnector（dispatcher），可选钩子经存在性探测后转发。
# 位置：vLLM 连接器框架与 UCM 库的存储/传输实现之间，自身不实现 KV 传输。
# 约束：未声明的可选钩子必须回落到基类默认值，不能把 None 直接交给上层。
class UCMConnectorV1(KVConnectorBase_V1, SupportsHMA):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        # 基类保存 vllm_config/role/kv_cache_config；本类只额外持有外部 UCM 引擎。
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        assert vllm_config.kv_transfer_config is not None

        # dispatcher 自身可能只是转发壳，真正的实现可能挂在它的 .connector 属性上。
        ImplCls = UCMConnector
        self._ucm_engine = ImplCls(vllm_config, role, kv_cache_config)

    # 为某个 reserved hook 选出真正实现它的对象：优先 dispatcher 自身，其次内部 .connector。
    def _get_ucm_delegate_for(self, name: str) -> Any:
        """Return the UCM object that owns a reserved connector interface.

        The imported UCMConnector is itself a thin dispatcher. Some reserved
        KVConnectorBase_V1 hooks are not redeclared on that dispatcher yet, so
        the base class no-op can otherwise hide the real inner connector hook.
        Prefer an explicit method/property on the dispatcher; otherwise fall
        through to the selected inner connector when present.
        """
        # 【阅读提示】探测顺序：dispatcher 自己类字典里有该方法 -> 用 dispatcher；
        # 否则若有 inner `.connector` -> 用 inner。这样既兼容“壳自己实现”，
        # 也兼容“只有内部连接器实现”的 UCM 版本。
        if name not in type(self._ucm_engine).__dict__:
            inner_connector = getattr(self._ucm_engine, "connector", None)
            if inner_connector is not None:
                return inner_connector
        return self._ucm_engine

    def _call_ucm_reserved_hook(self, name: str, *args: Any, **kwargs: Any) -> Any:
        # 【阅读提示】统一的可选钩子调用入口：按 _get_ucm_delegate_for 选对象，
        # 属性不可调用（不存在或非 callable）时返回 None，由调用方决定默认行为。
        hook = getattr(self._get_ucm_delegate_for(name), name, None)
        if callable(hook):
            return hook(*args, **kwargs)
        return None

    # ==============================
    # Worker-side methods
    # 中文：以下为 worker 侧接口实现（由 worker 进程调用）。
    # ==============================
    def shutdown(self) -> None:
        # 关闭外部 UCM 引擎；dispatcher 未实现该钩子时静默忽略。
        self._call_ucm_reserved_hook("shutdown")

    def has_connector_metadata(self) -> bool:
        """Check whether the connector metadata is currently set.

        Returns:
            bool: True if connector metadata exists, False otherwise.
        """
        # 查询本步是否已绑定元数据（由 bind_connector_metadata 设置）。
        return self._ucm_engine.has_connector_metadata()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """
        Initialize with the KV caches. Useful for pre-registering the
        KV Caches in the KVConnector (e.g. for NIXL).
        Args:
            kv_caches: A dictionary mapping layer names to KV cache tensors.
        """
        # 【阅读提示】worker 启动时登记 paged KV buffer 的地址/形状，UCM 之后
        # 依赖这些地址做 H2D/D2H 或 RDMA 注册，必须在使用任何 load/save 之前调用。
        self._ucm_engine.register_kv_caches(kv_caches)

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp) -> None:
        # 可选钩子：注入 host 侧 KV 块拷贝操作，供 UCM 在 H2D/D2H 时复用。
        self._call_ucm_reserved_hook("set_host_xfer_buffer_ops", copy_operation)

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        # 可选钩子：请求被抢占时通知连接器释放或失效对应 KV。
        self._call_ucm_reserved_hook("handle_preemptions", kv_connector_metadata)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        """
        Start loading the KV cache from the connector to vLLM's paged
        KV buffer. This is called from the forward context before the
        forward pass to enable async loading during model execution.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.

        """
        # 【阅读提示】forward 之前的批量加载入口：允许异步，具体每层是否就绪
        # 由 wait_for_layer_load 保证；因此这里只是“发起”，不应做整批同步。
        self._ucm_engine.start_load_kv(forward_context, **kwargs)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """
        Block until the KV for a specific layer is loaded into vLLM's
        paged buffer. This is called from within attention layer to ensure
        async copying from start_load_kv is complete.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        # 在 attention 层内阻塞，直到 start_load_kv 发起的该层异步加载完成。
        self._ucm_engine.wait_for_layer_load(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        """
        Start saving the a layer of KV cache from vLLM's paged buffer
        to the connector. This is called from within attention layer to
        enable async copying during execution.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.
        """
        # 【阅读提示】在 attention 层内逐层触发保存（层间 pipeline），与
        # wait_for_save 配对：后者在 forward 退出前确认所有异步保存完成，
        # 防止 paged KV buffer 被下一次写入覆盖。
        self._ucm_engine.save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)

    def wait_for_save(self) -> None:
        """
        Block until all the save operations is done. This is called
        as the forward context exits to ensure that the async saving
        from save_kv_layer is complete before finishing the forward.

        This prevents overwrites of paged KV buffer before saving done.
        """
        # forward 退出前确认所有异步保存完成，防止 paged buffer 被下一步写入覆盖。
        self._ucm_engine.wait_for_save()

    def clear_connector_metadata(self) -> None:
        """Clear the connector metadata.

        This function should be called by the model runner every time
        after the model execution.
        """
        # 模型执行完毕后清空本步元数据，避免残留到下一步。
        self._ucm_engine.clear_connector_metadata()

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        """Set the connector metadata from the scheduler.

        This function should be called by the model runner every time
        before the model execution. The metadata will be used for runtime
        KV cache loading and saving.

        Args:
            connector_metadata (dict): the connector metadata.
        """
        # 执行前由 model runner 绑定调度器下发的本步元数据。
        self._ucm_engine.bind_connector_metadata(connector_metadata)

    def get_block_ids_with_load_errors(self) -> set[int]:
        """
        Get the set of block IDs that failed to load.

        Returns:
            Set of block IDs that encountered load errors.
            Empty set if no load errors occurred.
        """
        # 返回加载失败的块 ID，供调度器剔除坏块后重新计算。
        return self._ucm_engine.get_block_ids_with_load_errors()

    # ==============================
    # Scheduler-side methods
    # ==============================
    # 调度侧钩子：查询外部缓存相对已计算 token 之外还能命中多少 token。
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """
        Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.
        """
        # 调度侧：返回外部缓存能额外命中的 token 数，以及是否需要异步加载。
        return self._ucm_engine.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int) -> None:
        """
        Update KVConnector state after block allocation.
        """
        # 块分配完成后同步连接器状态，记录本请求实际可加载的外部 token 数。
        self._ucm_engine.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        """
        Build the connector metadata for this step.

        This function should NOT modify fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """
        # 每步构建下发给 worker 的元数据；调用会重置连接器内部状态，且不得修改 scheduler_output。
        return self._ucm_engine.build_connector_meta(scheduler_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Called when a request has finished, before its blocks are freed.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.
        """
        # 请求结束、块释放前调用；返回 (是否异步保存/发送, 附加的传输参数)。
        return self._ucm_engine.request_finished(request, block_ids)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        # HMA 多 group 版本：每个 group 各传一份块 ID 列表。
        return self._ucm_engine.request_finished_all_groups(request, block_ids)

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        # 取出已完成的异步保存/发送请求 ID，分别返回成功与失败两个集合。
        return self._ucm_engine.get_finished(finished_req_ids)

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        # 可选钩子：构建 worker 侧元数据，未实现返回 None。
        return self._call_ucm_reserved_hook("build_connector_worker_meta")

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        # 把 worker 返回的连接器输出（如已完成请求）合并回连接器状态。
        self._ucm_engine.update_connector_output(connector_output)

    def take_events(self) -> Iterable["KVCacheEvent"]:
        # 可选钩子：取走 KV cache 事件；未实现时必须返回空元组而非 None。
        events = self._call_ucm_reserved_hook("take_events")
        return () if events is None else events

    def get_kv_connector_stats(self) -> Optional["KVConnectorStats"]:
        # 可选钩子：返回自定义统计对象，未实现为 None。
        return self._call_ucm_reserved_hook("get_kv_connector_stats")

    def get_kv_connector_kv_cache_events(self) -> Optional["KVConnectorKVEvents"]:
        # 可选钩子：返回批量 KV cache 事件，未实现为 None。
        return self._call_ucm_reserved_hook("get_kv_connector_kv_cache_events")

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        # 可选钩子：返回握手元数据，供对端建立传输通道。
        return self._call_ucm_reserved_hook("get_handshake_metadata")

    def set_xfer_handshake_metadata(self, metadata: dict[int, KVConnectorHandshakeMetadata]) -> None:
        # 可选钩子：按 rank 索引设置对端握手元数据。
        self._call_ucm_reserved_hook("set_xfer_handshake_metadata", metadata)

    def get_finished_count(self) -> int | None:
        # 可选钩子：返回已完成计数，未实现为 None。
        return self._call_ucm_reserved_hook("get_finished_count")

    def reset_cache(self) -> bool | None:
        # 可选钩子：清空连接器缓存；返回 None 表示该 UCM 版本不支持。
        return self._call_ucm_reserved_hook("reset_cache")

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        # vLLM main reads this for skip_zeroing_group_ids. UCM owns the
        # answer when it declares the hook; otherwise the base default
        # (prefix-cacheable groups) holds.
        # UCM 声明该钩子时以它的答案为准；否则回落到基类的“可前缀缓存 group”默认值。
        group_ids = self._call_ucm_reserved_hook("get_loaded_kv_cache_group_ids", request)
        if group_ids is None:
            return super().get_loaded_kv_cache_group_ids(request)
        return tuple(group_ids)

    # ==============================
    # Metrics & Stats
    # 中文：以下为连接器指标与统计接口。
    # ==============================

    @classmethod
    def build_kv_connector_stats(cls, data: dict[str, Any] | None = None) -> Optional["KVConnectorStats"]:
        """
        KVConnectorStats resolution method. This method allows dynamically
        registered connectors to return their own KVConnectorStats object,
        which can implement custom aggregation logic on the data dict.
        """
        # 类方法：构造统计对象，直接委托给外部 UCMConnector 的同名类方法。
        return UCMConnector.build_kv_connector_stats(data)

    # 类方法：构造连接器级 Prometheus 指标封装。
    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: dict[type["PromMetric"], type["PromMetricT"]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> Optional["KVConnectorPromMetrics"]:
        """
        Create a KVConnectorPromMetrics subclass which should register
        per-connector Prometheus metrics and implement observe() to
        expose connector transfer stats via Prometheus.

        This implementation forwards the call to the underlying
        UCMConnector engine.
        """
        # 类方法：构造 Prometheus 指标封装，同样委托给外部 UCMConnector。
        return UCMConnector.build_prom_metrics(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )
