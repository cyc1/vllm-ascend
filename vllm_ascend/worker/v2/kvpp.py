# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# 【源码阅读导读】KVPP：跨 rank 共享 KV 的 layer-owner 预取与广播
#
# 文件职责：
#   KVPP（KV Parallel Prefetch / 共享 KV 布局）不是 Connector，而是改变 KV cache
#   物理布局并额外增加一条“逐层预取 + 广播”通路：
#     1. 把每个 attention layer 的整体 KV span 绑定成一段连续存储（layer owner 持有）；
#     2. forward 时提前一层预取，由 BroadcastKVPPTransport 把该层 KV 广播给所有 rank；
#     3. 用 ThreadPoolExecutor 在后台线程推进，NPU 侧用独立 stream 承载拷贝。
#
# 在整体链路中的位置：
#   NPUModelRunner 启动时调用 KVPPRuntime.create_from_kv_cache 建运行时 ->
#   forward 前 prepare_forward（调度预取）-> 各层前向时通过注入的
#   `layerwise_kv_cache_hook` 调用 wait_for_layer -> complete_forward 复位。
#   与 KV Connector 的关系：当启用了 AscendStore 的 layerwise 模式时，
#   KVPPScheduler 需要先等 connector 把该层加载就绪（wait_for_layer_load_ready）。
#
# 阅读顺序 / 关键类：
#   1. KVPPRuntime.create_from_kv_cache —— 计算 layer 归属、构造连续 int8 span、注入 hook
#   2. KVPPScheduler.schedule_forward    —— 每步起点：为第 0 层发起预取
#   3. KVPPScheduler.start_layer_prefetch—— 记录 cache_ready event，投递后台任务
#   4. KVPPScheduler.wait_for_layer      —— 阻塞等当前层完成并触发下一层
#
# 关键概念：
#   - KVPPConfig.size = TP × PCP：参与共享的 rank 总数；
#   - layer owner rank：某个 layer 的连续存储实际落在哪个 rank 上（共同组成“层目录”）；
#   - BroadcastKVPPTransport：把 owner 上的层数据广播给组内所有 rank；
#   - layerwise_kv_cache_hook：注入到 attention 实现上的“读写前同步钩子”；
#   - cache_ready：forward 流上的事件，保证预取看到的是本步已写好的 KV。
#
# 注意：
#   - 仅在非 hybrid MLA/SFA、无 DCP、P/D 分离只在 P 侧开启时可用，且不支持 full graph；
#   - 预取线程只有一个（max_workers=1），天然串行，不会并发放大带宽；
#   - 每次 run_layer_prefetch 都要 set_device，线程池线程不会继承主线程的设备上下文。
# =============================================================================

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch
from vllm.distributed.kv_transfer import get_kv_transfer_group

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_placement import build_kvpp_layer_layout, create_kvpp_cache_allocation_plan
from vllm_ascend.distributed.kvpp import BroadcastKVPPTransport
from vllm_ascend.distributed.parallel_state import get_kvpp_group
from vllm_ascend.worker.kvpp_cache import get_kvpp_cache_specs


# 判断当前 KV transfer 配置是否启用了 AscendStore 的 layerwise 模式。
# MultiConnector 需展开 connectors 列表逐个检查 use_layerwise；单连接器则包装成列表统一处理。
def _uses_layerwise_store(transfer: Any) -> bool:
    # 没有 transfer 配置等同于未启用。
    if transfer is None:
        return False
    # 统一成“连接器配置列表”形态，兼容 MultiConnector 与单连接器两种写法。
    extra_config = getattr(transfer, "kv_connector_extra_config", None) or {}
    connectors = (
        extra_config.get("connectors", [])
        if transfer.kv_connector == "MultiConnector"
        else [{"kv_connector": transfer.kv_connector, "kv_connector_extra_config": extra_config}]
    )
    # 任一 AscendStoreConnector 打开 use_layerwise 即为真。
    return any(
        connector.get("kv_connector") == "AscendStoreConnector"
        and (connector.get("kv_connector_extra_config") or {}).get("use_layerwise", False)
        for connector in connectors
    )


# KVPPRuntime：把“本 rank 拥有的层连续存储”与共享的 KVPPScheduler 绑定起来。
# 功能关闭时保持空运行时（scheduler=None），prepare/complete 等入口零成本直接返回。
class KVPPRuntime:
    """Bind contiguous cache storage to the shared layer prefetch scheduler."""

    def __init__(self, scheduler: KVPPScheduler | None = None) -> None:
        # 仅保存调度器引用；None 表示本 rank 未启用 KVPP。
        self.scheduler = scheduler

    # 类方法工厂：计算 layer 归属、构造连续 int8 span、建调度器并注入 attention hook。
    @classmethod
    def create_from_kv_cache(
        cls,
        *,
        vllm_config: Any,
        kv_cache_config: Any,
        static_forward_context: dict[str, Any],
        kv_caches: dict[str, Any] | None = None,
    ) -> KVPPRuntime:
        # 【阅读提示】建运行时的四步：
        # 1) size<=1 或没有 layer owner rank 时返回空运行时（功能关闭，零成本）；
        # 2) create_kvpp_cache_allocation_plan 按 rank_in_group 决定“本 rank 拥有哪些层”，
        #    build_kvpp_layer_layout 算出每层的连续字节跨度；
        # 3) 用 untyped_storage + set_ 把该层所有分量（K/V/scale）串成一段连续 int8 span，
        #    不做任何数据搬运，只是统一寻址；
        # 4) 建 BroadcastKVPPTransport + KVPPScheduler，并把 scheduler 本身注入每层
        #    attention impl 的 layerwise_kv_cache_hook，供前向时同步。
        # size = TP × PCP：小于等于 1 说明只有本 rank，无跨 rank 共享，直接关闭。
        config = KVPPConfig.from_vllm_config(vllm_config)
        if config.size <= 1:
            return cls()
        # 未显式传入时，从静态前向上下文按 kv_cache_group 收集各层 KV 张量。
        if kv_caches is None:
            kv_caches = {
                name: static_forward_context[name].kv_cache
                for group in kv_cache_config.kv_cache_groups
                for name in group.layer_names
            }
        # 按 rank_in_group 计算层归属，得到本 rank 拥有的层与每层连续字节跨度。
        group = get_kvpp_group()
        plan = create_kvpp_cache_allocation_plan(
            vllm_config, get_kvpp_cache_specs(kv_cache_config), group.rank_in_group
        )
        # 本 rank 不拥有任何层时，功能等价于关闭。
        if not plan.layer_owner_ranks:
            return cls()
        layer_buffers = {}
        # 只为“本 rank 拥有的层”构造连续 int8 视图，非 owner 层跳过。
        for name, bundle in plan.layer_bundles.items():
            if name not in plan.layer_owner_ranks:
                continue
            _, size = build_kvpp_layer_layout(bundle, plan.tensor_sizes, kv_cache_config.num_blocks)
            first = kv_caches[name][0]
            storage = first.untyped_storage()
            base = first.storage_offset() * first.element_size()
            # The allocator binds every component to this contiguous layer span.
            # 用 set_ 把整层 span 当作 int8 一维数组寻址；base 需由元素偏移换算成字节偏移。
            raw = torch.empty(0, dtype=torch.int8, device=first.device).set_(storage, base, (size,), (1,))
            layer_buffers[name] = raw
        # transport 把 owner 上的层数据广播给组内所有 rank；attention_layer_names 决定预取顺序。
        scheduler = KVPPScheduler(
            transport=BroadcastKVPPTransport(group, plan.layer_owner_ranks, layer_buffers),
            attention_layer_names=tuple(layer_buffers),
            layerwise=_uses_layerwise_store(vllm_config.kv_transfer_config),
        )
        # 把 scheduler 注入每层 attention impl 的 hook，前向时据此调用 wait_for_layer。
        for name in layer_buffers:
            static_forward_context[name].impl.layerwise_kv_cache_hook = scheduler
        return cls(scheduler)

    def prepare_forward(self, has_history: bool) -> None:
        # has_history=False 表示无需共享历史 KV，调度器会跳过预取。
        if self.scheduler is not None:
            self.scheduler.schedule_forward(has_history)

    def complete_forward(self) -> None:
        # 复位本步状态，避免下一步沿用旧的层游标。
        if self.scheduler is not None:
            self.scheduler.complete_forward()


# KVPPScheduler：一次只提前预取一层，用 Future + 单线程池串行推进，天然形成背压。
# NPU 拷贝跑在独立 stream 上，cache_ready 事件保证后台读到的是本步已写好的 KV。
class KVPPScheduler:
    """Prefetch one layer ahead; Target execution ordinal selects scratch."""

    def __init__(
        self, transport: BroadcastKVPPTransport, attention_layer_names: tuple[str, ...], *, layerwise: bool = False
    ) -> None:
        # layerwise 决定是否先等 connector 加载完该层；transport 负责实际广播；
        # attention_layer_names 是预取顺序，游标字段跟踪本步进度与在途预取句柄。
        self.layerwise = layerwise
        self.transport = transport
        self.attention_layer_names = attention_layer_names
        self._has_history = False
        self._next_attention_layer_index = 0
        self._prefetch_future: Future[None] | None = None
        # 线程池线程不继承设备上下文，故在此记录设备号；独立 stream 承载 NPU 拷贝；
        # 单 worker 线程池保证预取串行，不会并发放大带宽。
        self._npu_device_id = torch.npu.current_device()
        self._kv_transfer_stream = torch.npu.Stream()
        self._prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvpp-prefetch")

    def schedule_forward(self, has_history: bool) -> None:
        # 【阅读提示】每个 forward step 的入口：重置层游标；只有“有历史 KV 需要共享”
        # 且非 layerwise 模式时，才在 step 起点就发起第 0 层预取。
        # layerwise 模式改为在 wait_for_layer 里首次触发，因为要先等 connector 加载完该层。
        self._has_history = has_history
        self._next_attention_layer_index = 0
        if has_history and not self.layerwise:
            self.start_layer_prefetch(self.attention_layer_names[0])

    def start_layer_prefetch(self, layer_name: str) -> None:
        # 【阅读提示】在当前流上 record 一个 cache_ready 事件，再把它交给后台线程；
        # 后台 transport 先等该事件，保证读到的 KV 是本步已经写完的数据。
        # 用 Future 保存句柄，wait_for_layer 通过 result() 做同步与背压。
        cache_ready = torch.npu.Event()
        cache_ready.record(torch.npu.current_stream())
        self._prefetch_future = self._prefetch_executor.submit(self.run_layer_prefetch, layer_name, cache_ready)

    def run_layer_prefetch(self, layer_name: str, cache_ready: Any) -> None:
        # 后台线程不继承主线程的设备上下文，必须先切回该 NPU 设备。
        torch.npu.set_device(self._npu_device_id)
        # layerwise 模式要等 connector 把该层加载完，否则可能广播到不完整的 KV。
        if self.layerwise:
            get_kv_transfer_group().wait_for_layer_load_ready(layer_name)
        # 在独立 stream 上做广播拷贝，并等待 cache_ready 保证读的是本步已写好的数据。
        self.transport.prefetch(layer_name, cache_ready, self._kv_transfer_stream)

    def wait_for_layer(self, layer_name: str) -> None:
        # 无历史 KV 需要共享时无需等待，直接放行当前层。
        if not self._has_history:
            return
        # layerwise 模式在第 0 层首次调用时才发起预取，因为此时 connector 才就绪。
        if self.layerwise and self._prefetch_future is None:
            self.start_layer_prefetch(layer_name)
        assert self._prefetch_future is not None
        # 阻塞等待当前层预取完成，同时作为后台线程的背压。
        self._prefetch_future.result()
        self._prefetch_future = None
        self._next_attention_layer_index += 1
        # 还有后续层就立即预取下一层，形成“算第 i 层时预取第 i+1 层”的流水。
        if self._next_attention_layer_index < len(self.attention_layer_names):
            self.start_layer_prefetch(self.attention_layer_names[self._next_attention_layer_index])

    def complete_forward(self) -> None:
        # 本步结束：清空历史标记与层游标，下一步从第 0 层重新开始。
        self._has_history = False
        self._next_attention_layer_index = 0
