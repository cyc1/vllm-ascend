# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Order direct HiSparse Host writeback against drafting and output completion."""

# =============================================================================
# 【源码阅读导读】HiSparse Host 镜像
#
# 文件职责：
#   把 attention KV 镜像到 Host，并在 draft/spec decode 下处理
#   draft 层与 target 层的地址不重叠。
#
# 在整体链路中的位置：
#   HiSparse + AscendStore/Mooncake 的组合路径使用。
#
# 阅读顺序 / 关键类：
#   1. HostMirrorConnector；
#   2. _DirectMirrorSources；
#   3. overlap_target_host_mirror。
#
# 关键概念：
#   - Host mirror：Host 侧的 KV 副本；
#   - draft layers：spec decode 的 draft 层；
#   - overlap：镜像区与目标区的重叠检查。
#
# 注意：
#   - 镜像必须在 source 写完成后进行。
# =============================================================================

from __future__ import annotations

import torch


# 校验 Host 镜像区地址不重叠：draft 层与 target 层的 [start, end) 区间必须两两不相交，
# 否则两个流并发写同一段 Host 内存会互相覆盖。
def _host_disjoint(caches, draft_layers):
    # 只接受二维、连续且非空的镜像，其他形状无法用地址区间判断重叠。
    if any(cache.ndim != 2 or not cache.is_contiguous() or cache.numel() == 0 for cache in caches):
        return False
    spans = [(cache.data_ptr(), cache.data_ptr() + cache.numel() * cache.element_size()) for cache in caches]
    # 对每对 (draft, 非 draft) 检查区间互斥，任意一对相交即判定不合法。
    return all(
        left_end <= right_start or right_end <= left_start
        for index, (left_start, left_end) in enumerate(spans)
        if index in draft_layers
        for other, (right_start, right_end) in enumerate(spans)
        if other not in draft_layers
    )


# 校验 draft 层的 index group 是否整体落在 draft 集合内：
# 由 draft 层 leader 发起的一次 resolver 调用会顺带填充所有 follower。
def _draft_groups_disjoint(handles, draft_layers):
    # 先收集 draft 层的 runtime 身份，再用它判断每个 group 的 leader/follower 归属。
    draft_runtimes = {id(handles[index].runtime) for index in draft_layers}
    # A draft-led resolver can refill every follower from Host in one call.
    # 中文：由 draft 层 leader 发起的一次 resolver 调用即可从 Host 回填所有 follower。
    for index in draft_layers:
        group = handles[index].runtime.index_group
        if id(group.leader) not in draft_runtimes or any(
            id(follower) not in draft_runtimes for follower in group.followers
        ):
            return False
    return True


# 校验 worker 的 resident cache 布局：各层共享同一 hot_backing，且每个 cache 都是
# backing 内的页切片视图，组内 draft/target 的页区间互不重叠。
def _source_layout_valid(worker):
    """Check per-page layer ranges; HMA owns live physical block IDs across groups."""
    # 所有 cache 必须共享同一块 hot_backing，且 backing 是一维、连续、无偏移的底层存储。
    backing = worker.cache_handles[0].runtime.hot_backing
    if backing.ndim != 1 or not backing.is_contiguous() or backing.storage_offset() != 0:
        return False
    base = backing.data_ptr()
    total = backing.numel() * backing.element_size()
    # stride 记录首个 cache 的页跨度，ranges 收集每层的 (组号, 页起始, 页结束)。
    stride = None
    ranges = []
    # 逐层核对 resident cache 是否严格是 backing 上的一个页切片视图。
    for handle, cache in zip(worker.cache_handles, worker.resident_caches, strict=True):
        if cache.ndim != 3:
            return False
        hot = handle.runtime.hot.cache
        item = cache.element_size()
        row = cache.shape[-1] * item
        page = worker.kernel_block_size * row
        step = cache.stride(0) * item
        offset = cache.data_ptr() - base
        group = handle.runtime.resident_source_index
        # 这些条件共同保证 cache 是 hot 的别名视图：同存储基址、同 dtype/shape/stride，
        # 页跨度一致且不越界，否则无法用地址区间判断层间重叠。
        if (
            cache.shape[1] != worker.kernel_block_size
            or cache.stride(1) * item != row
            or cache.stride(2) != 1
            or cache.device != backing.device
            or cache.untyped_storage().data_ptr() != base
            or step <= 0
            or offset < 0
            or offset + page > step
            or cache.shape[0] * step > total
            or group < 0
            or (stride is not None and stride != step)
            or cache.data_ptr() != hot.data_ptr()
            or cache.dtype != hot.dtype
            or cache.shape != hot.shape
            or cache.stride() != hot.stride()
        ):
            return False
        stride = step
        # 记录本层在 backing 内的页区间，供最后的组内重叠检查使用。
        ranges.append((group, offset, offset + page))
    # Within a group the same physical page can serve Target and draft, but
    # their layer slices must not overlap. Different groups' live writable
    # pages are distinct allocations in Core's common BlockPool.
    # 因此只检查组内（同组号）区间不相交，跨组页天然属于不同分配。
    return all(
        left[0] != right[0] or left[2] <= right[1] or right[2] <= left[1]
        for index, left in enumerate(ranges)
        if index in worker._draft_layers
        for other, right in enumerate(ranges)
        if other not in worker._draft_layers
    )


# 一次 direct Target 镜像的绑定快照：记录 worker 的源/目标 cache 列表与完整的
# target 层索引，用于判断后续 step 是否仍与绑定时刻一致（可安全 defer）。
class _DirectMirrorSources:
    """Retain one canonical worker binding and recognize its complete Target plan."""

    def __init__(self, worker, targets):
        # 保存源与目标的容器引用，can_defer 用身份比较判断是否被替换。
        self._sources = worker.resident_caches
        self._destinations = worker.host_caches
        # 需要镜像的目标层索引集合。
        self._targets = targets

    @classmethod
    def bind(cls, worker, speculator):
        # 从静态前向上下文取出 speculator 声明的 draft 层，要求它们恰好覆盖
        # worker 标记的 draft 层；任何不一致都说明无法安全做 direct 镜像。
        handles = worker.cache_handles
        layers = worker.vllm_config.compilation_config.static_forward_context
        draft = set(worker._draft_layers)
        expected = {
            id(getattr(layers.get(name), "hisparse_cache", None))
            for name in getattr(speculator, "draft_attn_layer_names", ())
        } & {id(handle) for handle in handles}
        # target 层 = 除 draft 外的全部层；draft 与 target 都不能为空。
        targets = tuple(index for index in range(len(handles)) if index not in draft)
        # 四组校验：层归属、group 归属、Host 地址、backing 切片布局，任一失败即放弃。
        if (
            not draft
            or not targets
            or {id(handles[index]) for index in draft} != expected
            or not _draft_groups_disjoint(worker.cache_handles, draft)
            or not _host_disjoint(worker.host_caches, draft)
            or not _source_layout_valid(worker)
        ):
            return None
        return cls(worker, targets)

    def can_defer(self, worker):
        # 只有源/目标未被替换、本步尚未提交 DMA、也没有逐层镜像记录时，才能整体 defer。
        return (
            worker.resident_caches is self._sources
            and worker.host_caches is self._destinations
            and not worker._dma_submitted
            and not worker._per_layer_mirrored
            and not worker._submitted_mirror_layers
            # 实际需要写回的层必须与绑定时的 target 集合完全一致。
            and tuple(
                index
                for index, cache in enumerate(worker.cache_handles)
                if cache.num_actual_tokens and index not in worker._draft_layers
            )
            == self._targets
        )


# 包装内层连接器的 Host 镜像代理：把 Host 写回与 draft/输出收尾串成正确的顺序，
# 通过 event 让输出流等待 Host KV 落盘，同时尽量把等待推迟到 draft 之后。
class HostMirrorConnector:
    """Join one worker's Host mirror at the existing Core draft finalizer."""

    def __init__(
        self,
        connector,
        worker,
        output_copy_stream,
        sources,
        logger=None,
        rank=None,
        *,
        pd_connector=None,
        finish_order=(None,),
    ):
        # 内层连接器与 worker；输出拷贝流用于等待 Host 写完成。
        self._connector = connector
        self._worker = worker
        self._output_copy_stream = output_copy_stream
        self._sources = sources
        # 日志/rank/PD 子连接器与各子连接器的 finish 顺序（None 表示本代理的收尾位）。
        self._logger = logger
        self._rank = rank
        self._pd_connector = pd_connector
        self._finish_order = finish_order
        # 两个一次性日志标志，避免每步重复打印同一条信息。
        self._logged_draft_defer = False
        self._logged_finalize = False
        # 本步是否有待 join 的 Host 写事件，以及是否已把等待推迟到 draft 之后。
        self._overlap_draft = False
        self._pending_event = None
        # begin_execution 设置的本步允许执行标志与 pre_forward 得出的可镜像标志。
        self._allow_step = False
        self._eligible_forward = False

    def __getattr__(self, name):
        # 其余属性一律透传给内层连接器，保持与原连接器接口一致。
        return getattr(self._connector, name)

    def join_pending(self) -> None:
        # 在当前流插入对 Host 写事件的等待，并清空待 join 状态（可重复调用）。
        if self._pending_event is not None:
            torch.accelerator.current_stream().wait_event(self._pending_event)
            self._pending_event = None
        self._overlap_draft = False

    def begin_execution(self, allow_step: bool) -> None:
        # The runner calls this before preemption or any scheduler state writes.
        # 新 step 开始：先 join 上一步遗留的 Host 写，再重置本步标志。
        self.join_pending()
        self._allow_step = allow_step
        self._eligible_forward = False

    def pre_forward(self, scheduler_output, input_batch=None, attn_metadata=None):
        # 只有 decode-only、有同步 KV load 且未被 PD/step 限制的 forward 才允许走 direct 镜像。
        self._eligible_forward = (
            self._allow_step
            and scheduler_output.has_sync_kv_loads
            and (self._pd_connector is None or not scheduler_output.skip_drafts)
            and input_batch is not None
            and attn_metadata is not None
            and not input_batch.has_prefill
            and input_batch.num_tokens > 0
        )
        return self._connector.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)

    def finish_forward(self) -> None:
        # 延迟导入避免 pcp 与本模块的循环依赖。
        from vllm_ascend.hisparse.pcp import PCPHiSparseConnector

        eligible = self._eligible_forward
        self._eligible_forward = False
        worker = self._worker
        # 不满足条件时完全退回内层连接器的收尾，不改变原有行为。
        if not eligible or self._connector._disabled or not self._sources.can_defer(worker):
            return self._connector.finish_forward()
        # PCP 连接器需要先把 gathered 写元数据准备好，再做镜像。
        if isinstance(self._connector, PCPHiSparseConnector):
            self._connector.prepare_host_mirror()

        try:
            # 按预定义顺序收尾：非 None 的子连接器直接 finish，None 位置执行本代理的镜像阶段。
            for child in self._finish_order:
                if child is not None:
                    child.finish_forward()
                    continue
                # 在计算流记录 forward 完成事件，镜像 DMA 以它为前置依赖。
                compute_stream = torch.accelerator.current_stream()
                worker._forward_ready_event.record(compute_stream)
                # pending_before 用于判断 mirror 阶段是否恰好新增了一个待提交 DMA。
                pending_before = len(worker._pending_dma_descriptors)
                worker._finish_mirror_phase(worker._forward_ready_event)
                worker._in_step = False
                # 有提交的 DMA 时记录事件；恰好新增一个描述符说明可与 draft 重叠。
                if worker._dma_submitted:
                    self._pending_event = worker.host_write_event
                    worker._dma_submitted = False
                    self._overlap_draft = len(worker._pending_dma_descriptors) == pending_before + 1
                    if self._overlap_draft:
                        # AsyncOutput must not report completion before Host KV is durable.
                        # 中文：Host 侧 KV 持久化（写入事件完成）之前，AsyncOutput 不能上报完成。
                        self._output_copy_stream.wait_event(self._pending_event)
                    else:
                        self.join_pending()
                else:
                    # 没有 DMA 提交也要记录事件，保证 host_write_event 时间戳前进。
                    worker.host_write_event.record(compute_stream)
                # 释放已完成的 DMA 描述符，回收 Host slot。
                worker._release_completed_dma_descriptors()
        except BaseException:
            # The mirror phase may fail after recording a submitted copy.
            # 先补记事件再 join，防止异常路径留下未等待的 Host 写。
            if worker._dma_submitted:
                self._pending_event = worker.host_write_event
            self.join_pending()
            raise

    def post_forward(self, finished_req_ids, defer_finalize=False):
        # 不能与 draft 重叠（或调用方未要求延迟）时，这里就必须 join 掉 Host 写。
        if not defer_finalize or not self._overlap_draft:
            self.join_pending()
        # 确实把等待推迟到 draft 后时，打一条一次性日志说明等待点。
        elif not self._logged_draft_defer and self._logger is not None:
            self._logger.info(
                "HiSparse direct Target mirror draft defer used: rank=%d; source-safe=HMA layer/page ownership; "
                "Host-durable=DMA host_write_event; join=after draft",
                self._rank,
            )
            self._logged_draft_defer = True
        return self._connector.post_forward(finished_req_ids, defer_finalize=defer_finalize)

    def finalize_step(self):
        # 记录本步是否真的把 Host 持久化等待推迟到了 draft 之后。
        deferred = self._pending_event is not None and self._overlap_draft
        self.join_pending()
        # 延迟生效时打一条一次性日志，便于确认走了 overlap 路径。
        if deferred and not self._logged_finalize and self._logger is not None:
            self._logger.info(
                "HiSparse direct Target mirror Host durability wait enqueued after draft: rank=%d", self._rank
            )
            self._logged_finalize = True
        return self._connector.finalize_step()

    def no_forward(self, scheduler_output):
        # no_forward 不执行镜像：先 join 并禁用本步，再交给内层。
        self.begin_execution(False)
        return self._connector.no_forward(scheduler_output)

    def set_disabled(self, disabled: bool) -> None:
        # 切换 disabled 前后都要先结束 pending 写，避免状态变化与异步写交叉。
        self.begin_execution(False)
        self._connector.set_disabled(disabled)

    def reset_capture_state(self) -> None:
        # 重置 capture 状态前同样先 join，保证映射/事件不会跨越捕获边界。
        self.begin_execution(False)
        self._connector.reset_capture_state()


# 入口：判断当前 runner 是否满足 direct Host 镜像重叠的条件，满足则用 HostMirrorConnector
# 包一层，否则原样返回。条件包括连接器类型、worker 实现、共享/PD 组合、设备与流。
def overlap_target_host_mirror(runner):
    """Enable overlap for standalone private Host or the shared HiSparse PD writer."""
    # 延迟导入：这些模块只有在真正尝试启用 overlap 时才需要，避免循环依赖。
    from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
    from vllm.logger import logger
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

    from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend
    from vllm_ascend.hisparse.connector import HiSparseConnector
    from vllm_ascend.hisparse.pcp import PCPHiSparseConnector
    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    connector = runner.kv_connector
    # 只处理 ActiveKVConnector 与 PCPHiSparseConnector，其余连接器不做包装。
    if type(connector) not in (ActiveKVConnector, PCPHiSparseConnector):
        return connector
    hisparse_connector = connector.kv_connector
    pd_connector = None
    # finish_order 描述子连接器收尾顺序；None 留在原 HiSparse 位置，由本代理接管。
    finish_order: tuple[object, ...] = (None,)
    if type(hisparse_connector) is AscendMultiConnector:
        from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
            _HiSparseMooncakePullConnector,
            _HiSparsePDWorker,
        )

        children = hisparse_connector._connectors
        # 必须恰好各一个 HiSparse 子连接器与 Mooncake Pull 子连接器，否则不接管。
        host_children = [child for child in children if type(child) is HiSparseConnector]
        pd_children = [child for child in children if type(child) is _HiSparseMooncakePullConnector]
        if len(host_children) != 1 or len(pd_children) != 1:
            return connector
        hisparse_connector, pd_connector = host_children[0], pd_children[0]
        # HiSparse 必须在 PD 之前，且 PD 侧是消费端，才能保证 Host 源先就绪。
        if (
            children.index(hisparse_connector) > children.index(pd_connector)
            or type(pd_connector.connector_worker) is not _HiSparsePDWorker
            or not pd_connector.connector_worker.kv_transfer_config.is_kv_consumer
        ):
            return connector
        # None replaces HiSparse's finish_forward at its original position.
        # 中文：用 None 占位，保持 finish_forward 在原有相对位置上的调用顺序不变。
        finish_order = tuple(None if child is hisparse_connector else child for child in children)
    # 非 Ascend HiSparse 实现不做包装。
    if type(hisparse_connector) is not HiSparseConnector:
        return connector
    worker = hisparse_connector.connector_worker
    # worker 必须是 Ascend 实现、已初始化、使用 Ascend backend，且本 rank 是 Host writer。
    if (
        type(worker) is not AscendHiSparseConnectorWorker
        or not worker._initialized
        or not isinstance(worker.backend, AscendHiSparseBackend)
        or not worker.is_host_writer
    ):
        return connector
    shared = worker.shared_host_region is not None
    # 共享 Host 区必须与 PD 子连接器同时存在或同时不存在。
    if shared != (pd_connector is not None):
        return connector
    device = worker.cache_handles[0].runtime.device
    # direct 镜像只在 NPU 设备上有效。
    if device.type != "npu":
        return connector
    # 绑定源/目标快照；布局不合法时返回 None，放弃 overlap。
    sources = _DirectMirrorSources.bind(worker, runner.speculator)
    if sources is None:
        return connector
    output = runner.output_copy_stream
    # 复制输出流对象，避免共享可变句柄。
    output_stream = torch.Stream(
        stream_id=output.stream_id, device_index=output.device_index, device_type=output.device_type
    )
    compute_stream = torch.accelerator.current_stream()
    # 输出流必须与计算流同设备且是不同流，否则 event 等待会退化甚至死锁。
    if output_stream.device != device or compute_stream.device != device or output_stream == compute_stream:
        return connector
    rank = get_tensor_model_parallel_rank()
    logger.info("HiSparse direct Target Host mirror overlap enabled: rank=%d", rank)
    # 用绑定快照与流信息构造代理，后续生命周期全部转交给它。
    return HostMirrorConnector(
        connector, worker, output_stream, sources, logger, rank, pd_connector=pd_connector, finish_order=finish_order
    )
