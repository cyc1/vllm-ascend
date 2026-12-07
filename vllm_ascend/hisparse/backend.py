# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Core HiSparse backend: NPU streams, mapped Host memory and DMA."""

# =============================================================================
# 【源码阅读导读】HiSparse Ascend 后端
#
# 文件职责：
#   实现 AscendHiSparseBackend / AscendSharedHostHiSparseBackend：
#   DMA 初始化、workspace、attention length、shared Host 路径。
#
# 在整体链路中的位置：
#   HiSparseConnector 的 worker/模型 runner 使用。
#
# 阅读顺序 / 关键类：
#   1. initialize_worker_dma；
#   2. prepare_hisparse_workspaces；
#   3. AscendHiSparseBackend；
#   4. AscendSharedHostHiSparseBackend。
#
# 关键概念：
#   - DMA：Ascend 批量拷贝；
#   - workspace：resolver/attention length 缓冲；
#   - shared Host：TP0 写入、其它 rank 读取。
#
# 注意：
#   - shared Host 的写完成需要跨 TP 同步。
# =============================================================================

from __future__ import annotations

import importlib
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import logger
from vllm.v1.hisparse.backend import HiSparseBackend

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseRuntime
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_ascend.hisparse.host_pool import MappedHostTensor


def initialize_worker_dma(worker) -> None:
    # 初始化 worker 的 DMA 依赖：校正 slot staging 的 dtype，并挂上回收组失效器。
    from vllm_ascend.hisparse.recycled_invalidate import RecycledGroupInvalidator

    # 只有 Host 写者（通常是 TP0）会产出 slot；其余 rank 只读 Host 池。
    if worker.is_host_writer:
        # Core stages int64 slots; the Ascend slot producer uses int32.
        # 这里按 Ascend 侧实际 slot dtype 重建 CPU 页锁 staging，保证 H2D 时字节宽度一致。
        staging = worker._slot_mapping_staging
        slots = worker.cache_handles[0].slot_mapping
        # 仅在 staging 还没有 token、且设备端确有 slot 时替换，避免覆盖已写入的数据。
        if staging is not None and not staging.num_tokens and slots.device.type == "npu":
            if slots.dtype == torch.int32:
                staging.slots = torch.empty(staging.slots.shape, dtype=slots.dtype, device="cpu", pin_memory=True)
    # 绑定回收失效器：Host 页被回收/改写后，用它通知各 rank 清理对应的常驻索引。
    worker._ascend_recycled_invalidator = RecycledGroupInvalidator.bind(worker)


def _allocate_resolver_workspace(runtime: HiSparseRuntime):
    # 按 runtime 的几何参数分配 fixed resolver 暂存区；同一 index group 内共享一份。
    from vllm_ascend.hisparse.cache_ops import ResolverWorkspace

    return ResolverWorkspace(
        # max_rows 为单次 decode 的最大 query 行数；hot_size/region_stride 是 Hot 缓存槽数。
        max_rows=runtime.max_swap_rows,
        hot_size=runtime.region_stride,
        max_union_rows=runtime.max_union_rows,
        device=runtime.device,
        # TopK 容量取自共享 top-k 表的列数，决定 first_refs 每行的宽度。
        max_topk=runtime.index_group.shared_topk.device_topk_rows.shape[1],
    )


def _allocate_attention_lengths(runtime: HiSparseRuntime) -> tuple[torch.Tensor, torch.Tensor] | None:
    # 只有 C8（int8/FP8）路径需要 attention 长度表，其它 dtype 返回 None 表示不启用。
    if runtime.kv_dtype not in (torch.int8, torch.float8_e4m3fn):
        return None
    # 返回 (逐行长度表, 单元素总行数)：arange 给出第 i 行覆盖 i+1 个 token 的前缀长度。
    return (
        torch.arange(runtime.max_swap_rows + 1, dtype=torch.int32, device=runtime.device),
        torch.empty((1,), dtype=torch.int32, device=runtime.device),
    )


@torch.inference_mode(False)
def prepare_hisparse_workspaces(forward_context: dict[str, Any]) -> None:
    """Create real next-binding storage before Worker memory profiling.

    Core fixes group geometry when loading the model. Retain one scratch owner
    per actual group, and fresh C8 lengths for each consumed binding generation.
    Core's total-consumption measurement includes these retained allocations.
    """
    # 中文说明：在 Worker 做显存 profiling 之前，为每个真实 index group 预先创建
    # resolver workspace 与该 generation 专用的 attention 长度表，使 Core 的
    # 总占用统计能够把这两类常驻分配计算进去。
    from vllm.v1.worker.workspace import current_workspace_manager

    # 遍历 forward_context 中每层挂载的 hisparse_cache，据此定位其 runtime。
    for layer in forward_context.values():
        cache = getattr(layer, "hisparse_cache", None)
        if cache is None:
            continue
        runtime = cache.runtime
        group = runtime.index_group
        workspace = getattr(group, "_ascend_profiled_resolver", None)
        if workspace is None:
            # Identity, not shape, separates groups. The manager key does not
            # retain the runtime or any Host-pool/Graph owner.
            # 用 object() 生成唯一 key：几何相同的 group 也不会误共享同一份 workspace，
            # 且 key 不持有 runtime 引用，避免延长 Host pool / Graph 的生命周期。
            key = ("ascend_hisparse_resolver", object())
            workspace = current_workspace_manager().get_persistent_resource(
                key, lambda runtime=runtime: _allocate_resolver_workspace(runtime)
            )
            group._ascend_profiled_resolver = workspace
        # 每个 runtime 只登记一次 (workspace, 长度表)，后续 create_cache_ops 消费后即删除。
        if not hasattr(runtime, "_ascend_profiled_cache_ops"):
            runtime._ascend_profiled_cache_ops = workspace, _allocate_attention_lengths(runtime)


class AscendHiSparseBackend(HiSparseBackend):
    # Ascend 侧 HiSparse 后端：负责 DMA 提交与拆批、映射页恢复、workspace 及 C8 几何校验。
    # 上层（HiSparse worker / 模型 runner）通过 Core 定义的后端 ABI 调用本类。
    stats_dtype = torch.int64
    # Verified for row and page D2H on the installed A5 runtime. Use this
    # conservative bound so the driver never receives an oversized batch.
    # 单次 D2H 描述符批量的保守上限；超限时拆成多批提交，避免驱动拒绝过大的请求。
    _D2H_BATCH_LIMIT = 2047

    def __init__(self) -> None:
        # 保存提交失败的 DMA 批次（源/目的/长度），借张量引用防止 Core 提前释放底层存储。
        self._failed_dma_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        # ContextVar 携带“当前是否处于 Host→Device 恢复上下文”及所用映射；
        # 使同一线程内的 DMA 提交能区分回写与恢复两个方向。
        self._dma_restore: ContextVar[tuple[bool, MappedHostTensor | None]] = ContextVar(
            "hisparse_dma_restore", default=(False, None)
        )

    @contextmanager
    def host_to_device_dma(self, mapping: MappedHostTensor | None = None):
        # Core's descriptor API shares one entry point for restore and writeback.
        # 进入上下文即声明其后的 swap_blocks_batch 是 Host→Device 恢复；
        # 退出时还原旧状态，因此允许嵌套。
        token = self._dma_restore.set((True, mapping))
        try:
            yield
        finally:
            self._dma_restore.reset(token)

    def check_available(self) -> None:
        # 检查 HiSparse 在 Ascend 上可用：PD 配置、Host 池安装、自定义算子与 resolver 是否就绪。
        from vllm.config import get_current_vllm_config_or_none

        from vllm_ascend import ascend_config
        from vllm_ascend.hisparse.cache_ops import _load_resolver
        from vllm_ascend.hisparse.host_pool import install, validate_hisparse_pd_order
        from vllm_ascend.utils import bootstrap_custom_op_env

        config = get_current_vllm_config_or_none() or ascend_config._INIT_VLLM_CONFIG
        if config is not None:
            # 校验 PD 分离场景下 HiSparse 的角色/启动顺序约束，非法配置直接报错。
            validate_hisparse_pd_order(config)
        # 安装 Host 侧内存池（页锁与设备映射），后续 pin_tensor 依赖它。
        install()
        if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
            # A5 disables the global custom-op selection policy. HiSparse still
            # needs its explicit DMA dependency; load the extension lazily here
            # without changing that policy for unrelated model operators.
            # 懒加载编译扩展以注册 swap_blocks_batch；失败说明未针对当前硬件构建。
            bootstrap_custom_op_env()
            try:
                importlib.import_module("vllm_ascend.vllm_ascend_C")
            except ImportError as error:
                raise RuntimeError("Ascend HiSparse requires the compiled Ascend DMA extension.") from error
            # 加载后仍缺失算子，说明扩展版本与运行时不匹配。
            if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
                raise RuntimeError("Ascend HiSparse requires the Ascend swap_blocks_batch operator.")
        # 确认 AscendC resolver 算子已注册，否则 forward 阶段无法解析常驻性。
        _load_resolver()

    def pin_tensor(self, tensor: torch.Tensor) -> None:
        # 在张量上挂注册对象：锁定 Host 页并建立可被 DMA 使用的设备映射。
        from vllm_ascend.hisparse.host_pool import MappedHostTensor

        tensor._hisparse_registration = MappedHostTensor(tensor)

    def unpin_tensor(self, tensor: torch.Tensor) -> None:
        # 关闭注册以解除页锁定，并移除属性，避免残留悬挂引用。
        registration = tensor._hisparse_registration
        registration.close()
        del tensor._hisparse_registration

    def create_cache_ops(self, runtime: HiSparseRuntime) -> Any:
        # 为 runtime 创建 NPU 算子封装；同 group 内 leader 与 follower 共用一份 workspace。
        from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps

        group = runtime.index_group
        prepared = getattr(runtime, "_ascend_profiled_cache_ops", None)
        # leader 自行分配 workspace（优先复用 profiling 阶段预留的实例）；
        # follower 必须复用 leader 的 workspace，保证同 group 的 scratch 一致。
        if runtime is group.leader:
            workspace = prepared[0] if prepared is not None else _allocate_resolver_workspace(runtime)
        else:
            leader_ops = group.leader.cache_ops
            if not isinstance(leader_ops, HiSparseNPUOps):
                raise RuntimeError("Bind the HiSparse leader before follower caches.")
            workspace = leader_ops.workspace
        # Host 池的注册信息（含设备地址映射），供 DMA 与 gather 做地址换算。
        mapping = runtime.registered_host_pool._hisparse_registration
        # 以下三项是 C8 路径的附加几何信息，非 C8 时保持零值/None。
        attention_capacity = 0
        attention_block_stride = None
        attention_lengths = None
        if runtime.kv_dtype in (torch.int8, torch.float8_e4m3fn):
            from vllm_ascend.hisparse.c8 import c8_storage_view

            # The resolver consumes virtual page rows. Attention consumes dense
            # addresses relative to its own layer view, including any HMA gaps.
            # Qualify the bound geometry once, without adding replay-time work.
            # resolver 按虚拟页行寻址，attention 按本层视图的密集地址寻址（含 HMA 空洞）；
            # 这里一次性确定两者的容量与 block stride，避免 replay 时重复计算。
            view, block, attention_block_stride, _ = c8_storage_view(runtime.hot.cache)
            attention_view, _, _, _ = c8_storage_view(runtime.hot.attention_cache)
            attention_capacity = view.shape[0]
            # 校验 resolver 与 attention 视图几何兼容，否则打包/寻址会错位。
            if block != runtime.hot.block_size or attention_capacity > attention_view.shape[0]:
                raise ValueError("HiSparse C8 resolver and Attention views have incompatible geometry")
            # 同 group 各层共享 C8 索引时，每层页几何必须完全一致，否则跨层索引失效。
            if runtime is not group.leader and (
                attention_capacity != group.leader.cache_ops.attention_capacity
                or attention_block_stride != group.leader.cache_ops.attention_block_stride
            ):
                raise ValueError("Shared HiSparse C8 indices require matching per-layer page geometry")
            # Decode query shapes are bounded by the resolver workspace. These
            # values describe immutable geometry, not the current valid rows.
            # Prepare them before capture and retain them with this binding;
            # a rebind gets its own table and current physical KV span.
            # 长度表描述的是固定几何而非当前有效行，必须在图捕获前准备好并随 binding 保留。
            attention_lengths = prepared[1] if prepared is not None else _allocate_attention_lengths(runtime)
            assert attention_lengths is not None
            # 第二张量唯一元素写入当前物理 KV 跨度（attention 视图的行数）。
            attention_lengths[1].fill_(attention_view.shape[0])
        ops = HiSparseNPUOps(
            mapping,
            workspace,
            attention_capacity=attention_capacity,
            attention_block_stride=attention_block_stride,
            attention_lengths=attention_lengths,
        )
        # workspace 已转交 ops，删除 runtime 上的临时引用，避免重复持有与泄漏。
        if prepared is not None:
            del runtime._ascend_profiled_cache_ops
        return ops

    def validate_kv_cache_config(self, kv_cache_config: KVCacheConfig) -> None:
        # 对每个 Ascend indexer spec 做格式/几何校验（如 C4 不支持、C8 需 K128/block128）。
        from .binding import _validate_indexer_spec, get_hisparse_indexer_specs

        for spec in get_hisparse_indexer_specs(kv_cache_config).values():
            _validate_indexer_spec(spec)

    def prepare_kv_cache_views(
        self,
        kv_cache_config: KVCacheConfig,
        kv_caches: dict[str, Any],
        forward_context: dict[str, Any],
    ) -> None:
        # 在 Core 把张量绑定到层或注册给 connector 之前，替换为对齐后的视图对象。
        from .binding import prepare_hisparse_cache_views

        prepare_hisparse_cache_views(kv_cache_config, kv_caches, forward_context)

    def is_current_stream_capturing(self) -> bool:
        # 供 Core 判断当前是否处于 ACL graph 捕获中，以决定能否插入同步类操作。
        return torch.npu.is_current_stream_capturing()

    def gather_resident_rows(self, source: torch.Tensor, destination: torch.Tensor, row_ids: torch.Tensor) -> None:
        # 按 row_ids 从 Resident 池整行收集到 staging，供后续 H2D 提交使用。
        from .cache_ops import gather_resident_rows

        gather_resident_rows(source, destination, row_ids)

    def swap_blocks_batch(self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor) -> None:
        # 提交一批块级 DMA；direction=1 为 H2D 回写，0 为 D2H 恢复（见 _dma_restore）。
        if self._failed_dma_batches:
            # 之前出现过不确定的部分提交，再提交可能写到错误页，只能重启 worker。
            raise RuntimeError("HiSparse DMA submission previously failed; restart this worker.")
        limit = self._D2H_BATCH_LIMIT
        count = src.size(0)
        # 超限时需按批拆分，这要求三个描述符数组都是等长、连续的一维张量。
        if count > limit and any(t.ndim != 1 or t.size(0) != count or not t.is_contiguous() for t in (src, dst, sizes)):
            raise ValueError("HiSparse DMA split requires equal-length contiguous descriptor arrays.")
        # 处于 host_to_device_dma 上下文时 restoring 为 True，方向翻转为 H2D。
        restoring, mapping = self._dma_restore.get()
        direction = 0 if restoring else 1
        try:
            if mapping is not None:
                # 已映射的 Host 页走 MemFabric sparse_copy，需自行换算地址偏移。
                self._restore_mapped_pages(src, dst, sizes, mapping)
                return
            submit = torch.ops._C_ascend.swap_blocks_batch
            # 未超限则单批异步提交；小批量用 prefer_small_async 降低提交延迟。
            if count <= limit:
                submit(src, dst, sizes, direction, prefer_small_async=True)
                return
            for start in range(0, count, limit):
                end = min(start + limit, count)
                # Keep every chunk on Core's current DMA stream and on the batch API.
                # 分块仍走同一 DMA 流，保证块间顺序与 Core 的完成通知一致。
                submit(src[start:end], dst[start:end], sizes[start:end], direction, prefer_small_async=False)
            logger.info_once("[hisparse] Oversized DMA descriptor batch submitted in bounded chunks.", scope="process")
        except BaseException:
            # Core publishes its completion only after this method returns. Retain
            # the original storage in the process-cached backend on an uncertain
            # partial submit; Core shutdown drains the stream before freeing payloads.
            # 提交可能已部分生效，保留张量引用以免 Core 释放底层存储造成悬空地址。
            self._failed_dma_batches.append((src, dst, sizes))
            raise

    def _restore_mapped_pages(
        self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor, mapping: MappedHostTensor
    ) -> None:
        # 把描述符里的 Host 逻辑偏移换算成映射后的设备地址，再用 sparse_copy 恢复页。
        from memfabric_hybrid import offload

        # Followers import a device mapping. Their CPU tensors only describe the owner's offsets.
        # follower 只拿到设备映射；CPU 张量记录的是 owner 侧偏移，需加上映射基址与 host 地址之差。
        device = mapping.device
        mapped_src = src.to(device=device, non_blocking=True) + (mapping.device_ptr - mapping.host_address)
        device_dst = dst.to(device=device, non_blocking=True)
        # 长度统一转 int32 并搬到设备；count 是单元素标量，值为描述符个数。
        lengths = sizes.to(device=device, dtype=torch.int32, non_blocking=True)
        num_descriptors = src.numel()
        count = torch.full((1,), num_descriptors, dtype=torch.int32, device=device)
        result = offload.sparse_copy(mapped_src, device_dst, lengths, count, device)
        # 非 0 返回码表示拷贝失败，上抛以阻止上层继续使用该批次。
        if result not in (None, 0):
            raise RuntimeError(f"MemFabric HiSparse page restore failed: {result}")


class AscendSharedHostHiSparseBackend(AscendHiSparseBackend):
    """Expose shared Host support during Core cache planning."""

    # 共享 Host 后端：在 Core 规划阶段声明支持多 rank 共用同一 Host 池（TP0 写、其余 rank 读）。
    # 写完成需要跨 TP 同步，因此这里只是能力声明，真正的同步由 worker/connector 负责。
    supports_shared_host_pool = True
