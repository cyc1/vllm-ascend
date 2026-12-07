# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend specs for vLLM's native KV-cache offloading."""

# =============================================================================
# 【源码阅读导读】原生 Offload 的 Ascend Spec 替换层（CPU 池 -> NPU DMA）
#
# 文件职责：
#   用最小改动把上游 vLLM 的两套 offloading spec 换到 Ascend 平台上：
#     CPUOffloadingSpec    -> NPUOffloadingSpec        （单层 CPU offload）
#     TieringOffloadingSpec-> NPUTieringOffloadingSpec （CPU 主层 + vLLM 次级层）
#   只替换 create_worker/get_manager 这两个真正接触加速器与共享内存的方法，
#   其余准入、淘汰（LRU）、事件统计逻辑全部继承上游。
#
# 在整体链路中的位置：
#   AscendOffloadingConnector（offloading_connector.py）由上游连接器建立 spec；
#   spec.get_manager() 产生调度器侧的 OffloadingManager，
#   spec.get_worker()/create_worker() 产生 worker 侧 NPUOffloadingWorker（cpu_npu.py）。
#   因此本文件是“上层（连接器/调度器）与底层 DMA worker”之间的装配点。
#
# 阅读顺序 / 关键类：
#   1. _NPUWorkerMixin           —— 惰性创建并缓存 NPUOffloadingWorker
#   2. NPUOffloadingSpec         —— 单层：pinned host tensor 直连
#   3. NPUTieringOffloadingSpec  —— 多层：SharedOffloadRegion mmap + 次级层工厂
#
# 关键概念：
#   - SharedOffloadRegion：调度器与所有 worker 通过同名 backing 文件共享同一块 CPU 内存；
#   - replicated_layout：上游单副本布局开关，要求各 rank 字节级复制，开启后可少一份拷贝；
#   - REGION_SEGMENTS / populate_shard：共享区域的分段映射与分片填充；
#   - barrier：worker 填充完成后才允许调度器打开文件，否则文件会被提前 unlink。
#
# 注意：
#   - 调度器与 worker 必须使用完全相同的 backing 文件与分段参数，否则地址对不上；
#   - 单层 spec 明确不启用 shared region（保持上游 replicated_layout 关闭）；
#   - 任何初始化失败都要回滚已创建的 tier/mmap，避免残留命名共享内存。
# =============================================================================

from __future__ import annotations

from typing_extensions import override
from vllm.logger import logger
from vllm.v1.kv_offload.base import CanonicalKVCaches, OffloadingManager, OffloadingWorker
from vllm.v1.kv_offload.cpu import spec as cpu_spec
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec as _CPUOffloadingSpec
from vllm.v1.kv_offload.tiering import spec as tiering_spec
from vllm.v1.kv_offload.tiering.spec import (
    TieringOffloadingSpec as _TieringOffloadingSpec,
)

from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu import (
    NPUOffloadingWorker,
)


class _NPUWorkerMixin:
    """Replace only the accelerator worker and upstream platform gate."""

    # 【类说明】worker 侧的惰性装配混入：只覆盖 create_worker 与 get_worker，
    # 不触碰上游 spec 的准入、淘汰与事件逻辑。两个子类各自决定用 pinned 张量
    # 还是共享 mmap，其余行为完全继承。
    # 已创建的 worker 单例；None 表示尚未初始化，跨多次 get_worker 调用复用。
    _worker: NPUOffloadingWorker | None

    def create_worker(
        self,
        kv_caches: CanonicalKVCaches,
    ) -> NPUOffloadingWorker:
        # 【方法说明】抽象钩子：由子类返回真正的 NPUOffloadingWorker，
        # 本混入不关心底层是 pinned 分配还是共享 mmap。
        raise NotImplementedError

    def get_worker(
        self,
        kv_caches: CanonicalKVCaches,
    ) -> OffloadingWorker:
        # 【方法说明】延迟创建并缓存 worker：首次调用才构造，后续直接返回同一实例。
        # 上游可能多次调用，必须保持幂等，避免重复分配 CPU 缓冲与注册 pin。
        if self._worker is None:
            self._worker = self.create_worker(kv_caches)
        return self._worker


class NPUOffloadingSpec(_NPUWorkerMixin, _CPUOffloadingSpec):
    """Single CPU-tier offloading with pinned host tensors and NPU DMA."""

    # 【类说明】单层 CPU offload 的 Ascend 版本：CPU 池仍是普通 pinned 内存，
    # 不涉及共享 mmap。上游 CPUOffloadingSpec 负责调度侧，这里只替换 worker。
    # 关键约束：必须保持上游 replicated_layout 关闭，因为本 spec 没有共享区域。
    @override
    def create_worker(
        self,
        kv_caches: CanonicalKVCaches,
    ) -> NPUOffloadingWorker:
        # 【方法说明】构造单层 DMA worker：CPU 容量由 num_chunks 决定，每个
        # manager block 含 blocks_per_chunk 个物理块；不传 mmap_region。
        # Keep the single-tier path on PyTorch's pinned allocator. This spec
        # does not use a shared mmap, so upstream's _uses_shared_region() gate
        # keeps replicated_layout disabled.
        return NPUOffloadingWorker(
            kv_caches=kv_caches,
            blocks_per_chunk=self.blocks_per_chunk,
            num_cpu_blocks=self.num_chunks,
        )


class NPUTieringOffloadingSpec(_NPUWorkerMixin, _TieringOffloadingSpec):
    """CPU primary tier plus vLLM secondary tiers on Ascend NPU."""

    # 【类说明】多层 offload：主层是共享 mmap 的 CPU 池，次级层由 vLLM 工厂创建。
    # 与单层 spec 的差别在于调度器与所有 worker 必须使用同一套 SharedOffloadRegion，
    # 且上游把单文件映射硬编码在 get_manager 中，需要在此重建分段版本。
    # 缓存的调度器侧 manager；None 表示尚未构建（或构建失败已回滚）。
    _manager: OffloadingManager | None

    def _uses_shared_region(self) -> bool:
        # 【方法说明】向上游宣称“本 spec 使用共享区域”，使上游放心启用单副本布局；
        # tiering 下主层由调度器与各 worker 共享同一 mmap，因此恒为 True。
        # Unlike the CPU-only NPU spec, tiering always connects every worker
        # and the scheduler-side primary tier through SharedOffloadRegion.
        # Advertising that fact lets upstream safely enable its single-copy
        # layout for configurations it has certified as byte-replicated
        # (currently pure MLA under the supported TP topology).
        return True

    def _create_shared_region(self, rank: int | None) -> SharedOffloadRegion:
        # 【方法说明】按统一参数创建/附着共享区域：rank=None 是调度器侧，
        # 负责创建 backing 文件；rank 为整数是 worker 侧，打开同一批文件。
        # 两端参数必须逐项一致，否则段偏移与大小对不上。
        region_kwargs = dict(
            engine_id=self._engine_id,
            num_chunks=self.num_chunks,
            rank=rank,
            kv_bytes_per_chunk=self.kv_bytes_per_chunk,
            cpu_page_size=self.cpu_page_size_per_worker,
        )
        # 探测上游是否支持分段映射；旧版没有这些常量时退回单文件映射。
        # The scheduler must use exactly the same backing files as workers.
        # v0.32 predates segmented mappings and sharded population.
        num_segments = getattr(cpu_spec, "REGION_SEGMENTS", getattr(cpu_spec, "_REGION_SEGMENTS", None))
        if num_segments is not None:
            # 仅在复制布局下按 (rank, world_size) 分片填充，否则让上游统一填充。
            region_kwargs.update(
                num_segments=num_segments,
                populate_shard=(
                    (self.config.parallel.rank, self.config.parallel.world_size)
                    if rank is not None and self.replicated_layout
                    else None
                ),
            )
        return SharedOffloadRegion(**region_kwargs)

    def get_manager(self) -> OffloadingManager:
        # 【方法说明】构建调度器侧 TieringOffloadingManager：先建共享 mmap 与主层，
        # 再按配置创建次级层，最后组合并缓存。构建失败必须完整回滚资源。
        # Upstream hardcodes its single-file mapping inside get_manager.
        # Reuse its managers with the same segmented region as NPU workers,
        # without changing upstream module globals or secondary-tier logic.
        if self._manager is not None:
            return self._manager
        if int(self.extra_config.get("store_threshold", 0)) >= 2:
            # 上游 tiering 不支持二阶存储阈值；提前报错而不是静默忽略配置。
            raise ValueError("store_threshold is not supported for TieringOffloadingSpec")

        scheduler_mmap = None
        primary_tier = None
        secondary_tiers = []
        try:
            # 调度器侧建映射：rank=None 表示由本进程创建并持有 backing 文件。
            scheduler_mmap = self._create_shared_region(rank=None)
            self._scheduler_mmap = scheduler_mmap
            primary_kwargs = dict(
                num_chunks=self.num_chunks,
                cache_policy=self.eviction_policy,
                cache_policy_module_path=self.cache_policy_module_path,
                enable_events=self.kv_events_config.enable_kv_cache_events,
                mmap_region=scheduler_mmap,
            )
            # cpu_info 只在部分上游版本存在，存在时透传给主层做容量决策。
            if hasattr(self, "cpu_info"):
                primary_kwargs["info"] = self.cpu_info
            primary_tier = tiering_spec.CPUPrimaryTierOffloadingManager(**primary_kwargs)

            primary_kv_view = primary_tier.get_kv_memoryview()
            # 次级层通过工厂创建，需要主层 KV 视图建立跨层映射关系。
            for i, tier_config in enumerate(self.secondary_tier_configs):
                tier = tiering_spec.SecondaryTierFactory.create_secondary_tier(tier_config, primary_kv_view, self)
                secondary_tiers.append(tier)
                logger.info("Created secondary tier #%d (%s)", i, tier.tier_type)

            manager_kwargs = dict(primary_tier=primary_tier, secondary_tiers=secondary_tiers)
            if hasattr(self, "tier_poll_interval_s"):
                manager_kwargs["tier_poll_interval_s"] = self.tier_poll_interval_s
            self._manager = tiering_spec.TieringOffloadingManager(**manager_kwargs)
        except Exception:
            # 逆序回滚：次级层 -> 主层 -> mmap；每步独立捕获，避免掩盖原始异常。
            for tier in reversed(secondary_tiers):
                try:
                    tier.shutdown()
                except Exception:
                    logger.exception("Failed to shut down secondary tier during initialization cleanup")
            if primary_tier is not None:
                try:
                    primary_tier.shutdown()
                except Exception:
                    logger.exception("Failed to shut down primary tier during initialization cleanup")
            elif scheduler_mmap is not None:
                try:
                    scheduler_mmap.cleanup()
                except Exception:
                    logger.exception("Failed to clean up scheduler mmap during initialization cleanup")
            self._scheduler_mmap = None
            raise

        logger.info(
            "Created TieringOffloadingManager with primary tier (%s, %s chunks) and %s secondary tier(s)",
            self.eviction_policy,
            self.num_chunks,
            len(secondary_tiers),
        )
        return self._manager

    @override
    def create_worker(
        self,
        kv_caches: CanonicalKVCaches,
    ) -> NPUOffloadingWorker:
        # 【方法说明】为当前 rank 打开共享区域并构造 worker。rank 的选择必须与
        # 调度器分片方式一致，否则两端读写同一块内存时偏移会错位。
        # Match the scheduler's rank-based layout, regardless of device selection.
        rank = 0 if self.replicated_layout else self.config.parallel.rank

        # 解析 pin_shared_mmap：兼容 "false"/"no"/"0" 字符串与布尔值两种写法。
        pin_shared_mmap = self.extra_config.get("pin_shared_mmap", False)
        if isinstance(pin_shared_mmap, str):
            pin_shared_mmap = pin_shared_mmap.lower() not in ("0", "false", "no")
        else:
            pin_shared_mmap = bool(pin_shared_mmap)

        try:
            worker_mmap = self._create_shared_region(rank)
        except Exception:
            # 本 rank 建图失败也要放行其他等待填充的 rank，否则会集体卡在 barrier。
            # Release peers waiting for population even when this rank fails.
            try:
                cpu_spec._all_workers_barrier()
            except Exception:
                logger.warning("Failed to release peers after shared-region initialization failure", exc_info=True)
            raise
        try:
            # 填充完成后再同步：过早把 barrier 传进 SharedOffloadRegion 会让文件
            # 在调度器打开前被 unlink；填充期间必须保留 backing 路径。
            # EngineCore creates the scheduler after workers initialize caches.
            # Passing this barrier into SharedOffloadRegion would unlink files
            # before the scheduler can open them. Synchronize after population
            # instead, and retain backing paths until the creator shuts down.
            cpu_spec._all_workers_barrier()
        except Exception:
            # 同步失败说明集群状态异常：先清理本 rank 的 mmap 再向上抛出。
            worker_mmap.cleanup()
            raise
        # worker_slot_only：非复制布局时每个 worker 只访问自己的槽位，避免跨 rank 干扰。
        return NPUOffloadingWorker(
            kv_caches=kv_caches,
            blocks_per_chunk=self.blocks_per_chunk,
            num_cpu_blocks=self.num_chunks,
            mmap_region=worker_mmap,
            pin_shared_mmap=pin_shared_mmap,
            worker_slot_only=not self.replicated_layout,
        )
