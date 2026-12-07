# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker ownership, selected by the external connector factory."""

# =============================================================================
# 【源码阅读导读】Ascend HiSparse Worker
#
# 文件职责：
#   替换上游 HiSparse worker：接管 shared MemFabric Host 区、
#   Ascend DMA、mapped registration H2D 与跨 TP 写完成同步。
#
# 在整体链路中的位置：
#   HiSparseConnector 在 WORKER 角色创建本类。
#
# 阅读顺序 / 关键类：
#   1. initialize；
#   2. _init_dma；
#   3. _restore_pages；
#   4. _finish_previous_step。
#
# 关键概念：
#   - Host pool：TP0 为 writer；
#   - DMA：Ascend 批量拷贝；
#   - page：HiSparse 的 Host 页。
#
# 注意：
#   - 必须与 MemFabric MooncakeConnectorV2 的顺序配合。
# =============================================================================

from __future__ import annotations

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core

from vllm_ascend.hisparse.backend import initialize_worker_dma
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd


# Ascend 版 HiSparse worker：在 Core worker 之上接管共享 Host 区、Ascend DMA 与
# 跨 TP 的 Host 写完成同步；TP0 是唯一 writer，其余 rank 从同一 Host 区只读恢复。
class AscendHiSparseConnectorWorker(_core.HiSparseConnectorWorker):
    def initialize(
        self,
        cache_handles,
        cache_layer_names,
        max_num_reqs,
        host_num_blocks,
        device,
        pinned_host_pools,
        *,
        shared_host_region=None,
        is_host_writer=True,
    ):
        # 从首个 cache handle 定位 Host 池：shared 区或 memfabric PD 才需要接管 manager。
        pool = cache_handles[0].runtime.host_pool
        manager = None
        if shared_host_region is not None or uses_memfabric_pd(pool.vllm_config.kv_transfer_config):
            # manager 自带 writer 身份，覆盖调用方传入的 is_host_writer。
            manager = AscendHiSparseOffloadManager.from_host_pool(pool)
            is_host_writer = manager.is_host_writer
        # 交给 Core 完成池/页表初始化；共享区由本类另行持有，故 shared_host_region 传 None。
        super().initialize(
            cache_handles,
            cache_layer_names,
            max_num_reqs,
            host_num_blocks,
            device,
            pinned_host_pools,
            shared_host_region=None,
            is_host_writer=is_host_writer,
        )
        # 记录层名与共享区；只有共享模式才需要写完成同步张量。
        self.cache_layer_names = tuple(cache_layer_names)
        self.shared_host_region = manager.shared_region if manager is not None else None
        # 1 元素 device 标志：通过 TP 广播把 writer 的写完成传播给其他 rank。
        self._host_write_sync = (
            torch.zeros(1, dtype=torch.int32, device=device) if self.shared_host_region is not None else None
        )

    def _init_dma(self):
        # 在 Core 的 DMA 初始化之后注入 Ascend DMA（含 RecycledGroupInvalidator 等）。
        super()._init_dma()
        initialize_worker_dma(self)

    def _restore_pages(self, transfers):
        # 非 writer 从共享 Host 区恢复页时，需要带上该区的 mapped registration 做 H2D。
        mapping = None
        if self.shared_host_region is not None and not self.is_host_writer:
            mapping = self.shared_host_region.base_tensor._hisparse_registration
        # 在 host_to_device_dma 上下文内切换映射，退出时自动恢复默认源。
        with self.backend.host_to_device_dma(mapping):
            super()._restore_pages(transfers)

    def invalidate_blocks(self, block_ids, request_state_indices):
        # 优先走批量失效器；未绑定或校验失败时回退到 Core 的逐块失效。
        owner = getattr(self, "_ascend_recycled_invalidator", None)
        if owner is None or not owner.try_call(self, block_ids, request_state_indices):
            return super().invalidate_blocks(block_ids, request_state_indices)

    def _finish_previous_step(self) -> None:
        # 每步收尾先跑 Core 逻辑，再在共享模式下做跨 TP 的写完成同步。
        super()._finish_previous_step()
        if self.shared_host_region is not None:
            # All ranks must observe TP0's completed local Host writes before reading Source.
            # 先本地等待 writer 的 host_write_event，保证读 Source 前 Host 数据已落盘。
            torch.accelerator.current_stream().wait_event(self.host_write_event)
            # 再广播一次，确保所有 rank 都跨过 writer 的写完成点。
            _core.get_tp_group().broadcast(self._host_write_sync, src=0)
