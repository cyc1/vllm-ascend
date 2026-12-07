# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker for vLLM's native CPU KV-cache offloading."""

# =============================================================================
# 【源码阅读导读】NPU<->CPU 批量 DMA 的 Offload Worker
#
# 文件职责：
#   实现上游 OffloadingWorker 接口，把规范化后的 int8 KV 视图在 NPU HBM 与
#   pinned CPU 内存之间搬运。每个方向（store=D2H / load=H2D）各持有一个
#   SingleDirectionNPUOffloadingHandler，内部用 **stream / event / buffer 三类对象池**
#   支撑异步流水，真正的一次搬运是 torch.ops._C_ascend.swap_blocks_batch。
#
# 在整体链路中的位置：
#   上游调度器把 LoadStoreSpec（block id 列表）随 job_id 下发 ->
#   NPUOffloadingWorker.submit_store / submit_load ->
#   SingleDirectionNPUOffloadingHandler.transfer_async 入队 ->
#   get_finished 轮询 event 回收 stream/buffer 并上报 TransferResult。
#   CPU 侧内存要么是 torch pinned allocator（单层），要么是 SharedOffloadRegion mmap（tiering）。
#
# 阅读顺序 / 关键类：
#   1. SingleDirectionNPUOffloadingHandler.transfer_async —— 关键：D2H 前 wait_stream 防半写
#   2. SingleDirectionNPUOffloadingHandler._pointer_descriptors —— block id -> DMA 描述符
#   3. SingleDirectionNPUOffloadingHandler.get_finished / wait —— 完成回收与阻塞等待
#   4. NPUOffloadingWorker.__init__ / _pin_shared_region —— 建张量、pin mmap
#   5. NPUOffloadingWorker.submit_store / submit_load —— 两个方向的对外入口
#
# 关键概念：
#   - swap_blocks_batch(src, dst, sizes, direction)：一次提交 N 段拷贝，方向 0=H2D、1=D2H；
#   - 三个描述符缓冲（batch_src/batch_dst/batch_sizes）都是 pinned int64 CPU 张量；
#   - stream.wait_stream(current_stream)：保证 D2H 能看到模型流上已写完的 KV；
#   - stream.wait_event(上一次 transfer 的 end_event)：同方向内部顺序执行；
#   - _PinnedMmapRegistration：进程级登记表，保证失败回滚时 mmap 不会被提前释放。
#
# 注意：
#   - store 方向是“块 1:N”合并（CPU 侧 blocks_per_chunk 个物理块为一个 chunk），
#     load 方向按单块切分，因此 src/dst 的 blocks_per_chunk 取值不同；
#   - 失败路径必须先 unlink 命名共享内存再关闭 mmap，否则会残留 shm 文件；
#   - get_finished 依赖 deque 的 FIFO 顺序，event 乱序完成时只能等到队首。
# =============================================================================

from __future__ import annotations

import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING

import torch
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.gpu_worker import compute_sub_block_ptrs
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import DevicePointers

# Direction codes shared with csrc/torch_binding.cpp::swap_blocks_batch.
# 【常量】方向码必须与 C++ 算子一致：0 表示 H2D（load），1 表示 D2H（store）。
DIRECTION_H2D = 0
DIRECTION_D2H = 1


def _unlink_created_region_files(mmap_region: SharedOffloadRegion | None) -> None:
    """Detach creator-owned names on abort/shutdown without unmapping pins."""
    # 【函数说明】只删除“创建者”负责的命名共享内存文件，不解除映射本身：
    # 此时可能仍有 native pinned 注册持有该映射，提前 unmap 会导致崩溃。
    if mmap_region is None or not getattr(mmap_region, "_creator", False):
        return
    # 兼容分段映射（_segments）与单文件映射两种形态，逐路径 unlink。
    segments = getattr(mmap_region, "_segments", None)
    paths = [entry[0] for entry in segments] if segments is not None else [mmap_region.mmap_path]
    unlinked = True
    for path in paths:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            unlinked = False
            logger.warning("Failed to unlink shared offload file %s", path, exc_info=True)
    if unlinked:
        # 全部删除成功才清 _creator，避免后续误删同名重建的新文件。
        # A later cleanup must not unlink a replacement using the same name.
        mmap_region._creator = False


@dataclass(eq=False)
class _PinnedMmapRegistration:
    """Own the mapping even when its worker never finishes construction."""

    # 【类说明】进程级“pin 注册凭证”：即使 worker 构造中途失败，也由全局集合
    # 持有 mmap 与已注册张量，保证 native 注册不会随 Python 对象回收而提前释放。
    # mmap_region：被 pin 的共享区域；tensors：已成功注册的视图，需逐个反注册。
    mmap_region: SharedOffloadRegion
    tensors: list[torch.Tensor]

    def unregister(self) -> None:
        # 【方法说明】先同步设备，确保没有在途 DMA 仍引用这些 host 缓冲，再按
        # 逆序逐个解除注册；中途异常会保留未处理列表，供下次重试。
        if self.tensors:
            # A failed sync/unregister must leave both ownership and the
            # remaining range list intact so a later attempt can retry.
            # 中文：sync/unregister 失败时必须保留所有权与尚未处理的范围列表，
            # 这样下次重试还能继续，而不是留下无法回收的悬空注册。
            torch.npu.synchronize()
            while self.tensors:
                torch.ops._C_ascend.unregister_pinned_host_mmap(self.tensors[-1])
                self.tensors.pop()
        # 全部解除后再从全局集合移除，避免注册表里留下悬空凭证。
        with _PINNED_MMAP_REGISTRATIONS_LOCK:
            _PINNED_MMAP_REGISTRATIONS.discard(self)


# A native registration outlives Python worker ownership on failed rollback.
# Keep a process-scoped root until successful unregister, or process exit.
# The lock protects registry membership; ACL calls run outside the lock.
# 【全局】进程级 pin 注册集合与锁：native 注册的生命周期可能长于 worker，
# 失败回滚或进程退出前都由这里持有；锁只保护集合增删，ACL 调用在锁外。
_PINNED_MMAP_REGISTRATIONS: set[_PinnedMmapRegistration] = set()
_PINNED_MMAP_REGISTRATIONS_LOCK = Lock()


@dataclass
class Transfer:
    # 【数据结构】一次在途批量搬运的完整快照，get_finished 依赖它回收资源。
    # job_id：上游任务号；stream：执行本次拷贝的专用 NPU 流。
    job_id: int
    stream: torch.npu.Stream
    # start/end event 用于计时与完成判定；num_bytes 为本次搬运总字节数。
    start_event: torch.npu.Event
    end_event: torch.npu.Event
    num_bytes: int
    # 三个 pinned int64 描述符缓冲区（src/dst/size），回收时归还 buffer 池。
    batch_src: torch.Tensor
    batch_dst: torch.Tensor
    batch_sizes: torch.Tensor


def _new_descriptor_buffers(
    num_copy_ops: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # 【函数说明】按本次拷贝段数分配一组 pinned int64 描述符缓冲区（src/dst/size
    # 各一列）；pinned 是为了让 host 侧地址可直接被 DMA 读取。
    pin_memory = is_pin_memory_available()
    return (
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
    )


def _get_worker_view_factory(
    mmap_region: SharedOffloadRegion,
) -> Callable[[int], torch.Tensor]:
    # 【函数说明】返回“从共享区域切出 worker 视图”的可调用对象；新版上游叫
    # create_next_worker_view，旧版只有 create_next_view，这里做兼容取值。
    create_view = getattr(mmap_region, "create_next_worker_view", None)
    if create_view is None:
        create_view = mmap_region.create_next_view  # type: ignore[attr-defined]
    return create_view


class SingleDirectionNPUOffloadingHandler:
    """Transfer blocks in one direction using an ordered NPU DMA stream."""

    # 【阅读提示】单向 handler：构造时校验 NPU/CPU 两侧都是 int8 二维视图，
    # 且 CPU 每行字节数 = NPU 每行字节数 × blocks_per_chunk（store 方向合并块）。
    # 初始化四个池：stream 池、event 池、描述符 buffer 池，以及一个在途 transfer 队列。
    def __init__(
        self,
        npu_tensors: list[torch.Tensor],
        cpu_tensors: list[torch.Tensor],
        blocks_per_chunk: int,
        kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]],
        npu_to_cpu: bool,
    ) -> None:
        assert len(npu_tensors) == len(cpu_tensors)
        assert npu_tensors

        for npu_tensor, cpu_tensor in zip(npu_tensors, cpu_tensors):
            assert npu_tensor.dtype == torch.int8
            assert npu_tensor.ndim == 2
            assert npu_tensor.device.type == "npu"
            assert cpu_tensor.dtype == torch.int8
            assert cpu_tensor.ndim == 2
            assert cpu_tensor.device.type == "cpu"
            assert cpu_tensor.shape[1] == npu_tensor.shape[1] * blocks_per_chunk

        # Each direction owns its list containers. Clearing one handler during
        # shutdown must not release tensors still used by the other direction.
        # 【属性分组】src/dst 按方向各自持有列表：store 时 src=NPU、dst=CPU，
        # load 时相反；容器互不共享，避免一方 shutdown 误释放另一方的视图。
        self.src_tensors = list(npu_tensors if npu_to_cpu else cpu_tensors)
        self.dst_tensors = list(cpu_tensors if npu_to_cpu else npu_tensors)
        # npu_to_cpu：True 表示 D2H（store），False 表示 H2D（load）。
        self.npu_to_cpu = npu_to_cpu
        # 每组的 canonical 引用，用于把 block id 映射到具体张量。
        self.kv_cache_groups_data_refs = kv_cache_groups_data_refs
        # 两侧“每 chunk 合并几个物理块”：合并只发生在 CPU 侧，故另一端恒为 1。
        self.src_blocks_per_chunk = 1 if npu_to_cpu else blocks_per_chunk
        self.dst_blocks_per_chunk = blocks_per_chunk if npu_to_cpu else 1
        # 传给 C++ 算子的方向码（0=H2D，1=D2H）。
        self.direction = DIRECTION_D2H if npu_to_cpu else DIRECTION_H2D

        # job_id -> end_event 索引，供 wait() 精确阻塞单个任务。
        self._transfer_events: dict[int, torch.npu.Event] = {}
        # FIFO 在途队列：get_finished 只从队首回收，保证上报顺序与提交一致。
        self._transfers: deque[Transfer] = deque()
        # 复用池：stream / event / 三元描述符缓冲，避免每步重复创建与释放。
        self._stream_pool: list[torch.npu.Stream] = []
        self._event_pool: list[torch.npu.Event] = []
        self._buffer_pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def transfer_async(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        dst_spec: LoadStoreSpec,
    ) -> bool:
        # 【阅读提示】异步提交一次批量搬运：
        # 1) 把 block id 列表翻译成 src/dst/size 三列描述符（_pointer_descriptors）；
        # 2) 从池里取 stream 与 start/end event，没有就新建；
        # 3) D2H 必须先 wait_stream(current_stream)，否则可能读到模型流上半写的块；
        # 4) 同一方向内串行：等上一个 transfer 的 end_event；
        # 5) 在专用 stream 上 record start -> swap_blocks_batch -> record end，
        #    随后把 Transfer 记录压入 deque，供 get_finished 轮询回收。
        device_ptrs = src_spec if self.npu_to_cpu else dst_spec
        cpu_spec = dst_spec if self.npu_to_cpu else src_spec
        batch_src, batch_dst, batch_sizes, num_copy_ops, num_transfer_bytes = self._pointer_descriptors(
            device_ptrs, cpu_spec
        )
        src = batch_src[:num_copy_ops]
        dst = batch_dst[:num_copy_ops]
        sizes = batch_sizes[:num_copy_ops]

        stream = self._stream_pool.pop() if self._stream_pool else torch.npu.Stream()
        start_event = self._event_pool.pop() if self._event_pool else torch.npu.Event(enable_timing=True)
        end_event = self._event_pool.pop() if self._event_pool else torch.npu.Event(enable_timing=True)

        if self.npu_to_cpu:
            # KV writes happen on the model stream. D2H must not observe a
            # partially written block.
            # 中文：KV 写入发生在模型流上，D2H 拷贝必须等模型流完成，
            # 否则可能读到只写了一半的 block。
            stream.wait_stream(torch.npu.current_stream())
        if self._transfers:
            stream.wait_event(self._transfers[-1].end_event)

        with torch.npu.stream(stream):
            start_event.record(stream)
            if num_copy_ops > 0:
                torch.ops._C_ascend.swap_blocks_batch(
                    src,
                    dst,
                    sizes,
                    self.direction,
                )
            end_event.record(stream)

        self._transfer_events[job_id] = end_event
        self._transfers.append(
            Transfer(
                job_id=job_id,
                stream=stream,
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_transfer_bytes,
                batch_src=batch_src,
                batch_dst=batch_dst,
                batch_sizes=batch_sizes,
            )
        )
        return True

    def _pointer_descriptors(self, device_ptrs: DevicePointers, cpu_spec: LoadStoreSpec):
        """Translate #56076's resolved device addresses into NPU DMA descriptors.

        Keep group/ref/block order, including empty groups and partial chunks.
        CPU chunks retain the original physical stride; copy sizes are unpadded.
        """
        # 【方法说明】把设备侧已解析地址与 CPU 块 id 组合成三列 DMA 描述符，
        # 保持 group/ref/block 原始顺序（含空组与部分 chunk），并返回统计值。
        assert isinstance(cpu_spec, BlockIDsLoadStoreSpec)
        cpu_blocks = cpu_spec.block_ids
        num_copy_ops = len(device_ptrs.ptrs)
        # 优先复用池中缓冲；容量不足时重新分配，避免越界写。
        batch_src, batch_dst, batch_sizes = (
            self._buffer_pool.pop() if self._buffer_pool else _new_descriptor_buffers(num_copy_ops)
        )
        if batch_src.numel() < num_copy_ops:
            batch_src, batch_dst, batch_sizes = _new_descriptor_buffers(num_copy_ops)
        # 用 numpy 视图原地填充：npu_out 指向目标列，cpu_out 指向源列，无需额外拷贝。
        all_src = batch_src[:num_copy_ops].numpy()
        all_dst = batch_dst[:num_copy_ops].numpy()
        all_sizes = batch_sizes[:num_copy_ops].numpy()
        npu_out, cpu_out = (all_src, all_dst) if self.npu_to_cpu else (all_dst, all_src)
        npu_out[:] = device_ptrs.ptrs
        all_sizes[:] = device_ptrs.sizes
        # 逐组推进 CPU 块偏移；skip 处理块索引未对齐到 chunk 边界的起始偏移。
        blocks_per_chunk = self.dst_blocks_per_chunk if self.npu_to_cpu else self.src_blocks_per_chunk
        cpu_offset = 0
        op_offset = 0
        assert len(device_ptrs.group_block_counts) == len(self.kv_cache_groups_data_refs)
        for group_size, n_refs, block_idx, refs in zip(
            device_ptrs.group_block_counts,
            device_ptrs.group_data_ref_counts,
            device_ptrs.block_indices,
            self.kv_cache_groups_data_refs,
        ):
            assert n_refs == len(refs)
            # 空组没有实际拷贝，但保持枚举位置不变即可（cpu_offset 不前进）。
            if group_size == 0:
                continue
            skip = block_idx % blocks_per_chunk
            num_chunks = cdiv(group_size + skip, blocks_per_chunk)
            group_blocks = cpu_blocks[cpu_offset : cpu_offset + num_chunks]
            assert len(group_blocks) == num_chunks
            for ref in refs:
                # compute_sub_block_ptrs 把 chunk 级地址拆成逐 ref 的子块地址。
                end = op_offset + group_size
                compute_sub_block_ptrs(
                    group_blocks,
                    blocks_per_chunk,
                    cpu_out[op_offset:end],
                    (self.dst_tensors if self.npu_to_cpu else self.src_tensors)[ref.tensor_idx],
                    skip_count=skip,
                )
                op_offset = end
            cpu_offset += num_chunks
        assert cpu_offset == len(cpu_blocks)
        assert op_offset == num_copy_ops
        return batch_src, batch_dst, batch_sizes, num_copy_ops, int(device_ptrs.sizes.sum())

    def get_finished(self) -> list[TransferResult]:
        # 【阅读提示】只从队首按 FIFO 回收已完成的 transfer（end_event.query() 为真）。
        # 回收动作：计算耗时 -> 生成 TransferResult -> 把 stream/event/buffer 还回池中，
        # 并清掉 job_id 到 event 的索引。非队首完成的任务会等待，保证顺序一致。
        results: list[TransferResult] = []
        while self._transfers and self._transfers[0].end_event.query():
            transfer = self._transfers.popleft()
            transfer_time = transfer.start_event.elapsed_time(transfer.end_event) * 1e-3
            results.append(
                TransferResult(
                    job_id=transfer.job_id,
                    success=True,
                    transfer_size=transfer.num_bytes,
                    transfer_time=transfer_time,
                )
            )
            self._stream_pool.append(transfer.stream)
            self._event_pool.extend((transfer.end_event, transfer.start_event))
            self._buffer_pool.append(
                (
                    transfer.batch_src,
                    transfer.batch_dst,
                    transfer.batch_sizes,
                )
            )
            del self._transfer_events[transfer.job_id]
        return results

    def wait(self, job_ids: set[int]) -> None:
        # 【阅读提示】按 job_id 找到对应 end_event 并同步阻塞，供上游要求
        # “本步必须完成”的场景使用；与 get_finished 的异步轮询互为补充。
        for job_id in job_ids:
            event = self._transfer_events.get(job_id)
            if event is not None:
                event.synchronize()

    def shutdown(self) -> None:
        # 【方法说明】阻塞等待所有在途 transfer 完成后才清空池与张量引用，
        # 防止 DMA 仍在访问已被释放的 host 缓冲。
        while self._transfers:
            self._transfers.popleft().end_event.synchronize()
        self._transfer_events.clear()
        self._stream_pool.clear()
        self._event_pool.clear()
        self._buffer_pool.clear()
        self.src_tensors = []
        self.dst_tensors = []


class NPUOffloadingWorker(OffloadingWorker):
    """Native CPU offloading worker backed by Ascend batched DMA."""

    # 【类说明】OffloadingWorker 的 Ascend 实现：持有所有 canonical 张量的
    # NPU/CPU 双份视图，把 store/load 分派给两个单向 handler，并统一汇报
    # get_finished / wait / shutdown。CPU 侧来源由构造参数决定（pinned 或 mmap）。
    # 【阅读提示】构造期完成三件事：
    # 1) 为每个 canonical 张量准备 CPU 侧对应张量（有 mmap 就从共享区域切 worker view，
    #    否则新建 pinned int8 [num_cpu_blocks, npu_page*blocks_per_chunk]）；
    # 2) 视配置把共享 mmap 段注册为 pinned host 内存（_pin_shared_region）；
    # 3) 建立 store / load 两个 SingleDirectionNPUOffloadingHandler。
    # except 分支按“先 unlink 命名文件、再 shutdown handler 释放视图、再 unpin、最后 cleanup”
    # 的顺序回滚，顺序反了会因导出缓冲导致 mmap.close() 失败。
    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        blocks_per_chunk: int,
        num_cpu_blocks: int,
        mmap_region: SharedOffloadRegion | None = None,
        pin_shared_mmap: bool = False,
        worker_slot_only: bool = False,
    ) -> None:
        # 【属性分组】共享区域及 pin 状态：_mmap_pinned 标记是否注册成功；
        # _pinned_tensors 保留已注册视图；_pinned_registration 是进程级凭证。
        self._mmap_region = mmap_region
        self._mmap_pinned = False
        self._pinned_tensors: list[torch.Tensor] = []
        self._pinned_registration: _PinnedMmapRegistration | None = None
        pin_memory = is_pin_memory_available()
        logger.info("Allocating %d CPU tensors...", len(kv_caches.tensors))

        npu_tensors: list[torch.Tensor] = []
        cpu_tensors: list[torch.Tensor] = []
        try:
            # 有共享区域时取到“切 worker 视图”的工厂，否则走 pinned 分配分支。
            create_worker_view = _get_worker_view_factory(mmap_region) if mmap_region is not None else None
            for kv_cache_tensor in kv_caches.tensors:
                # 校验 canonical 视图：必须是 [blocks, page_bytes] 的 int8 二维视图。
                npu_page_size_bytes = kv_cache_tensor.page_size_bytes
                npu_tensor = kv_cache_tensor.tensor
                if npu_tensor.dtype != torch.int8 or npu_tensor.ndim != 2:
                    raise ValueError(
                        "Canonical NPU KV cache tensors must be two-dimensional "
                        f"int8 views, got shape={tuple(npu_tensor.shape)}, "
                        f"dtype={npu_tensor.dtype}"
                    )
                if npu_tensor.shape[1] != npu_page_size_bytes:
                    raise ValueError(
                        "Canonical NPU KV cache page size mismatch: "
                        f"shape[1]={npu_tensor.shape[1]}, "
                        f"page_size_bytes={npu_page_size_bytes}"
                    )
                cpu_page_size_bytes = npu_page_size_bytes * blocks_per_chunk

                # 有共享 mmap 就零拷贝切视图，否则分配 pinned CPU 缓冲（可能较慢）。
                if create_worker_view is not None:
                    cpu_tensor = create_worker_view(cpu_page_size_bytes)
                else:
                    start_time = time.monotonic()
                    cpu_tensor = torch.zeros(
                        (num_cpu_blocks, cpu_page_size_bytes),
                        dtype=torch.int8,
                        device="cpu",
                        pin_memory=pin_memory,
                    )
                    logger.debug(
                        "Allocated pinned CPU tensor %d x %d (%.2f GB): %.3f s",
                        num_cpu_blocks,
                        cpu_page_size_bytes,
                        num_cpu_blocks * cpu_page_size_bytes / 1e9,
                        time.monotonic() - start_time,
                    )

                npu_tensors.append(npu_tensor)
                cpu_tensors.append(cpu_tensor)

            # 可选：把共享 mmap 段注册成 pinned host 内存，让 DMA 免去 host staging。
            self._pin_shared_region(pin_shared_mmap, worker_slot_only)

            # 【属性】两个方向各持一个 handler：store=D2H、load=H2D，共用同一组张量视图。
            self._store_handler = SingleDirectionNPUOffloadingHandler(
                npu_tensors=npu_tensors,
                cpu_tensors=cpu_tensors,
                blocks_per_chunk=blocks_per_chunk,
                kv_cache_groups_data_refs=kv_caches.group_data_refs,
                npu_to_cpu=True,
            )
            self._load_handler = SingleDirectionNPUOffloadingHandler(
                npu_tensors=npu_tensors,
                cpu_tensors=cpu_tensors,
                blocks_per_chunk=blocks_per_chunk,
                kv_cache_groups_data_refs=kv_caches.group_data_refs,
                npu_to_cpu=False,
            )
        except Exception:
            # Initialization has aborted, so no scheduler should attach later.
            # Unlink separately: failed handler/unpin cleanup must not leak
            # named shm files, while native registrations still need the mmap.
            # 中文：初始化已中止，之后不会再有调度器附着。这里单独 unlink 文件名：
            # 即便 handler/unpin 清理失败也不能泄漏具名共享内存，同时原生注册
            # 仍然需要这块 mmap 存活。
            _unlink_created_region_files(mmap_region)
            # Construction failed before worker ownership became visible to
            # the connector. Drop any handler-owned tensor views before
            # closing the mapping, otherwise mmap.close() can fail with an
            # exported-buffer error and leave a stale shm file behind.
            # 中文：构造在 worker 暴露给 connector 之前就失败了。关闭映射前先
            # 释放 handler 持有的张量视图，否则 mmap.close() 会因导出缓冲报错，
            # 并遗留过期的 shm 文件。
            for handler_name in ("_store_handler", "_load_handler"):
                handler = getattr(self, handler_name, None)
                if handler is not None:
                    handler.shutdown()
            # Failed sync/unregister must skip mmap cleanup: native registrations
            # still need the mapping, retained by the process-scoped owner.
            # 中文：sync/unregister 失败时不能清理 mmap：原生注册仍需要该映射，
            # 由进程级所有者继续持有，供重试或进程退出时处理。
            self._unpin_shared_region()
            if mmap_region is not None:
                mmap_region.cleanup()
                self._mmap_region = None
            raise

    def _pin_shared_region(self, pin_shared_mmap: bool, worker_slot_only: bool) -> None:
        # 【阅读提示】把 SharedOffloadRegion 的 mmap 段交给 aclrtHostRegisterV2 pin 住，
        # 让 DMA 直接以 pinned 方式访问，避免每块拷贝时的 host 侧 staging。
        # worker_slot_only 为真且能枚举 slot 时只 pin 本 rank 的槽位，否则 pin 整块区域。
        # 能力不足（缺 aclrtMemcpyBatchAsync / aclrtHostRegisterV2）时降级为 pageable mmap。
        if self._mmap_region is None or not pin_shared_mmap:
            return
        try:
            supported = torch.ops._C_ascend.supports_eccpu_offload()
        except Exception:
            logger.warning(
                "KV offload shared mmap pinning is unavailable; using pageable mmap",
                exc_info=True,
            )
            return
        if not supported:
            logger.warning(
                "KV offload shared mmap pinning requires aclrtMemcpyBatchAsync "
                "and aclrtHostRegisterV2; using pageable mmap"
            )
            return

        slot_ranges = getattr(self._mmap_region, "iter_worker_slot_ranges", None)
        use_worker_slots = bool(worker_slot_only and self._mmap_region.rank is not None and slot_ranges is not None)
        if use_worker_slots and slot_ranges is not None:
            try:
                tensors = [self._mmap_region.base_tensor[offset : offset + length] for offset, length in slot_ranges()]
            except Exception:
                logger.warning(
                    "Failed to build worker slot ranges; pinning the whole region",
                    exc_info=True,
                )
                use_worker_slots = False
                tensors = [self._mmap_region.base_tensor]
        else:
            tensors = [self._mmap_region.base_tensor]

        # 先登记进程级凭证再执行注册，保证注册失败时映射仍有所有者。
        if self._pinned_registration is None:
            registration = _PinnedMmapRegistration(self._mmap_region, self._pinned_tensors)
            with _PINNED_MMAP_REGISTRATIONS_LOCK:
                _PINNED_MMAP_REGISTRATIONS.add(registration)
            self._pinned_registration = registration

        # 逐个张量注册；任一失败立即回滚已注册部分，降级为 pageable mmap。
        try:
            for tensor in tensors:
                torch.ops._C_ascend.register_pinned_host_mmap(tensor)
                # Retain each registered view until unregister succeeds.
                # 中文：注册成功一个就持有一个视图，直到 unregister 成功才释放，
                # 避免 Python 侧提前回收张量导致原生注册悬空。
                self._pinned_tensors.append(tensor)
                self._mmap_pinned = True
        except Exception:
            logger.warning(
                "Failed to pin shared offload mmap; rolling back registrations",
                exc_info=True,
            )
            self._unpin_shared_region()
            return

        pinned_bytes = sum(tensor.numel() * tensor.element_size() for tensor in self._pinned_tensors)
        logger.info(
            "Pinned shared offload mmap %s %.2f GB in %d range(s)",
            "worker slots" if use_worker_slots else "whole region",
            pinned_bytes / 1e9,
            len(self._pinned_tensors),
        )

    def _unpin_shared_region(self) -> None:
        # 【方法说明】通过进程级凭证解除所有 native pin 注册并清空状态；未注册
        # 过则直接返回。unregister 内部失败会保留状态，供后续重试。
        if self._pinned_registration is None:
            return
        self._pinned_registration.unregister()
        self._pinned_registration = None
        self._mmap_pinned = False
        logger.info("Unpinned shared offload mmap")

    def submit_store(
        self,
        job_id: int,
        device_ptrs: DevicePointers | GPULoadStoreSpec,
        dst_spec: LoadStoreSpec,
    ) -> bool:
        # 【阅读提示】store 入口：device -> CPU，直接复用 D2H handler 的异步提交，
        # 不做同步等待，完成情况由 get_finished 轮询汇报。
        return self._store_handler.transfer_async(job_id, device_ptrs, dst_spec)

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers | GPULoadStoreSpec,
        expedited: bool = False,
    ) -> bool:
        # 【阅读提示】load 入口：CPU -> device，走 H2D handler。
        # 上游 expedited=True 表示“本步同步完成”，此处统一用一条 load 路径满足该语义，
        # 调用方需要在 forward 前通过 wait()/event 保证数据已就位。
        # vLLM main submits step-synchronous loads with `expedited=True`; this
        # worker keeps a single load path and honours the same contract.
        return self._load_handler.transfer_async(job_id, src_spec, device_ptrs)

    def get_finished(self) -> list[TransferResult]:
        # 【方法说明】合并两个方向各自的完成列表上报；顺序为 store 在前、load 在后。
        return self._store_handler.get_finished() + self._load_handler.get_finished()

    def wait(self, job_ids: set[int]) -> None:
        # 【方法说明】两个方向分别阻塞等待给定 job，直到其 end_event 完成。
        self._store_handler.wait(job_ids)
        self._load_handler.wait(job_ids)

    def shutdown(self) -> None:
        # 【方法说明】释放顺序：先 unlink 命名文件，再依次 shutdown 两个 handler，
        # 最后 unpin 并 cleanup mmap；嵌套 try/finally 保证后两步一定执行。
        # No new scheduler/worker attachment is needed during shutdown.
        # Existing mappings remain valid even if releasing a pin fails below.
        _unlink_created_region_files(self._mmap_region)
        try:
            self._store_handler.shutdown()
        finally:
            try:
                self._load_handler.shutdown()
            finally:
                # Failed sync/unregister intentionally skips cleanup below.
                # The registration owner keeps the mmap alive for retry or exit.
                # 中文：sync/unregister 失败时有意跳过下面的清理：注册所有者
                # 继续持有 mmap，供重试或进程退出时再释放。
                self._unpin_shared_region()
                # Drop all mmap-backed tensor views before closing the mapping.
                # 中文：关闭映射前先释放所有基于 mmap 的张量视图，防止 close 报错。
                if self._mmap_region is not None:
                    self._mmap_region.cleanup()
                    self._mmap_region = None
