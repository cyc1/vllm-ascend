# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Batch recycled Host-slot invalidation within Core's worker lifecycle."""

# =============================================================================
# 【源码阅读导读】HiSparse 回收块失效
#
# 文件职责：
#   维护被回收 block 的失效集合，避免旧 KV 被再次读到。
#
# 在整体链路中的位置：
#   HiSparse worker/backend 在 block 回收后使用。
#
# 阅读顺序 / 关键类：
#   1. RecycledGroupInvalidator；
#   2. _normalize_blocks。
#
# 关键概念：
#   - recycled block：已归还但可能仍被视图引用的 block；
#   - invalidator：按 group 标记失效。
#
# 注意：
#   - 并发更新要加锁；失效必须在 block 复用前生效。
# =============================================================================

import operator

import torch
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import logger
from vllm.triton_utils import triton
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.ops.triton.hisparse import _invalidate_recycled_groups
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

# 内核参数：每次最多 8 个 block（2 的幂，便于位运算）、hot 维 tile 256、
# int32 页号上限，以及 Triton JIT 对指针的 16 字节对齐要求。
_BLOCK_BUCKET = 8
_TILE = 256
_INT32_MAX = 2**31 - 1
_JIT_POINTER_ALIGNMENT = 16


# 把 block id 排序去重并转成 Python int；含非整数、负数或超出 int32 页范围时返回 None，
# 表示本次失效不能走快速内核，需要回退到安全路径。
def _normalize_blocks(block_ids, block_size):
    try:
        blocks = sorted({operator.index(block) for block in block_ids})
    except TypeError:
        # 传入非整数（如 tensor）无法走快速内核，交给调用方回退。
        return None
    # 空集合或越界页号都视为不可安全处理。
    if not blocks or blocks[0] < 0 or blocks[-1] * block_size + block_size - 1 > _INT32_MAX:
        return None
    return blocks


# 批量失效器：把被回收的 block 在若干张 device_global_indices 表上一次性标记为无效，
# 用 Triton 内核合并多次小失效；仅在 A5 + JIT warmup + 非 capture 时启用。
class RecycledGroupInvalidator:
    def __init__(self, tables, block_size):
        # 记录 TP rank 与表几何：tables 是每个 rank 的 device_global_indices 表，
        # 形状为 (states, hot)，失效内核按 block 粒度写入无效标记。
        self._rank = get_tensor_model_parallel_rank()
        # Retain the bound tensors and their storage through queued invalidations.
        # 持有表 tensor 与地址：排队中的内核仍会访问这些地址，必须保证存活。
        self._tables = tables
        self._addresses = tuple(table.data_ptr() for table in tables)
        # 表几何 (states, hot)、block 大小与设备：内核 grid 与成员判断都依赖它们。
        self._device = tables[0].device
        self._states, self._hot = tables[0].shape
        self._block_size = block_size
        # 固定内核启动流；try_call 会校验调用方流一致，避免跨流竞争。
        self._stream = torch.accelerator.current_stream()
        # 表地址一次性上传成 device tensor，省去每次失效的 H2D。
        self._pointer_table = async_tensor_h2d(list(self._addresses), self._device, torch.int64)

    @classmethod
    def bind(cls, worker):
        # 探测能否启用快速失效：A5 设备、JIT warmup 打开、非 capture、block 对齐且存在 leader。
        kernel_config = getattr(worker.vllm_config, "kernel_config", None)
        if (
            not getattr(kernel_config, "enable_jit_warmup", True)
            or get_ascend_device_type() != AscendDeviceType.A5
            or worker.backend.is_current_stream_capturing()
            or worker.kernel_block_size <= 0
            or not worker.leader_runtimes
        ):
            # 任一前置条件不满足就返回 None，调用方自动回退到 Core 的逐块失效。
            return None
        # 取每个 leader runtime 的全局索引表；所有表必须同设备、int32、同形状且连续。
        tables = tuple(runtime.index_group.device_global_indices for runtime in worker.leader_runtimes)
        first = tables[0]
        if first.device.type != "npu" or first.ndim != 2 or not first.numel():
            return None
        if any(
            table.device != first.device
            or table.dtype != torch.int32
            or table.shape != first.shape
            or not table.is_contiguous()
            for table in tables
        ):
            return None
        # 表的地址区间不能重叠，否则一次写入会污染另一张表。
        ranges = sorted((table.data_ptr(), table.data_ptr() + table.numel() * table.element_size()) for table in tables)
        if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
            return None
        owner = cls(tables, worker.kernel_block_size)
        # Compile the live ABI before serving. The device state sentinel masks
        # every table read/write while preserving the real dtype and geometry.
        # 用 -1 的哑 states 预编译内核：哨兵屏蔽所有表读写，但保留真实 dtype 与几何。
        dummy_states = async_tensor_h2d([-1], first.device, torch.int64)
        if dummy_states.data_ptr() % _JIT_POINTER_ALIGNMENT:
            return None
        owner._launch([0] * _BLOCK_BUCKET, dummy_states)
        logger.info(
            "HiSparse recycled invalidation prewarmed: rank=%d groups=%d state_dtype=int64 bucket=8",
            owner._rank,
            len(tables),
        )
        return owner

    def _launch(self, blocks, indices):
        # 启动一次内核：grid 覆盖 (表数, 状态行数, hot 维 tile 数)。
        device_blocks = async_tensor_h2d(blocks, self._device, torch.int32)
        grid = (len(self._tables), indices.numel(), triton.cdiv(self._hot, _TILE))
        # 传 bucket 的位宽而非 bucket 本身，内核用位与实现固定宽度取模。
        _invalidate_recycled_groups[grid](
            self._pointer_table,
            device_blocks,
            indices,
            self._states,
            self._hot,
            _BLOCK_BUCKET,
            self._block_size,
            _BLOCK_BUCKET.bit_length(),
            _TILE,
        )

    def try_call(self, worker, block_ids, indices) -> bool:
        # The pinned caller passes unique, live scheduler indices, not the
        # resolver's padded state table. External callers retain Core errors.
        # 快速路径入口：先做多重前置校验，全部通过才按 bucket 启动内核并返回 True。
        if (
            block_ids is not worker._pending_invalid_block_ids
            or worker.kernel_block_size != self._block_size
            or worker.backend.is_current_stream_capturing()
            or torch.accelerator.current_stream() != self._stream
            or indices.ndim != 1
            or indices.dtype != torch.int64
            or indices.device != self._device
            or not indices.is_contiguous()
            or indices.storage_offset() != 0
            or not 0 < indices.numel() <= self._states
            or indices.data_ptr() % _JIT_POINTER_ALIGNMENT
            or len(worker.leader_runtimes) != len(self._tables)
        ):
            # 任一条件不满足都返回 False，由调用方回退。
            return False
        # 运行时表可能被重分配，逐张核对对象、地址、形状与连续性。
        for runtime, table, address in zip(worker.leader_runtimes, self._tables, self._addresses, strict=True):
            current = runtime.index_group.device_global_indices
            if (
                current is not table
                or current.data_ptr() != address
                or current.shape != (self._states, self._hot)
                or not current.is_contiguous()
            ):
                return False
        blocks = _normalize_blocks(block_ids, self._block_size)
        # 无法规范化时放弃快速路径，交给 Core 逐块处理或报错。
        if blocks is None:
            return False
        # 按 bucket 切块，不足 8 个用最后一个 id 补齐，只为满足固定宽度而不引入哨兵。
        for start in range(0, len(blocks), _BLOCK_BUCKET):
            chunk = blocks[start : start + _BLOCK_BUCKET]
            # Repeating the last ID preserves membership without a sentinel.
            # 中文：重复最后一个 ID 来补齐定宽，既保持成员判定语义又无需额外哨兵值。
            chunk.extend([chunk[-1]] * (_BLOCK_BUCKET - len(chunk)))
            self._launch(chunk, indices)
        return True
