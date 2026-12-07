# =============================================================================
# 【源码阅读导读】Layerwise 发送/接收线程
#
# 文件职责：
#   实现逐层 put/get：LayerBatchBuilder 预计算跨层不变的地址，
#   KVCacheStoreLayerSendingThread / RecvingThread 负责 block_key 或 GVA 数据面。
#
# 在整体链路中的位置：
#   LayerwiseKVPoolWorker 在 save_kv_layer/wait_for_layer_load 中驱动这些线程。
#
# 阅读顺序 / 关键类：
#   1. LayerBatchBuilder.build_shared/build_addrs；
#   2. SendingThread._handle_range_request / batch_copy_put / commit；
#   3. RecvingThread._handle_range_layer_task / batch_copy_get；
#   4. 失败 revoke 与 block 失效。
#
# 关键概念：
#   - LayerTransferTask：一层、一个 group、一个请求的传输任务；
#   - block_key：每层独立 key；GVA：写端申请地址；
#   - commit/revoke：保证对象原子可见。
#
# 注意：
#   - 同一层的多个组件要一起提交；失败不能留下半写对象。
# =============================================================================

from __future__ import annotations

import json
import threading
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    Backend,
    require_aligned_batch_results,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.session_tracker import (
    LayerwiseSessionTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVTransferThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBatchReqMeta,
    LayerBlockRange,
    LayerLoadTask,
    LayerRangeReqMeta,
    LayerTransferTask,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ChunkedTokenDatabase, ReqMeta

# 调试日志统一前缀，仅在 kv_pool_range_debug 开启时输出，便于 grep 过滤。
_KVPOOL_RANGE_DEBUG_PREFIX = "[KVPOOL_RANGE_DEBUG]"


# 把一次 range 传输的输入与各 key 返回码整理成可 JSON 序列化的诊断载荷。
def _build_range_debug_payload(
    direction: str,
    layer_id: int,
    sizes: list[list[int]],
    object_offsets: list[list[int]],
    results: list[int],
) -> dict[str, Any]:
    # 转成原生 int，避免 numpy 标量导致 json 序列化失败。
    nested_sizes = [[int(size) for size in key_sizes] for key_sizes in sizes]
    # 汇总方向、层号、key 数、每 key 请求字节数与返回码，用于前后端对账。
    return {
        "event": "range",
        "direction": direction,
        "layer_id": int(layer_id),
        "key_count": len(results),
        # 每个 key 的总字节数等于它各地址段长度之和。
        "requested_bytes": [sum(key_sizes) for key_sizes in nested_sizes],
        "sizes": nested_sizes,
        "object_offsets": [[int(offset) for offset in key_offsets] for key_offsets in object_offsets],
        "results": [int(result) for result in results],
    }


# 调试事件出口：配置关闭或序列化异常都必须静默跳过，不能影响传输。
def _emit_range_debug_event(
    direction: str,
    layer_id: int,
    sizes: list[list[int]],
    object_offsets: list[list[int]],
    results: list[int],
) -> None:
    # 埋点是旁路逻辑，任何异常都在这里吞掉。
    try:
        # 开关判断放在最前，关闭时只有一次配置读取开销。
        if not get_ascend_config().kv_pool_range_debug:
            return
        # 先构造完整载荷再一次性打印，保证日志是单行、易于采集。
        payload = _build_range_debug_payload(direction, layer_id, sizes, object_offsets, results)
        # 压缩分隔符减少日志体积，前缀供日志系统过滤。
        logger.info("%s %s", _KVPOOL_RANGE_DEBUG_PREFIX, json.dumps(payload, separators=(",", ":")))
    except Exception:
        # Debug instrumentation must never affect the transfer path.
        pass


# commit 调试事件：记录每层参与提交的 key 数与逐 key 提交结果。
def _emit_commit_debug_event(layer_id: int, key_count: int, results: list[int]) -> None:
    # 与 range 事件相同的旁路保护，失败绝不外抛。
    try:
        # 只有开启调试才构造并打印提交载荷。
        if not get_ascend_config().kv_pool_range_debug:
            return
        # 提交结果按 key 顺序记录，0 表示该对象已原子可见。
        payload = {
            "event": "commit",
            "layer_id": int(layer_id),
            "key_count": int(key_count),
            "results": [int(result) for result in results],
        }
        # 单行 JSON，方便与 range 事件按时间顺序对照。
        logger.info("%s %s", _KVPOOL_RANGE_DEBUG_PREFIX, json.dumps(payload, separators=(",", ":")))
    # 提交埋点异常同样吞掉。
    except Exception:
        pass


# 列表循环左移，用于把本 rank 负责层的起点旋转到数组开头。
def _circular_shift(lst: list, offset: int) -> list:
    # 空列表或零偏移直接返回，省去无意义切片。
    if not lst or offset == 0:
        return lst
    # 两段切片拼接实现循环移位，不修改入参。
    return lst[offset:] + lst[:offset]


# 冻结数据类：revoke 任务入队后不应再被任何线程改写。
@dataclass(frozen=True)
# 只携带待撤销 key 的轻量任务，与正常传输任务共用同一队列。
class _LayerRevokeTask:
    # 去重后的不可变元组，保证入队后内容稳定。
    keys: tuple[str, ...]


# 逐层地址构建器：跨层不变的 block/gva 只算一次，逐层只补层内偏移。
class LayerBatchBuilder:
    def __init__(
        self,
        token_database: ChunkedTokenDatabase,
        page_size_bytes: int,
        num_layers: int,
        group_id: int = 0,
        layer_byte_offset: int = 0,
    ) -> None:
        # 一页字节数，仅用于日志与无布局配置时的兜底对象大小。
        self.page_size_bytes = page_size_bytes
        # 物理层数，决定每 group 层区间表的长度。
        self.num_layers = num_layers
        # 本 builder 绑定的 group，多 group 时一 group 一个 builder。
        self.group_id = group_id
        # 本 rank 起始层在全局层地址空间中的字节偏移（PP/多 stage）。
        self.layer_byte_offset = layer_byte_offset
        # 每个 cache 条目的字节长度，按层切片后即为该层的多个地址段大小。
        self._block_len_np = np.asarray(token_database.group_block_len[group_id], dtype=np.int64)
        # 各 cache 条目在 device 上的基地址，用于向量化计算 block 地址。
        self._kv_caches_base_addr_np = np.asarray(
            token_database.group_kv_caches_base_addr[group_id],
            dtype=np.int64,
        )
        # 每 block 跨度；配置缺失时退回 block 长度，兼容无 stride 的场景。
        group_block_stride = token_database.group_block_stride.get(group_id, token_database.group_block_len[group_id])
        # 数组化 stride，便于后续与 block_id 做广播乘法。
        self._block_stride_np = np.asarray(group_block_stride, dtype=np.int64)
        # 每个 group 记录第 i 层在 cache 条目数组中的起止下标。
        layer_cache_entry_offsets = token_database.group_layer_cache_entry_offsets.get(group_id)
        # 旧配置没有层布局时，按“条目数 / 层数”均分估算。
        if layer_cache_entry_offsets is None:
            # 至少保留 1 个条目，避免整除 0 导致区间退化。
            caches_per_layer = max(1, self._block_len_np.shape[0] // max(1, num_layers))
            # 生成 num_layers+1 个边界，第 i 层区间为 [i, i+1)。
            layer_cache_entry_offsets = [
                # 最后一层边界裁剪到数组长度，防止越界。
                min(layer * caches_per_layer, self._block_len_np.shape[0]) for layer in range(num_layers + 1)
            ]
        # numpy 化后热路径可直接按下标取层区间。
        self._layer_cache_entry_offsets_np = np.asarray(layer_cache_entry_offsets, dtype=np.int64)
        # block id 复用缓冲，避免每层重新分配大数组。
        self._block_ids_buf: np.ndarray | None = None
        # 与 block id 等长的 gva 复用缓冲。
        self._block_gvas_buf: np.ndarray | None = None

    # 容量不足才扩容，返回的切片长度恰好等于本次需求。
    def _ensure_buf(self, capacity: int) -> tuple[np.ndarray, np.ndarray]:
        # 只增不减：缓冲按历史最大批量保留，减少反复分配。
        if self._block_ids_buf is None or len(self._block_ids_buf) < capacity:
            # 内容随后会被完整覆盖，用 empty 省去清零开销。
            self._block_ids_buf = np.empty(capacity, dtype=np.int64)
            # 两个缓冲总是成对分配，长度天然一致。
            self._block_gvas_buf = np.empty(capacity, dtype=np.int64)
        # 返回值必须非空，供调用方直接写入。
        assert self._block_ids_buf is not None and self._block_gvas_buf is not None
        # 返回视图而非拷贝，写入立即反映到复用缓冲上。
        return self._block_ids_buf[:capacity], self._block_gvas_buf[:capacity]

    # 纯函数，不依赖 builder 状态，便于单独测试。
    @staticmethod
    # 按 (block_id, gva) 整体去重：同一 block 可能被多个 range 重复选中。
    def _dedupe_transfer_blocks(
        block_ids_arr: np.ndarray,
        block_gvas_arr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        # 0 或 1 个元素不可能重复，直接返回原数组。
        if block_ids_arr.size <= 1:
            return block_ids_arr, block_gvas_arr

        # 拼成二维数组才能按“行”判断重复。
        block_transfer_array = np.column_stack((block_ids_arr, block_gvas_arr))
        # return_index=True 取每个唯一行的首次出现下标。
        _, unique_indices = np.unique(
            block_transfer_array,
            axis=0,
            return_index=True,
        )
        # 数量不变说明没有重复，省去一次索引拷贝。
        if unique_indices.size == block_ids_arr.size:
            return block_ids_arr, block_gvas_arr

        # 按首次出现顺序保留，避免打乱同一请求内的 block 顺序。
        return (
            block_ids_arr[unique_indices],
            block_gvas_arr[unique_indices],
        )

    # 把共享的 block/gva 展开成本层逐项的 (device_addr, size, gva) 三元组。
    def _build_transfer_arrays(
        self,
        block_ids_arr: np.ndarray,
        base_gvas_arr: np.ndarray,
        layer_id: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # 第 layer 层在 cache 条目数组中的起点。
        base_offset = int(self._layer_cache_entry_offsets_np[layer_id])
        # 下一层的起点即本层终点，区间左闭右开。
        end_offset = int(self._layer_cache_entry_offsets_np[layer_id + 1])
        # 本层各 cache 条目的 device 基地址。
        layer_base_addrs = self._kv_caches_base_addr_np[base_offset:end_offset]
        # 本层各 cache 条目每个 block 的字节长度。
        layer_block_len = self._block_len_np[base_offset:end_offset]
        # 本层各 cache 条目的 block 跨度。
        layer_block_stride = self._block_stride_np[base_offset:end_offset]
        # Per-cache inner offsets within one layer's page: [0, len0, len0+len1, ...].
        # 前缀和得到 [0, len0, len0+len1, ...]，描述 page 内部布局。
        layer_inner_offsets = np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(layer_block_len[:-1], dtype=np.int64))
        )
        # 本 rank 之前所有 cache 条目的累计字节数，作为目标地址基准。
        rank_layer_offset = self.layer_byte_offset + int(self._block_len_np[:base_offset].sum())
        # gva<=0 是“本步不传输”的哨兵，不是错误，只做调试记录。
        if base_gvas_arr.size > 0 and np.any(base_gvas_arr <= 0):
            # Zero GVAs here are expected: blocks already committed in the
            # pool or excluded by masks are intentionally not allocated.
            # Real batch_alloc failures are logged as errors by the caller.
            # 统计并打印样本，帮助区分设计内跳过与真实 alloc 失败。
            zero_count = int(np.sum(base_gvas_arr <= 0))
            # 样本只取前几个，避免超长日志。
            logger.debug(
                "[KVPOOL] build_transfer layer=%d detected %d zero/negative base_gvas "
                "(base_gvas_sample=%s); these blocks will be skipped in batch_copy",
                layer_id,
                zero_count,
                base_gvas_arr[:5].tolist(),
            )
        # 打印本层 page 结构与基址，地址错位时可按行对照。
        logger.debug(
            "[KVPOOL] build_transfer layer=%d page_size=%d caches_per_layer=%d "
            "rank_layer_offset=%d layer_block_len=%s layer_inner_offsets=%s "
            "base_gvas=%s",
            layer_id,
            self.page_size_bytes,
            end_offset - base_offset,
            rank_layer_offset,
            layer_block_len.tolist(),
            layer_inner_offsets.tolist(),
            base_gvas_arr.tolist(),
        )

        # device 地址 = 基址 + block_id*stride，广播成 [blocks, caches]。
        addr_arr = layer_base_addrs[None, :] + block_ids_arr[:, None] * layer_block_stride[None, :]
        # 同层每个 cache 条目长度固定，直接广播成地址表形状。
        size_arr = np.broadcast_to(layer_block_len, addr_arr.shape)
        # 目标 gva = 每 block 基 gva + rank 偏移 + page 内偏移。
        gvas_arr = base_gvas_arr[:, None] + rank_layer_offset + layer_inner_offsets[None, :]

        # 展平成一维，与后端 batch_copy 的逐项接口对齐。
        return (
            addr_arr.ravel(),
            size_arr.ravel(),
            gvas_arr.ravel(),
        )

    # 取当前 group 的 block_id/gva 数组，并校验元数据存在。
    def _require_request_arrays(
        self,
        block_range: LayerBlockRange,
        is_save: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        # 固定本 builder 的 group，避免调用方误传 group 号。
        request = block_range.request
        group_id = self.group_id
        block_ids_np: np.ndarray | None
        block_gvas_np: np.ndarray | None
        # save 与 load 使用两套独立的 gva 元数据。
        if is_save:
            group_block_ids = request.block_ids_by_group_np
            group_block_gvas = request.block_gvas_by_group_np
            # 优先 group 维度数组；缺失时回退到单 group 字段。
            if (
                group_block_ids is not None
                and group_block_gvas is not None
                and group_id < len(group_block_ids)
                and group_id < len(group_block_gvas)
            ):
                # 取本 group 的切片，后续按 block 区间索引。
                block_ids_np = group_block_ids[group_id]
                block_gvas_np = group_block_gvas[group_id]
            else:
                block_ids_np = request.block_ids_np
                block_gvas_np = request.block_gvas_np
        # load 方向读的是 load_block_gvas，与 save 的写目标不同。
        else:
            group_block_ids = request.block_ids_by_group_np
            group_block_gvas = request.load_block_gvas_by_group_np
            if (
                group_block_ids is not None
                and group_block_gvas is not None
                and group_id < len(group_block_ids)
                and group_id < len(group_block_gvas)
            ):
                block_ids_np = group_block_ids[group_id]
                block_gvas_np = group_block_gvas[group_id]
            else:
                block_ids_np = request.block_ids_np
                block_gvas_np = request.load_block_gvas_np
        # 元数据未初始化说明上游漏了 alloc，直接报错而非静默传空。
        if block_ids_np is None or block_gvas_np is None:
            # 报错带上 req_id，便于定位具体请求。
            raise RuntimeError(
                f"ReqMeta {'save' if is_save else 'load'} block metadata"
                f" is not initialized for request {request.req_id}"
            )
        return block_ids_np, block_gvas_np

    # 预计算所有层共享的 block 行；逐层构建时只需补层内偏移。
    def build_shared(self, task: LayerTransferTask, is_save: bool = True) -> SharedBlockData | None:
        """Pre-compute shared block data that is identical across all layers."""
        # 没有 block 区间说明本任务没有要传的块，让上层跳过。
        if not task.block_ranges:
            return None

        # block_key 后端走 key 维度构建，不预计算 gva。
        if task.use_key_major_ranges:
            return self._build_key_major_shared(task, is_save)

        # 先统计总块数，一次性申请足够大的复用缓冲。
        total = 0
        for block_range in task.block_ranges:
            # 完整块区间长度。
            total += block_range.end_block - block_range.start_block
            # 尾块（若有）单独占一行。
            if block_range.partial_block_index is not None:
                total += 1

        # 复用缓冲，避免每层 new 大数组。
        block_ids_arr, block_gvas_arr = self._ensure_buf(total)
        # 汇总本任务涉及的请求 id，供完成通知。
        req_ids: list[str] = []
        # 每个 range 的尾 chunk 标记，与 req_ids 同序。
        is_last_chunks: list[bool | None] = []
        # 本步所有要保存的 key。
        all_save_keys: list[str] = []
        # 本步所有要加载的 key。
        all_load_keys: list[str] = []
        # 同一 request 可能出现在多个 range，只收集一次 load_keys。
        collected_load_keys_request_ids: set[int] = set()
        # 写入缓冲的当前位置。
        offset = 0

        # 逐区间把请求的 block 行拼进缓冲。
        for block_range in task.block_ranges:
            request = block_range.request
            req_ids.append(request.req_id)
            is_last_chunks.append(request.is_last_chunk)
            # 汇总 save key。
            if request.save_keys:
                all_save_keys.extend(request.save_keys)
            # 用对象 id 判重，避免同一请求被重复收集。
            if request.load_keys and id(request) not in collected_load_keys_request_ids:
                # Avoid collecting the same request's load_keys multiple times
                collected_load_keys_request_ids.add(id(request))
                all_load_keys.extend(request.load_keys)
            # 取该请求的 block_id/gva 表。
            block_ids_np, block_gvas_np = self._require_request_arrays(block_range, is_save)
            # save/load 的 gva 表各自带 block 起点偏移。
            gva_block_offset = request.gva_block_offset if is_save else request.load_gva_block_offset

            # 本区间的完整块数。
            num_blocks = block_range.end_block - block_range.start_block
            # 空区间只可能来自 partial-only 的 range。
            if num_blocks > 0:
                # 把绝对 block 号换算成 gva 表内下标。
                gva_start = block_range.start_block - gva_block_offset
                gva_end = block_range.end_block - gva_block_offset
                # 越界说明元数据与实际块区间不匹配。
                if gva_start < 0 or gva_end > len(block_gvas_np):
                    raise RuntimeError(
                        "ReqMeta GVA metadata does not cover requested block "
                        f"range [{block_range.start_block}, {block_range.end_block}) "
                        f"with offset {gva_block_offset}"
                    )
                # 本次写入缓冲的目标区间。
                end = offset + num_blocks
                # 同步复制 block id 与对应 gva，保持顺序一致。
                block_ids_arr[offset:end] = block_ids_np[block_range.start_block : block_range.end_block]
                block_gvas_arr[offset:end] = block_gvas_np[gva_start:gva_end]
                # 推进写指针。
                offset = end

            # 尾块单独处理，它可能是请求级私有对象。
            if block_range.partial_block_index is not None:
                # 尾块 gva 默认取请求级字段。
                partial_block_gva = None
                # 多 group 时尾块 gva 也按 group 分开。
                partial_gva_per_group = (
                    request.partial_save_gva_per_group if is_save else request.partial_load_gva_per_group
                )
                # 该 group 有独立尾块 gva 就用它。
                if task.group_id < len(partial_gva_per_group):
                    partial_block_gva = partial_gva_per_group[task.group_id]
                # 回退到请求级尾块 gva，兼容旧字段。
                if partial_block_gva is None:
                    partial_block_gva = request.last_block_gva
                # 走到这里仍为 None 说明上游 alloc 缺失。
                assert partial_block_gva is not None
                # 尾块 block id 与 gva 分别写入。
                block_ids_arr[offset] = block_ids_np[block_range.partial_block_index]
                block_gvas_arr[offset] = partial_block_gva
                # 尾块占用一行。
                offset += 1

        # 只取实际写入部分，缓冲尾部是脏数据不能参与。
        block_ids_slice = block_ids_arr[:offset]
        # gva<=0 表示该块本步不传输（已提交或被掩码排除）。
        block_gvas_slice = block_gvas_arr[:offset]
        valid_mask = block_gvas_slice > 0
        # 有跳过项时记录数量，便于判断是否异常。
        if not np.all(valid_mask):
            # Zero GVAs are the designed sentinel for blocks that are not
            # transfer targets this step (already committed in the pool,
            # hit-prefix blocks, or masked-out blocks). Real batch_alloc
            # failures are logged as errors by _alloc_gvas_for_save.
            # 统计被跳过的块数。
            skip_count = int(np.sum(~valid_mask))
            logger.debug(
                "[KVPOOL] build_shared skipping %d blocks with invalid gva (gva<=0)",
                skip_count,
            )
            # 同步过滤 id/gva，保持两者一一对应。
            block_ids_slice = block_ids_slice[valid_mask]
            block_gvas_slice = block_gvas_slice[valid_mask]

        # 跨 range 去重，避免重复写同一 block。
        block_ids_arr, block_gvas_arr = self._dedupe_transfer_blocks(block_ids_slice, block_gvas_slice)

        # 打印最终传输表，便于端到端核对。
        logger.debug(
            "[KVPOOL] build_shared req_ids=%s block_gvas_arr=%s block_ids_arr=%s",
            req_ids,
            block_gvas_arr.tolist(),
            block_ids_arr.tolist(),
        )
        # 层间共享数据；随后每层只追加层内偏移。
        return SharedBlockData(
            block_ids_arr=block_ids_arr,
            block_gvas_arr=block_gvas_arr,
            req_ids=req_ids,
            is_last_chunks=is_last_chunks,
            save_keys=all_save_keys,
            load_keys=all_load_keys,
        )

    # 按 save/load 选择对应的 key 表、偏移与尾块 key。
    @staticmethod
    def _request_block_keys(
        request: ReqMeta,
        is_save: bool,
    ) -> tuple[list[str | None], int, str | None]:
        # save 方向使用 save_* 字段。
        if is_save:
            return (
                request.save_block_keys,
                request.save_key_block_offset,
                request.save_last_block_key,
            )
        # load 方向使用 load_* 字段。
        return (
            request.load_block_keys,
            request.load_key_block_offset,
            request.load_last_block_key,
        )

    # 依次尝试 group 化 numpy 表、单组 numpy 表、group 列表、扁平列表。
    def _request_block_ids(self, request: ReqMeta) -> list[int]:
        # group 维度数组存在且本 group 下标有效时优先使用。
        if request.block_ids_by_group_np is not None and self.group_id < len(request.block_ids_by_group_np):
            return request.block_ids_by_group_np[self.group_id].tolist()
        # 回退到单组 numpy 表。
        if request.block_ids_np is not None:
            return request.block_ids_np.tolist()
        # 再回退到 Python 列表形式的 group 表。
        if self.group_id < len(request.block_ids_by_group):
            return request.block_ids_by_group[self.group_id]
        # 最后回退到扁平 block_ids。
        return request.block_ids

    # key 维度构建：每行是 (block_id, key)，不涉及 device/gva 地址。
    def _build_key_major_shared(
        self,
        task: LayerTransferTask,
        is_save: bool,
    ) -> SharedBlockData:
        """Build block-key rows shared by all backend layer ranges."""
        # block_id 序列，与 block_keys 一一对应。
        block_ids: list[int] = []
        # 每块一个池内 key。
        block_keys: list[str] = []
        # 去重后的请求 id。
        req_ids: list[str] = []
        # 与 req_ids 同序的尾 chunk 标记。
        is_last_chunks: list[bool | None] = []
        # 透传的 load key 列表。
        all_load_keys: list[str] = []
        # save 去重集合：同一 key 只应开一次写会话。
        seen_save_keys: set[str] = set()

        # 逐区间拼接 key 行。
        for block_range in task.block_ranges:
            request = block_range.request
            # 记录请求与尾 chunk 标记。
            req_ids.append(request.req_id)
            is_last_chunks.append(request.is_last_chunk)
            # load key 直接透传，由后端负责丢失判定。
            all_load_keys.extend(request.load_keys)
            # 取该请求的 block 表，用于越界校验。
            request_block_ids = self._request_block_ids(request)
            # 先校验区间落在 block 表内，再切片。
            if (
                block_range.start_block < 0
                or block_range.end_block < block_range.start_block
                or block_range.end_block > len(request_block_ids)
            ):
                # 元数据不覆盖请求范围说明上游构建错误。
                raise RuntimeError(
                    "ReqMeta block metadata does not cover requested block range "
                    f"[{block_range.start_block}, {block_range.end_block})"
                )

            # key 表与 block 表可能起点不同，需要各自的偏移。
            request_keys, key_block_offset, last_block_key = self._request_block_keys(request, is_save)
            # 绝对 block 号换算成 key 表下标。
            key_start = block_range.start_block - key_block_offset
            key_end = block_range.end_block - key_block_offset
            # key 元数据未覆盖请求范围，说明上游构建错误。
            if key_start < 0 or key_end > len(request_keys):
                raise RuntimeError(
                    f"ReqMeta {'save' if is_save else 'load'} block key metadata "
                    f"does not cover requested range [{block_range.start_block}, "
                    f"{block_range.end_block}) with offset {key_block_offset}"
                )

            # strict=True 保证 id 与 key 数量一致，防止静默截断。
            for block_id, key in zip(
                request_block_ids[block_range.start_block : block_range.end_block],
                request_keys[key_start:key_end],
                strict=True,
            ):
                # None 表示该块不可保存/加载；save 还需对 key 去重。
                if key is None or (is_save and key in seen_save_keys):
                    continue
                # 记录一行 block_id 与 key。
                block_ids.append(block_id)
                block_keys.append(key)
                # save 方向把 key 记入去重集合。
                if is_save:
                    seen_save_keys.add(key)

            # 尾块：使用请求级 last_block_key，不参与 hash 去重。
            partial_block_index = block_range.partial_block_index
            if partial_block_index is not None:
                # 尾块下标必须指向真实分配的 block。
                if partial_block_index < 0 or partial_block_index >= len(request_block_ids):
                    raise RuntimeError(f"ReqMeta block metadata does not cover partial block {partial_block_index}")
                # load 允许同一尾 key 多次出现；save 需要去重。
                if last_block_key is not None and (not is_save or last_block_key not in seen_save_keys):
                    block_ids.append(request_block_ids[partial_block_index])
                    block_keys.append(last_block_key)
                    if is_save:
                        seen_save_keys.add(last_block_key)

        # block_gvas_arr=None 表示 key 维度，不需要 gva。
        return SharedBlockData(
            block_ids_arr=np.asarray(block_ids, dtype=np.int64),
            block_gvas_arr=None,
            block_keys=block_keys,
            req_ids=req_ids,
            is_last_chunks=is_last_chunks,
            load_keys=all_load_keys,
        )

    # 由共享块数据计算本层地址：block_key 用地址表，GVA 用三元组。
    def build_addrs(
        self,
        shared: SharedBlockData,
        layer_id: int,
    ) -> LayerBatchReqMeta | LayerRangeReqMeta:
        """Compute per-layer addresses from pre-computed shared block data."""
        # key 维度：每层只需把层内偏移与对象内偏移拼进地址表。
        if shared.block_keys is not None:
            # 第 layer 层在 cache 条目数组中的起点。
            base_offset = int(self._layer_cache_entry_offsets_np[layer_id])
            # 下一层起点即本层终点。
            end_offset = int(self._layer_cache_entry_offsets_np[layer_id + 1])
            # 本层各 cache 条目的 device 基地址。
            layer_base_addrs = self._kv_caches_base_addr_np[base_offset:end_offset]
            # 本层各 cache 条目的 block 长度。
            layer_block_len = self._block_len_np[base_offset:end_offset]
            # 本层各 cache 条目的 block 跨度。
            layer_block_stride = self._block_stride_np[base_offset:end_offset]
            # 层内各 cache 条目的 page 内偏移前缀和。
            layer_inner_offsets = np.concatenate(
                (np.zeros(1, dtype=np.int64), np.cumsum(layer_block_len[:-1], dtype=np.int64))
            )
            # 本层之前所有 cache 条目的累计字节数，作为对象内基准。
            layer_object_offset = int(self._block_len_np[:base_offset].sum())
            # 每个 key 的对象内偏移 = 层基准 + page 内偏移。
            offsets = (layer_object_offset + layer_inner_offsets).tolist()
            # 每个 cache 条目要写的字节数。
            sizes = layer_block_len.tolist()
            # Build the whole layer's address table in one NumPy operation.
            # A prefix read may carry hundreds of block IDs in this hot path.
            all_buffers = (layer_base_addrs + shared.block_ids_arr[:, None] * layer_block_stride).tolist()
            # all_sizes/all_offsets 对每个 key 复用同一份层布局。
            return LayerRangeReqMeta(
                req_ids=shared.req_ids,
                layer_id=layer_id,
                block_ids=shared.block_ids_arr.tolist(),
                keys=shared.block_keys,
                all_buffers=all_buffers,
                all_sizes=[sizes.copy() for _ in shared.block_ids_arr],
                all_offsets=[offsets.copy() for _ in shared.block_ids_arr],
                load_keys=shared.load_keys,
            )

        # 到这说明既无 key 也无 gva，属于构建错误。
        assert shared.block_gvas_arr is not None
        # GVA 维度：展平成逐项传输三元组。
        addr_array, size_array, gvas_array = self._build_transfer_arrays(
            shared.block_ids_arr, shared.block_gvas_arr, layer_id
        )

        # 返回逐层 GVA 元数据，供发送/接收线程一次 batch_copy。
        return LayerBatchReqMeta(
            req_ids=shared.req_ids,
            layer_id=layer_id,
            is_last_chunks=shared.is_last_chunks,
            addr_array=addr_array,
            size_array=size_array,
            gvas_array=gvas_array,
            load_keys=shared.load_keys,
        )

    # 组合入口：先算跨层共享数据，再算本层地址；旧调用方使用。
    def build(
        self,
        task: LayerTransferTask,
        is_save: bool = True,
    ) -> LayerBatchReqMeta | LayerRangeReqMeta | None:
        """Full build: shared data + per-layer addresses (backward compat)."""
        shared = self.build_shared(task, is_save)
        # 共享数据为 None 时本层无块可传。
        if shared is None:
            return None
        # 注意用 group 内层下标，而不是物理层号。
        return self.build_addrs(shared, task.layer_idx_in_group)


# 发送线程基类：维护请求级“还有多少层未完成保存”的计数。
class KVCacheStoreLayerSendingThreadBase(KVTransferThread):
    """Track pending layer saves by request ID across layerwise threads."""

    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        dcp_size: int = 1,
        ready_event: threading.Event | None = None,
        name: str = "KVCacheStoreLayerSendingThreadBase",
    ):
        super().__init__(m_store, token_database, block_size, tp_rank, dcp_size, ready_event, name=name)
        # 每请求待完成层数，减到 0 才通知请求完成。
        self.stored_requests: defaultdict[str, int] = defaultdict(int)

    # 新请求进入时计数 +1；与完成通知共用同一把锁。
    def add_stored_request(self, req_id: str) -> None:
        # 计数读写和删除必须在同一临界区，避免竞态。
        with self.done_task_lock:
            # defaultdict 让首次访问自动从 0 开始。
            self.stored_requests[req_id] += 1

    # 每完成一层 -1；请求不存在时返回 None 表示已被清理。
    def dec_stored_request(self, req_id: str) -> int | None:
        # 判断与减法都在同一把锁内完成。
        with self.done_task_lock:
            # 只对仍被跟踪的请求生效，防止计数被减成负数。
            if req_id in self.stored_requests:
                # 已确认存在，引用不会触发 defaultdict 创建。
                self.stored_requests[req_id] -= 1
                # 返回剩余待完成层数。
                return self.stored_requests[req_id]
            return None

    # 计数归零时原子删除并返回 True，保证只有一层触发完成通知。
    def try_finish_and_delete_stored_request(self, req_id: str) -> bool:
        # 判断与删除在同一把锁内完成。
        with self.done_task_lock:
            if req_id in self.stored_requests and self.stored_requests[req_id] == 0:
                del self.stored_requests[req_id]
                return True
            return False


# block_key/GVA 发送线程：range 路径按 key 批量 copy，最后统一 commit。
class KVCacheStoreLayerSendingThread(KVCacheStoreLayerSendingThreadBase):
    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        dcp_size: int,
        page_size_bytes: int,
        ready_event: threading.Event,
        num_layers: int,
        layer_save_finished_events: list[threading.Event],
        sync_save_events: list[torch.npu.Event],
        group_builders: list[LayerBatchBuilder] | None = None,
        put_started_keys: set[str] | None = None,
        put_started_keys_lock: threading.Lock | None = None,
        session_tracker: LayerwiseSessionTracker | None = None,
        raise_on_transfer_failure: bool = True,
        invalid_block_ids: set[int] | None = None,
        invalid_block_ids_lock: threading.Lock | None = None,
    ):
        super().__init__(
            m_store,
            token_database,
            block_size,
            tp_rank,
            dcp_size,
            ready_event,
            name="KVCacheStoreLayerSendingThread",
        )
        # 最后一层触发 commit，只有那时对象才整体可见。
        self.final_layer_id = num_layers - 1
        # 每层完成事件，worker 据此推进下一步或复用缓冲。
        self.layer_save_finished_events = layer_save_finished_events
        # NPU 事件：确保本层数据已真正写离 device 后才提交。
        self.sync_save_events = sync_save_events
        # GVA 路径按 key 汇总写结果，供 write_finish 判定。
        self.write_results: dict[str, int] = {}
        # 已成功开写会话的 key 集合，失败时据此精确 revoke。
        self._put_started_keys = put_started_keys if put_started_keys is not None else set()
        # 与 worker 共用同一把锁，保证跨线程视图一致。
        self._put_started_keys_lock = put_started_keys_lock or threading.Lock()
        # 跟踪 put/load 会话归属，失败时决定哪些 key 需要回收。
        self._session_tracker = session_tracker
        # 是否把传输失败升级为异常（严格/测试模式）。
        self.raise_on_transfer_failure = raise_on_transfer_failure
        # 失败 block 由 worker/scheduler 注入并共享。
        self._invalid_block_ids = invalid_block_ids if invalid_block_ids is not None else set()
        # 与 worker 共用锁，保证失效集合的写入可见。
        self._invalid_block_ids_lock = invalid_block_ids_lock or threading.Lock()
        # 当前步仍需提交的 key 集合；失败时从中剔除。
        self._active_put_keys: set[str] | None = None
        # 多 group 时每 group 独立维护 active 集合。
        self._group_put_keys: dict[int, set[str] | None] = {}
        # 每 group 一个地址构建器，与缓存布局一一对应。
        self.group_builders: list[LayerBatchBuilder] | None = group_builders
        # 兼容单 group：group0 的 builder 即默认 builder。
        if group_builders is not None:
            # 注入时复用 group0，避免重复构建布局表。
            self.layer_batch_builder = group_builders[0]
        else:
            # 未注入时自建 group0 构建器，保持旧路径可用。
            self.layer_batch_builder = LayerBatchBuilder(
                token_database,
                page_size_bytes,
                num_layers,
                group_id=0,
            )

    # 请求被取消时直接删除计数，避免其永久留在字典里。
    def delete_finished_stored_request(self, req_id: str):
        with self.done_task_lock:
            if req_id in self.stored_requests:
                del self.stored_requests[req_id]

    # 按 group 选构建器：多 group 必须用各自布局，否则地址会错位。
    def build_shared_data(self, task: LayerTransferTask) -> SharedBlockData | None:
        """Pre-compute block rows shared by every layer in the task."""
        # 注入的 builders 以 group 为下标。
        if self.group_builders is not None:
            builder = self.group_builders[task.group_id]
        else:
            # 未注入时退回默认 builder。
            builder = self.layer_batch_builder
        # 发送方向只构建 save 数据。
        return builder.build_shared(task, is_save=True)

    # 去重后包成只读任务入队，保证 revoke 与正常任务串行执行。
    def add_revoke_request(self, keys: list[str]) -> None:
        # dict 保序去重，避免重复撤销同一 key。
        deduplicated_keys = tuple(dict.fromkeys(keys))
        # 空列表不入队，减少无意义调度。
        if deduplicated_keys:
            self.add_request(_LayerRevokeTask(deduplicated_keys))

    # 从“已开写”集合移除，防止后续失败路径重复 revoke。
    def _remove_started_keys(self, keys: list[str]) -> None:
        # 与准备阶段共用同一把锁。
        with self._put_started_keys_lock:
            # 批量差集，避免逐 key 加锁。
            self._put_started_keys.difference_update(keys)

    # 失败回收：撤销未提交对象并清理簿记，绝不留下半写 key。
    def _revoke_range_keys(self, keys: list[str]) -> None:
        # 二次去重，调用方可能传入重复项。
        keys = list(dict.fromkeys(keys))
        # 无 key 直接返回，避免空批量 RPC。
        if not keys:
            return
        # 返回码必须与 key 一一对齐。
        try:
            results = require_aligned_batch_results("batch_revoke", keys, self.m_store.batch_revoke(keys))
            # revoke 失败只记录：已无法回滚，留待租约过期驱逐。
            if any(result != 0 for result in results):
                logger.error("Layerwise backend revoke failed keys=%s results=%s", keys, results)
        # 后端异常同样只记录，回收失败不能阻塞后续任务。
        except Exception as exc:
            logger.error("Layerwise backend revoke raised keys=%s error=%s", keys, exc)
        # 无论后端结果如何都要清本地簿记，否则该 key 永远无法重试。
        finally:
            # 从已开写集合移除，防止重复撤销。
            self._remove_started_keys(keys)
            # 同步通知 session：该请求不再持有这些 put。
            if self._session_tracker is not None:
                # tracker 清理后，后续层不会再把它们计入提交。
                self._session_tracker.revoke_put_keys(keys)

    # 单层 range 写：copy 成功后仅在最后一层 commit，失败立即 revoke。
    def _handle_range_request(self, req_meta: LayerRangeReqMeta, final_group_layer: bool | None = None) -> None:
        layer_id = req_meta.layer_id
        # 新一步或重新从第 0 层开始：用本层 key 全集重建 active 集合。
        if self._active_put_keys is None or layer_id == 0:
            # active 集合表示本步仍可提交的 key。
            self._active_put_keys = set(req_meta.keys)
        assert self._active_put_keys is not None
        # 过滤掉本步已失败/已撤销的 key，只提交仍存活的。
        active_indices = [index for index, key in enumerate(req_meta.keys) if key in self._active_put_keys]
        active_keys = [req_meta.keys[index] for index in active_indices]
        # 没有任何存活 key 时跳过 copy，但仍要判断是否需要收尾。
        if active_keys:
            # 等 NPU 完成本层写，确保拷走的是完整数据。
            self.sync_save_events[layer_id].synchronize()
            # 每 key 的地址表。
            active_buffers = [req_meta.all_buffers[index] for index in active_indices]
            # 每 key 的长度表。
            active_sizes = [req_meta.all_sizes[index] for index in active_indices]
            # 每 key 的对象内偏移表。
            active_offsets = [req_meta.all_offsets[index] for index in active_indices]
            # 去掉 0 长度段并校验元数据对齐。
            buffers, sizes, offsets = self._normalize_transfer_ranges(
                active_keys, active_buffers, active_sizes, active_offsets
            )
            # 每个 key 的返回码与 key 一一对应。
            results = require_aligned_batch_results(
                "batch_copy_put",
                active_keys,
                self.m_store.batch_copy_put(active_keys, buffers, sizes, offsets),
            )
            # 记录 range 调试信息（仅在调试开关开启时输出）。
            _emit_range_debug_event("save", layer_id, active_sizes, active_offsets, results)
            # 负返回码表示该 key 写失败。
            failed_keys = [key for key, result in zip(active_keys, results, strict=True) if result < 0]
            # 失败 key 必须撤销并移出 active，防止后续误 commit。
            if failed_keys:
                # 先 revoke 后端对象。
                self._revoke_range_keys(failed_keys)
                # 再从存活集合剔除。
                self._active_put_keys.difference_update(failed_keys)
                # 严格模式下直接把失败抛给 worker。
                if self.raise_on_transfer_failure:
                    raise RuntimeError("Mooncake offload failed while saving shared KV/state")

        # 非最终层直接返回，commit 留到最后一层统一做。
        if not (layer_id == self.final_layer_id if final_group_layer is None else final_group_layer):
            return
        # 提交前再按存活集合过滤一次。
        active_keys = [key for key in req_meta.keys if key in self._active_put_keys]
        # 有存活 key 才提交；全部失败时无需 commit。
        if active_keys:
            try:
                # commit 返回码同样逐 key 对齐。
                commit_results = require_aligned_batch_results(
                    "batch_commit", active_keys, self.m_store.batch_commit(active_keys)
                )
                # 记录 commit 调试信息。
                _emit_commit_debug_event(layer_id, len(active_keys), commit_results)
            # commit 抛异常时对象状态未知，先撤销再上抛。
            except Exception:
                self._revoke_range_keys(active_keys)
                raise
            # 非 0 即提交失败。
            failed_keys = [key for key, result in zip(active_keys, commit_results, strict=True) if result != 0]
            # 只撤销失败 key，成功 key 已可见不能动。
            if failed_keys:
                self._revoke_range_keys(failed_keys)
            # 收集真正提交成功的 key。
            committed_keys = [key for key, result in zip(active_keys, commit_results, strict=True) if result == 0]
            # 通知 tracker 这些 put 已完成，后续不再重试。
            if self._session_tracker is not None:
                self._session_tracker.commit_put_keys(committed_keys)
            # 无论成败都从“已开写”集合移除，避免泄漏。
            self._remove_started_keys(active_keys)
            # 严格模式把部分提交失败升级为异常。
            if failed_keys and self.raise_on_transfer_failure:
                raise RuntimeError("Mooncake offload failed to publish shared KV/state")
        # 本步结束，清空以迎接下一步。
        self._active_put_keys = None

    # 处理同一物理层可能对应多个 group 的 range 任务列表。
    def _handle_range_layer_tasks(self, transfer_tasks: list[LayerTransferTask]) -> None:
        # 列表中所有任务共享同一物理层号。
        layer_id = transfer_tasks[0].layer_id
        try:
            # 逐 group 构建并传输本层地址。
            for task in transfer_tasks:
                # shared 由 build_shared_data 预计算，这里只补层内地址。
                shared = task.shared_block_data
                if shared is None:
                    # range 路径必须携带共享块数据。
                    raise RuntimeError("Layerwise range save requires shared block metadata")
                # 选 group 对应构建器。
                builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
                # 只算本层，复用共享行。
                req_meta = builder.build_addrs(shared, task.layer_idx_in_group)
                # range 路径不接受 GVA 元数据。
                if not isinstance(req_meta, LayerRangeReqMeta):
                    raise TypeError(f"Expected layerwise range metadata, got {type(req_meta).__name__}")
                # 用物理层号覆盖，保证事件与同步都按物理层对齐。
                req_meta.layer_id = layer_id
                # 恢复该 group 上一步的存活集合。
                self._active_put_keys = self._group_put_keys.get(task.group_id)
                # 捕获异常是为了保证 group 状态一定回写。
                try:
                    # group 末层或模型末层都要触发 commit。
                    self._handle_range_request(req_meta, task.final_group_layer or layer_id == self.final_layer_id)
                # 无论成功与否都回写存活集合，供该 group 下一层继续使用。
                finally:
                    self._group_put_keys[task.group_id] = self._active_put_keys
                # 每个请求完成一层，计数 -1。
                for req_id in req_meta.req_ids:
                    # 每层都要减，但只有归零才通知完成。
                    self.dec_stored_request(req_id)
                    # 多 group 时不会提前唤醒。
                    if self.try_finish_and_delete_stored_request(req_id):
                        # 登记请求完成。
                        self.set_finished_request(req_id)
        # 任一 group 失败都要撤销本步全部已开写对象，避免半写。
        except Exception as exc:
            # 记录致命错误，供 worker 的 raise_if_failed 感知。
            self._fatal_error = exc
            # All started objects belong to the failed forward step, including
            # groups whose first physical layer has not been visited yet.
            # 与准备阶段共用锁读取全量已开写 key。
            with self._put_started_keys_lock:
                # 快照当前集合并统一撤销。
                keys_to_revoke = list(self._put_started_keys)
            # 批量回收所有已开写对象。
            self._revoke_range_keys(keys_to_revoke)
            # 丢弃所有 group 状态，下一步从头开始。
            self._group_put_keys.clear()
            # 上抛后消费者线程终止，后续提交会被拒绝。
            raise
        # 无论成败都置位层完成并归还队列计数，避免 worker 永久等待。
        finally:
            # 通知该层保存结束。
            self.layer_save_finished_events[layer_id].set()
            # 清空引用，帮助释放本层 buffer。
            transfer_tasks.clear()
            # 归还队列计数。
            self.request_queue.task_done()

    # 队列消费入口：区分 revoke 任务、空任务、range 与 GVA 旧路径。
    def _handle_request(  # type: ignore[override]
        self, request: list[LayerTransferTask] | _LayerRevokeTask
    ):
        # revoke 任务只做回收，不需要构建地址。
        if isinstance(request, _LayerRevokeTask):
            try:
                # 回收失败已在内部记录，不会外抛。
                self._revoke_range_keys(list(request.keys))
            # 务必归还队列计数。
            finally:
                self.request_queue.task_done()
            return
        # 空任务直接结束。
        if not request:
            self.request_queue.task_done()
            return
        # block_key 后端走 range 路径，task_done 由内部完成。
        if request[0].use_key_major_ranges:
            self._handle_range_layer_tasks(request)
            return
        # GVA 旧路径以物理层号同步。
        layer_id = request[0].layer_id
        try:
            # 整批 copy 失败即降级保存。
            if not self._copy_gva_layers(request):
                # 关掉本线程后续 save，避免持续失败。
                self.save_disabled.set()
                # 严格模式把相关请求标记失败。
                if self.raise_on_transfer_failure:
                    self._mark_failed_requests([br.request for task in request for br in task.block_ranges])
                # WRITE_FAIL removes the key even if batch_alloc returned
                # an existing allocation. Leave unpublished writes for eviction
                # after their lease expires instead of deleting shared keys.
                # 本步不再发布任何新 key。
                self.write_results.clear()
                # 清掉待发布标记。
                for task in request:
                    task.write_finish_keys.clear()
        # 未捕获异常记录为致命错误，由上层 raise_if_failed 感知。
        except Exception as exc:
            # 记录根因。
            self._fatal_error = exc
            raise
        # 无论成败都要完成剩余簿记。
        finally:
            # 逐任务减计数；shared 路径没有 block_ranges 时用 shared.req_ids。
            for task in request:
                # 收集该任务涉及的请求 id。
                req_ids = [br.request.req_id for br in task.block_ranges]
                # 兼容只有 shared 数据的任务。
                if not req_ids and task.shared_block_data is not None:
                    # 回退到共享数据里的请求 id。
                    req_ids = task.shared_block_data.req_ids
                # 每层都要减，但只有归零才通知完成。
                for req_id in req_ids:
                    self.dec_stored_request(req_id)
                    if self.try_finish_and_delete_stored_request(req_id):
                        self.set_finished_request(req_id)
            # 通知该物理层保存结束。
            self.layer_save_finished_events[layer_id].set()
            # 清空引用帮助释放。
            request.clear()
            # 归还队列计数。
            self.request_queue.task_done()

    # GVA 写路径：逐 group 构建地址并合并成一次 batch_copy。
    def _copy_gva_layers(self, transfer_tasks: list[LayerTransferTask]) -> bool:
        # 已降级则直接放弃本层。
        if self.save_disabled.is_set():
            return False
        # 同层所有 group 共享物理层号。
        physical_layer = transfer_tasks[0].layer_id
        has_any_save = False
        # 收集各 group 展平数组，最后统一拼接。
        all_gvas = []
        # device 地址数组。
        all_addrs = []
        # 长度数组。
        all_sizes = []
        # 本层涉及的 save key。
        all_save_keys: list[str] = []
        # 需要在最后一个实际层之后发布的 key。
        write_finish_keys: list[str] = []
        # 逐 group 构建本层地址。
        for task in transfer_tasks:
            # shared 为空说明该 group 本层无写。
            shared = task.shared_block_data
            if shared is None:
                continue
            # 本层至少有一个 group 要写。
            has_any_save = True
            # 选 group 构建器。
            builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
            # 只补本层地址。
            req_meta = builder.build_addrs(shared, task.layer_idx_in_group)
            # GVA 路径必须是逐项三元组元数据。
            if not isinstance(req_meta, LayerBatchReqMeta):
                raise TypeError(f"Expected GVA layer metadata, got {type(req_meta).__name__}")
            # 汇总 save key 与待发布 key。
            all_save_keys.extend(shared.save_keys)
            write_finish_keys.extend(task.write_finish_keys)
            # 收集展平后的 gva/addr/size。
            all_gvas.append(req_meta.gvas_array)
            all_addrs.append(req_meta.addr_array)
            all_sizes.append(req_meta.size_array)
        # 有数据才需要等 NPU 写完并调用后端。
        if has_any_save:
            # 保证本层 device 数据可见。
            self.sync_save_events[physical_layer].synchronize()
            # 多 group 拼成一维；只有一个 group 时直接复用原数组。
            gvas_array = np.concatenate(all_gvas) if len(all_gvas) > 1 else all_gvas[0]
            # 地址与 gva 同序拼接。
            addr_array = np.concatenate(all_addrs) if len(all_addrs) > 1 else all_addrs[0]
            # 长度与地址一一对应。
            size_array = np.concatenate(all_sizes) if len(all_sizes) > 1 else all_sizes[0]
            # direction 0 = L2G 写。
            res = self._batch_copy(gvas_array, addr_array, size_array, 0)
            # 非 0 表示整批失败。
            if res != 0:
                return False
            # 拷贝期间可能被其他线程置位降级。
            if self.save_disabled.is_set():
                return False
            # 记录每个 key 的写结果，供后续 write_finish 校验。
            if all_save_keys:
                # 去重避免同一 key 重复记账。
                save_keys = list(dict.fromkeys(all_save_keys))
                # 保存首个非零结果，后续层沿用。
                for key in save_keys:
                    # write_results 记录该 key 的写返回码。
                    self.write_results[key] = self.write_results.get(key, 0) or res
            # 本层可能是最后一个实际层，需要发布 write_finish。
            if write_finish_keys:
                # 去重待发布 key。
                finish_keys = list(dict.fromkeys(write_finish_keys))
                # 有 key 未成功拷贝就不能发布，同时弹掉其记账。
                if any(self.write_results.pop(key, None) != 0 for key in finish_keys):
                    # 记录缺失成功拷贝的 key。
                    logger.error("Memcache publication lacks successful copies: keys=%s", finish_keys)
                    # 放弃本层发布。
                    return False
                # A failed publication response does not prove WRITE_OK failed
                # remotely. Never compensate it with WRITE_FAIL (key removal).
                # 清空待发布标记，避免下一步重复发布。
                for task in transfer_tasks:
                    # 本任务不再发布任何 key。
                    task.write_finish_keys.clear()
                # 0 表示成功发布该 key。
                finish_results = self.m_store.batch_write_finish(finish_keys, [0] * len(finish_keys))
                # 发布结果必须完整且全为 0。
                if (
                    finish_results is None
                    or len(finish_results) != len(finish_keys)
                    or any(result != 0 for result in finish_results)
                ):
                    # 记录发布失败详情。
                    logger.error("Memcache write publication failed: keys=%s results=%s", finish_keys, finish_results)
                    # 发布失败同样降级。
                    return False
        # 全部成功。
        return True


# 接收线程：按 key/地址批量读入 device buffer，失败时标记 block 失效。
class KVCacheStoreLayerRecvingThread(KVTransferThread):
    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        dcp_size: int,
        page_size_bytes: int,
        ready_event: threading.Event,
        layer_load_finished_events: list[threading.Event],
        layer_save_finished_events: list[threading.Event],
        sync_save_events: list[torch.npu.Event],
        num_layers: int,
        group_builders: list[LayerBatchBuilder] | None = None,
        external_slot_release_waiter: Callable[[int], None] | None = None,
        save_failure_checker: Callable[[], None] | None = None,
        invalid_block_ids: set[int] | None = None,
        invalid_block_ids_lock: threading.Lock | None = None,
        load_abort_event: threading.Event | None = None,
        load_session_lock: threading.Lock | None = None,
    ):
        super().__init__(
            m_store,
            token_database,
            block_size,
            tp_rank,
            dcp_size,
            ready_event,
            name="KVCacheStoreLayerRecvingThread",
        )
        # 每层读完成事件，worker 用它触发计算。
        self.layer_load_finished_events = layer_load_finished_events
        # 复用前必须等源层保存完成，读线程只观察不置位。
        self.layer_save_finished_events = layer_save_finished_events
        # 与发送侧共享的 NPU 事件。
        self.sync_save_events = sync_save_events
        # 最后一层读完才通知请求完成。
        self.final_layer_id = num_layers - 1
        # 可选回调：释放外部 slot（如 KVPP 持有者）。
        self.external_slot_release_waiter = external_slot_release_waiter
        # 等待复用期间周期性检查保存是否已失败。
        self.save_failure_checker = save_failure_checker
        # 读失败的 block 注入失效集合。
        self._invalid_block_ids = invalid_block_ids if invalid_block_ids is not None else set()
        # 与 worker 共用锁，保证失效信息跨线程可见。
        self._invalid_block_ids_lock = invalid_block_ids_lock or threading.Lock()
        # 外部取消时置位，线程在批处理边界提前退出。
        self._load_abort_event = load_abort_event or threading.Event()
        # 串行化 session 清理与正在进行的读。
        self._load_session_lock = load_session_lock or threading.Lock()
        # 当前 group 仍需读取的 key 下标。
        self._active_load_indices: set[int] | None = None
        # 每 group 的存活下标 + 对应 shared 身份，用于跨层继承。
        self._group_load_indices: dict[int, tuple[SharedBlockData, set[int] | None]] = {}
        # 每 group 一个地址构建器。
        self.group_builders: list[LayerBatchBuilder] | None = group_builders
        # 兼容单 group：group0 的 builder 即默认 builder。
        if group_builders is not None:
            # 注入时复用 group0。
            self.layer_batch_builder = group_builders[0]
        else:
            # 未注入时自建 group0 构建器。
            self.layer_batch_builder = LayerBatchBuilder(
                token_database,
                page_size_bytes,
                num_layers,
                group_id=0,
            )

    # 接收侧构建 load 数据：is_save=False 选择 load gva/key 表。
    def build_shared_data(self, task: LayerTransferTask) -> SharedBlockData | None:
        """Pre-compute block rows shared by every layer in the task."""
        # 按 group 选构建器。
        if self.group_builders is not None:
            builder = self.group_builders[task.group_id]
        else:
            # 未注入时退回默认 builder。
            builder = self.layer_batch_builder
        # load 方向构建。
        return builder.build_shared(task, is_save=False)

    # 把失败任务涉及的 block_id 标注失效，调度器会避免再命中。
    def _mark_invalid_transfer_task_blocks(self, transfer_tasks: list[LayerTransferTask]) -> None:
        # 收集所有需要失效的 block id。
        block_ids: set[int] = set()
        # 遍历每个任务的所有 block 区间。
        for task in transfer_tasks:
            for block_range in task.block_ranges:
                # 优先 group 化 block 表，兼容单 group。
                request_block_ids = (
                    block_range.request.block_ids_by_group[task.group_id]
                    if task.group_id < len(block_range.request.block_ids_by_group)
                    else block_range.request.block_ids
                )
                # 裁剪到真实分配范围，防止负下标或越界。
                start = max(0, block_range.start_block)
                # 结束位置不超过表长度。
                end = min(block_range.end_block, len(request_block_ids))
                # 收集完整块区间内的 block。
                block_ids.update(request_block_ids[start:end])
                # 尾块单独加入。
                partial_index = block_range.partial_block_index
                # 尾块下标有效才加入。
                if partial_index is not None and 0 <= partial_index < len(request_block_ids):
                    block_ids.add(request_block_ids[partial_index])
        # 与 worker/scheduler 共享的集合必须加锁写。
        with self._invalid_block_ids_lock:
            self._invalid_block_ids.update(block_ids)

    # range 路径按 key 下标映射回 block_id 再失效。
    def _mark_invalid_range_indices(self, req_meta: LayerRangeReqMeta, indices: list[int]) -> None:
        with self._invalid_block_ids_lock:
            # 加锁批量更新失效集合。
            self._invalid_block_ids.update(req_meta.block_ids[index] for index in indices)

    # 单层 range 读：失败只剔除对应下标，其余块继续读。
    def _handle_range_request(self, req_meta: LayerRangeReqMeta, shared: SharedBlockData) -> None:
        # 本层物理层号。
        layer_id = req_meta.layer_id
        # 新一步/首层：默认所有 key 都还需要读。
        if self._active_load_indices is None or layer_id == 0:
            # 初始存活集合是全部下标。
            self._active_load_indices = set(range(len(req_meta.keys)))
        assert self._active_load_indices is not None
        # Read the abort flag once: this comprehension covers every key of the
        # layer, so an is_set() per key is pure overhead in the receive thread.
        # 先声明类型，便于全量路径直接用 range 避免构造列表。
        active_indices: range | list[int]
        # 已取消：本层不再发起任何读。
        if self._load_abort_event.is_set():
            # 清空下标。
            active_indices = []
            # 清空 key。
            active_keys = []
        # 全量存活时直接用原始顺序，省掉索引过滤。
        elif len(self._active_load_indices) == len(req_meta.keys):
            # The shared row ordering is fixed for the group in this step.
            # Keep all rows together until a failed read removes an index.
            # 直接用 range 表示全选。
            active_indices = range(len(req_meta.keys))
            # key 列表与 shared 完全一致。
            active_keys = req_meta.keys
            # 地址表同样整体复用。
            active_buffers = req_meta.all_buffers
            # 长度表整体复用。
            active_sizes = req_meta.all_sizes
            # 偏移表整体复用。
            active_offsets = req_meta.all_offsets
        # 有失败剔除后，按下标挑出仍存活的 key 与对应地址行。
        else:
            # 仍存活的下标。
            active_indices = [index for index in range(len(req_meta.keys)) if index in self._active_load_indices]
            # 对应 key。
            active_keys = [req_meta.keys[index] for index in active_indices]
            # 对应地址行。
            active_buffers = [req_meta.all_buffers[index] for index in active_indices]
            # 对应长度行。
            active_sizes = [req_meta.all_sizes[index] for index in active_indices]
            # 对应偏移行。
            active_offsets = [req_meta.all_offsets[index] for index in active_indices]
        # 有存活 key 才发起读。
        if active_keys:
            # 去掉 0 长度段并校验元数据对齐。
            buffers, sizes, offsets = self._normalize_transfer_ranges(
                active_keys, active_buffers, active_sizes, active_offsets
            )
            # Session cleanup on the worker thread must wait for an
            # in-flight range read. Recheck abort under the same lock so
            # a queued batch cannot start after cleanup closed the session.
            # 与 session 清理互斥。
            with self._load_session_lock:
                # 等锁期间被取消，直接放弃本层。
                if self._load_abort_event.is_set():
                    return
                # 一次性批量读，减少 RPC。
                batch_results = self.m_store.batch_copy_get(active_keys, buffers, sizes, offsets)
            # 返回码与 key 一一对应。
            results = require_aligned_batch_results("batch_copy_get", active_keys, batch_results)
            # 记录读调试信息。
            _emit_range_debug_event("load", layer_id, active_sizes, active_offsets, results)
            # 负返回码表示该 key 读失败。
            failed_indices = [index for index, result in zip(active_indices, results, strict=True) if result < 0]
            # 失败下标：标记 block 失效并从后续层剔除。
            if failed_indices:
                # 先把对应 block 注入失效集合。
                self._mark_invalid_range_indices(req_meta, failed_indices)
                # 再从存活集合移除，后续层不再读它。
                self._active_load_indices.difference_update(failed_indices)

        # 最后一层：通知已读完的请求。
        if layer_id == self.final_layer_id:
            # 逐请求检查是否最后 chunk。
            for req_id, is_last_chunk in zip(req_meta.req_ids, shared.is_last_chunks, strict=True):
                # 只有最后 chunk 才算请求真正完成。
                if is_last_chunk:
                    self.set_finished_request(req_id)
            # 清零，下一步重新初始化。
            self._active_load_indices = None

    # 复用共享 buffer 前，等源层保存真正结束。
    def _wait_for_reuse_saves(self, data: LayerLoadTask) -> bool:
        # 逐个源层等待。
        for source in data.wait_for_save_layers:
            # 分片等待，可响应 stop 与失败。
            if not self._wait_for_event(self.layer_save_finished_events[source], self.save_failure_checker):
                return False
            # 等事件期间检查保存是否已失败。
            if self.save_failure_checker is not None:
                self.save_failure_checker()
            # Saves record this event at the layer end, after compute has read
            # the cache. Even a source with no PUT tasks must finish that work
            # before a future layer can overwrite its shared buffer.
            # 等 NPU 侧写完成，保证数据已离开 device。
            self.sync_save_events[source].synchronize()
            # 源层用完后释放外部 slot。
            if self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(source)
        # 返回 True 表示所有依赖都已就绪。
        return True

    # 一层（可能多 group）的 range 读任务。
    def _handle_range_layer_task(self, data: LayerLoadTask) -> None:
        # 本任务对应的物理层号。
        layer_id = data.layer_id
        try:
            # 等上一段计算真正结束，才能安全覆盖 buffer。
            if data.compute_boundary is not None:
                # 计算边界与读线程同步。
                data.compute_boundary.synchronize()
            # 源层未就绪（或已失败）直接返回，finally 仍会置事件。
            if not self._wait_for_reuse_saves(data):
                return

            # 可选门控：控制读与计算的先后。
            if data.load_gate is not None:
                # 门控未就绪（或已停止）直接返回。
                if not self._wait_for_event(data.load_gate):
                    return
            # 本层占用结束，释放外部 slot。
            if self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(layer_id)
            # 逐 group 读本层。
            for task in data.transfer_tasks:
                # shared 由 build_shared_data 预计算。
                shared = task.shared_block_data
                if shared is None:
                    # range 路径必须携带共享块数据。
                    raise RuntimeError("Layerwise range load requires shared block metadata")
                # 选 group 构建器。
                builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
                # 只补本层地址。
                req_meta = builder.build_addrs(shared, task.layer_idx_in_group)
                # range 路径不接受 GVA 元数据。
                if not isinstance(req_meta, LayerRangeReqMeta):
                    raise TypeError(f"Expected layerwise range metadata, got {type(req_meta).__name__}")
                # 用物理层号覆盖。
                req_meta.layer_id = layer_id
                # Resident and shared layers can select different requests within one group.
                # 取该 group 上一步保存的状态。
                previous = self._group_load_indices.get(task.group_id)
                # shared 身份相同才继承存活下标；否则视为新一批从全量开始。
                self._active_load_indices = previous[1] if previous is not None and previous[0] is shared else None
                # 执行本层读。
                self._handle_range_request(req_meta, shared)
                # group 末层：删除该 group 状态。
                if task.final_group_layer:
                    # 弹出状态。
                    self._group_load_indices.pop(task.group_id, None)
                else:
                    # 否则保存 shared 身份与存活下标，供该 group 下一层继承。
                    self._group_load_indices[task.group_id] = (shared, self._active_load_indices)
        # 任一异常：本步读全部作废。
        except Exception as exc:
            # 记录致命错误。
            self._fatal_error = exc
            # 有存活集合就清空。
            if self._active_load_indices is not None:
                self._active_load_indices.clear()
            # 涉及 block 全部失效，防止后续命中坏数据。
            self._mark_invalid_transfer_task_blocks(data.transfer_tasks)
            # 通知 worker 与其他读取尽快退出。
            self._load_abort_event.set()
            # 上抛后消费者线程终止。
            raise
        # 无论成败都置位层完成，避免 worker 等待。
        finally:
            # 已置位则不重复。
            if not self.layer_load_finished_events[layer_id].is_set():
                self.layer_load_finished_events[layer_id].set()
            # 归还队列计数。
            self.request_queue.task_done()

    # 队列消费入口：range 路径与 GVA 旧路径分流。
    def _handle_request(  # type: ignore[override]
        self, data: LayerLoadTask
    ):
        # block_key 后端走 range 读，task_done 由内部完成。
        if data.transfer_tasks and data.transfer_tasks[0].use_key_major_ranges:
            self._handle_range_layer_task(data)
            return
        # GVA 路径失败即降级 load。
        try:
            # 整批读失败即降级。
            if not self._copy_gva_layers(data):
                # 关闭本线程后续 load。
                self.load_disabled.set()
                # 标记相关请求失败。
                self._mark_failed_requests([br.request for task in data.transfer_tasks for br in task.block_ranges])
        # 记录根因。
        except Exception as exc:
            self._fatal_error = exc
            raise
        finally:
            # 无论成败都置位层完成事件。
            self.layer_load_finished_events[data.layer_id].set()
            # 归还队列计数。
            self.request_queue.task_done()

    # GVA 读路径：合并所有 group 的地址后一次 batch_copy(G2L)。
    def _copy_gva_layers(self, data: LayerLoadTask) -> bool:
        # Layerwise threads only run when the worker-side
        # protocol gate is on; every store call below sits on the Backend ABC.
        # 本层要读的任务列表。
        transfer_tasks = data.transfer_tasks
        # 本层物理层号。
        layer_id = data.layer_id
        # 可选门控事件。
        load_gate = data.load_gate
        # 复用 buffer 前先等源层保存结束。
        if not self._wait_for_reuse_saves(data):
            return False

        # 已降级：释放 slot 后放弃。
        if self.load_disabled.is_set():
            # 释放本层外部 slot。
            if self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(layer_id)
            return False

        # 本层无传输：仍要释放 slot 并让层完成。
        if len(transfer_tasks) == 0:
            # 有回调就释放 slot。
            if self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(layer_id)
            # 断言事件尚未置位，防止重复完成。
            assert not self.layer_load_finished_events[layer_id].is_set()
            logger.debug("Layer load event set: layer %d", layer_id)
            # 返回 True 让上层置位层完成。
            return True

        # Build req_meta for all tasks first; if all are None, early return.
        # 先为所有 task 构建元数据；全部为空时再统一早退。
        task_metas: list[tuple[LayerTransferTask, LayerBatchReqMeta]] = []
        # 逐 task 构建本层地址。
        for task in transfer_tasks:
            # 取该 task 预计算的共享数据。
            shared = task.shared_block_data
            # 选 group 构建器。
            builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
            # 已有共享数据：只补本层地址。
            if shared is not None:
                # 只算本层。
                built_meta = builder.build_addrs(shared, task.layer_idx_in_group)
                # GVA 路径必须是逐项三元组元数据。
                if not isinstance(built_meta, LayerBatchReqMeta):
                    raise TypeError(f"Expected GVA layer metadata, got {type(built_meta).__name__}")
                # 共享数据路径的元数据。
                req_meta: LayerBatchReqMeta | None = built_meta
            else:
                # 无共享数据：走完整 build（兼容旧调用）。
                candidate_meta = builder.build(task, is_save=False)
                # build 可能返回 None（本层无块可传）。
                if candidate_meta is not None and not isinstance(candidate_meta, LayerBatchReqMeta):
                    # 类型不符则报错。
                    raise TypeError(f"Expected GVA layer metadata, got {type(candidate_meta).__name__}")
                req_meta = candidate_meta
            # 有元数据才纳入本层批次。
            if req_meta is not None:
                task_metas.append((task, req_meta))

        # 全部为空：无实际读，直接标记完成。
        if not task_metas:
            # 释放外部 slot。
            if self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(layer_id)
            # 断言事件尚未置位。
            assert not self.layer_load_finished_events[layer_id].is_set()
            logger.debug("Layer load event set: layer %d", layer_id)
            # 返回 True。
            return True

        # 读前等待门控。
        if load_gate is not None:
            # 门控未就绪则放弃本层。
            if not self._wait_for_event(load_gate):
                return False

        # 汇总本层所有请求 id。
        all_req_ids: set[str] = set()
        # 其中属于最后 chunk 的请求 id。
        last_chunk_req_ids: set[str] = set()
        # 收集各 task 的展平数组。
        all_gvas = []
        # device 地址数组。
        all_addrs = []
        # 长度数组。
        all_sizes = []
        for task, req_meta in task_metas:
            # 逐 task 汇总请求与数组。
            for req_id, is_last_chunk in zip(req_meta.req_ids, req_meta.is_last_chunks):
                # 记录请求 id 与是否最后 chunk。
                all_req_ids.add(req_id)
                # 最后 chunk 单独记录，末层据此通知完成。
                if is_last_chunk:
                    # 记录最后 chunk 请求。
                    last_chunk_req_ids.add(req_id)
            # 收集 gva。
            all_gvas.append(req_meta.gvas_array)
            # 收集地址。
            all_addrs.append(req_meta.addr_array)
            # 收集长度。
            all_sizes.append(req_meta.size_array)

        # 多 task 拼接；单 task 直接复用。
        gvas_array = np.concatenate(all_gvas) if len(all_gvas) > 1 else all_gvas[0]
        # 地址与 gva 同序拼接。
        addr_array = np.concatenate(all_addrs) if len(all_addrs) > 1 else all_addrs[0]
        # 长度与地址一一对应。
        size_array = np.concatenate(all_sizes) if len(all_sizes) > 1 else all_sizes[0]
        # 读前释放外部 slot（本层不再需要独占）。
        if self.external_slot_release_waiter is not None:
            # 有回调则释放。
            self.external_slot_release_waiter(layer_id)
        # direction 1 = G2L 读。
        res = self._batch_copy(gvas_array, addr_array, size_array, 1)
        # 前几层或失败时打印，兼顾可观测性与日志量。
        if layer_id <= 2 or res != 0:
            logger.debug(
                "load_thread: layer=%d groups=%d blocks=%d res=%d",
                layer_id,
                len(all_gvas),
                len(gvas_array),
                res,
            )
        # 非 0 表示整批失败。
        if res != 0:
            return False

        # 末层通知最后 chunk 的请求完成。
        if layer_id == self.final_layer_id:
            # 逐请求判断。
            for req_id in all_req_ids:
                # 只有最后 chunk 才算完成。
                if req_id in last_chunk_req_ids:
                    self.set_finished_request(req_id)
        # 完成前断言事件尚未被置位，防止重复完成。
        assert not self.layer_load_finished_events[layer_id].is_set(), f"thread: {layer_id} load failed "
        # 正常完成日志。
        logger.debug("Layer load event set: layer %d", layer_id)
        # transfer_tasks aliases KVPoolWorker.layer_load_tasks[layer_id]. Do
        # not mutate the worker-owned list from this asynchronous thread. The
        # worker replaces all per-layer lists at the beginning of every step.
        # 返回 True，由上层置位层完成事件。
        return True
