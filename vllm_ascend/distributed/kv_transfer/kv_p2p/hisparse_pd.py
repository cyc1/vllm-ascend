# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Adapt Mooncake transfers to HiSparse Host Source and NPU Indexer groups."""

# =============================================================================
# 【源码阅读导读】HiSparse PD 适配层：在 V2 Mooncake Pull/Push 上支持主机侧 KV
#
# 文件职责：
#   把 HiSparse（稀疏 KV / DSA）场景的“主 KV 放主机内存、Indexer 放 NPU HBM”的
#   混合布局，适配到 V2 Mooncake Pull/Push 连接器上。包括：Host Source 的页内 MLA
#   组件拆分与重排、D 侧 Host/Indexer 目标缓存注册、MemFabric 传输的读写地址生成。
#
# 在整体链路中的位置：
#   属于 D2RH/SFA 扩展，但实现方式与 V1 单体文件不同——它直接继承 V2 包
#   kv_p2p/mooncake/ 的 MooncakePullConnector、_MemFabricPullWorker、
#   MooncakePushConnectorWorker 和 _MemFabricTransport，只在 worker/thread 层做
#   子类扩展。AscendMultiConnector 在 use_hisparse + transfer_backend=memfabric 时
#   会把 MooncakeConnectorV2 替换为 _HiSparseMooncakePullConnector。
#
# 阅读顺序 / 关键类：
#   1. validate_hisparse_pd_config：先看合法的 P/D 布局约束
#   2. _HiSparseMooncakePullConnector：入口，创建 _HiSparsePDWorker
#   3. _HiSparseDestinationCaches：D 侧 Host Source / NPU Indexer 的注册与裁剪
#   4. _HiSparsePullThread：D 拉取时把 P 的 MLA 组件拼进 Host 页并重排
#   5. _HiSparsePushWorker / _MemFabricPushWorker：P 侧逐层 Push 的地址生成
#
# 关键概念：
#   - HiSparse Host Source：主 KV 常驻 host（CPU）内存，按 host page 组织；
#     NPU 上只保留 hisparse_indexer 组，二者都参与 KV 传输。
#   - MemFabric：这里的传输后端是 MemFabric（URMA），不是 Mooncake TE；
#     源和目的都需要注册 MR，读写地址是 uint64 数组。
#   - MLA 组件：一个 Host 页内可能依次是 NoPE latent 与 RoPE，需按
#     _mla_components 计算每组件在页内的偏移与 token 字节数。
#   - 共享 Host 池：hisparse_shared_host_pool 时仅 TP rank0 导入共享 host 分配，
#     其它 rank 复用，避免重复注册。
#
# 注意：
#   - 本文件只做适配，Pull/Push 的主流程仍在 V2 包；读之前建议先看
#     kv_p2p/mooncake/pull_worker.py 与 push_worker.py。
#   - 地址计算对“页是否完整”非常敏感：_push_pages / _append_page_writes 会区分
#     首页、整页、尾页，partial page 与 full page 的拼接方式不同。
#   - Host 页内组件重排（_reorder_host_pages）会原地改写 host 内存，调试时注意
#     它发生在 READ 完成之后。
# =============================================================================
import ctypes
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.config import ModelConfig, VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakePPTransferMetadata,
    MooncakeTPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullRecvingThread,
    _MemFabricPullWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    LayerTransferBatch,
    LayerTransferRequest,
    MooncakePushConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport import _MemFabricTransport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    as_kv_cache_tensors,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import as_uint64_transfer_array
from vllm_ascend.utils import get_kv_cache_tensor_layers

WriteAddresses = tuple[list[int], list[int], list[int]]


def _contiguous_page_ranges(local_ids: Sequence[int], remote_ids: Sequence[int]):
    """Return the lowest page IDs and page count for each run of matching full pages."""
    local = np.asarray(local_ids, dtype=np.uint64)
    remote = np.asarray(remote_ids, dtype=np.uint64)
    local_steps, remote_steps = np.diff(local.view(np.int64)), np.diff(remote.view(np.int64))
    joins = (local_steps == remote_steps) & (np.abs(local_steps) == 1)
    # Adjacent legal steps in opposite directions would revisit a page.
    turns = joins[1:] & joins[:-1] & (local_steps[1:] != local_steps[:-1])
    joins[1:] &= ~turns
    starts = np.concatenate(([0], np.flatnonzero(~joins) + 1))
    stops = np.concatenate((starts[1:], [local.size]))
    low = np.where(local[starts] <= local[stops - 1], starts, stops - 1)
    return local[low], remote[low], (stops - starts).astype(np.uint64)


# 【阅读提示】HiSparse 的 D 侧拉取线程：把父类 V2 Pull 的地址生成拆成两类——
# 普通层仍走 Mooncake TE；host_resident 层改走 MemFabric READ，把 P 的 MLA 组件
# 直接写进 D Host Source 的 token-major 页。若页内组件顺序与 P 不一致，返回一个
# 延迟回调（_reorder_host_pages）在 READ 完成后做页内重排。
class _HiSparsePullThread(MooncakePullRecvingThread):
    def _append_spec_transfer_addresses(
        self,
        spec_index,
        remote_pcp_rank,
        remote_tp_rank,
        remote_pcp_size,
        remote_tp_size,
        remote_dcp_size,
        transfer_entries_by_layer,
        remote_metadata,
        src_list,
        dst_list,
        length_list,
    ) -> Callable[[], None] | None:
        if self.pcp_size != 1 or remote_dcp_size != 1:
            raise ValueError("HiSparse Pull requires D PCP=1 and P DCP=1")
        host_layers = {
            pair: entries
            for pair, entries in transfer_entries_by_layer.items()
            if self.kv_cache_config.kv_cache_groups[self.group_indices[pair[0]]].host_resident
        }
        ordinary = {pair: entries for pair, entries in transfer_entries_by_layer.items() if pair not in host_layers}
        if ordinary:
            super()._append_spec_transfer_addresses(
                spec_index,
                remote_pcp_rank,
                remote_tp_rank,
                remote_pcp_size,
                remote_tp_size,
                remote_dcp_size,
                ordinary,
                remote_metadata,
                src_list,
                dst_list,
                length_list,
            )
        if not host_layers:
            return None

        pages_to_reorder: dict[int, tuple[int, int, int]] = {}
        spec = self.kv_cache_specs[spec_index]
        peer = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        for (local_index, remote_index), entries in host_layers.items():
            self._append_host_layer_reads(
                spec,
                local_index,
                remote_index,
                peer.kv_caches_base_addr[remote_index],
                remote_metadata,
                entries,
                local_chunks=src_list,
                remote_chunks=dst_list,
                length_chunks=length_list,
                pages_to_reorder=pages_to_reorder,
            )
        return partial(self._reorder_host_pages, pages_to_reorder) if pages_to_reorder else None

    def _append_host_layer_reads(
        self,
        spec,
        local_index,
        remote_index,
        remote_bases,
        remote_metadata,
        entries,
        *,
        local_chunks,
        remote_chunks,
        length_chunks,
        pages_to_reorder,
    ):
        row_bytes, components = self._host_pull_components(
            spec, local_index, remote_index, remote_bases, remote_metadata
        )
        local_base = self.kv_caches_base_addr[local_index][0]
        local_stride = self.block_strides[local_index][0]
        page_bytes = spec.block_size * row_bytes
        can_coalesce = len(components) == 1 and local_stride == components[0][1] == page_bytes
        local_dsts: list[int] = []
        remote_srcs: list[int] = []
        lengths: list[int] = []
        for _, local_blocks, remote_blocks in entries:
            if can_coalesce:
                if len(local_blocks) != len(remote_blocks):
                    raise ValueError("HiSparse Pull requires matching local and remote block counts")
                if not local_blocks:
                    continue
                remote_base, remote_stride, _, _ = components[0]
                self._append_block_transfer_addresses(
                    _contiguous_page_ranges(local_blocks, remote_blocks),
                    local_base,
                    remote_base,
                    local_stride,
                    remote_stride,
                    page_bytes,
                    local_chunks,
                    remote_chunks,
                    length_chunks,
                )
                continue
            for local_block, remote_block in zip(local_blocks, remote_blocks, strict=True):
                local_page = local_base + local_block * local_stride
                if self._append_host_page_reads(
                    local_page, remote_block, components, spec.block_size, row_bytes, local_dsts, remote_srcs, lengths
                ):
                    pages_to_reorder[local_page] = (spec.block_size, row_bytes, components[0][2])
        if lengths:
            local_chunks.append(as_uint64_transfer_array(local_dsts))
            remote_chunks.append(as_uint64_transfer_array(remote_srcs))
            length_chunks.append(as_uint64_transfer_array(lengths))

    @staticmethod
    def _append_host_page_reads(
        local_page, remote_block, components, tokens_per_page, row_bytes, local_dsts, remote_srcs, lengths
    ):
        remote_pages = [
            (base + remote_block * stride, token_bytes, row_offset)
            for base, stride, token_bytes, row_offset in components
        ]
        # MemFabric READ accepts local destinations before remote sources.
        if len(remote_pages) == 1:
            remote_page, _, _ = remote_pages[0]
            local_dsts.append(local_page)
            remote_srcs.append(remote_page)
            lengths.append(tokens_per_page * row_bytes)
            return
        offset = 0
        for remote_page, token_bytes, _ in remote_pages:
            component_bytes = tokens_per_page * token_bytes
            local_dsts.append(local_page + offset)
            remote_srcs.append(remote_page)
            lengths.append(component_bytes)
            offset += component_bytes
        return True

    @staticmethod
    def _reorder_host_pages(pages: dict[int, tuple[int, int, int]]) -> None:
        scratch = np.empty(max(tokens * row_bytes for tokens, row_bytes, _ in pages.values()), dtype=np.uint8)
        for local_page, (tokens, row_bytes, first_component_bytes) in pages.items():
            page_bytes = tokens * row_bytes
            page = np.frombuffer((ctypes.c_uint8 * page_bytes).from_address(local_page), dtype=np.uint8)
            source = scratch[:page_bytes]
            source[:] = page
            rows = page.reshape(tokens, row_bytes)
            rows[:, :first_component_bytes] = source[: tokens * first_component_bytes].reshape(
                tokens, first_component_bytes
            )
            rows[:, first_component_bytes:] = source[tokens * first_component_bytes :].reshape(
                tokens, row_bytes - first_component_bytes
            )

    def _host_pull_components(self, spec, local_index, remote_index, bases, remote_metadata):
        """Describe P's MLA components and their offsets within a D Host row."""
        if len(self.kv_caches_base_addr[local_index]) != 1 or len(bases) not in (1, 2):
            raise ValueError("HiSparse Pull requires one Host Source and one or two P components")

        return _mla_components(
            spec.block_size,
            bases,
            remote_metadata,
            remote_index,
            self.block_lens[local_index][0],
            spec,
            getattr(self, "model_config", None),
        )


# 【阅读提示】解析 P 侧 MLA 缓存的组件布局：P 可能把 NoPE latent 与 RoPE 暴露成
# 1 个扁平 slot 或 2 个独立 slot，本函数统一换算成 (base, stride, token_bytes,
# row_offset)，并校验组件总大小恰好等于 D Host 页大小。扁平 slot 需要按
# kv_lora_rank / qk_rope_head_dim 拆出两段。
def _mla_components(
    tokens: int,
    bases: Sequence[int],
    source: MooncakeTransferMetadata | MooncakePPTransferMetadata,
    index: int,
    page_bytes: int,
    spec: AttentionSpec,
    model_config: ModelConfig | None,
) -> tuple[int, list[tuple[int, int, int, int]]]:
    sizes = source.block_lens[index]
    strides = source.block_strides[index]
    if len(bases) == 1 and len(source.block_shapes[index][0]) == 1:
        # Component-major MLA is advertised as one flat slot.
        if model_config is None:
            raise ValueError("HiSparse requires a model configuration to unpack a flat MLA slot")
        hf = model_config.hf_text_config
        latent_bytes = tokens * hf.kv_lora_rank * spec.dtype.itemsize
        rope_bytes = tokens * hf.qk_rope_head_dim * spec.dtype.itemsize
        if latent_bytes + rope_bytes > sizes[0]:
            raise ValueError("P MLA slot is smaller than its NoPE/RoPE payload")
        bases = [bases[0], bases[0] + latent_bytes]
        sizes = [latent_bytes, rope_bytes]
        strides = [strides[0], strides[0]]

    total_bytes = sum(sizes)
    if total_bytes != page_bytes:
        raise ValueError(
            f"HiSparse MLA component sizes {sizes} total {total_bytes} bytes, "
            f"but the Host Source page size is {page_bytes} bytes"
        )
    if any(size % tokens for size in sizes):
        raise ValueError(f"HiSparse MLA component sizes {sizes} must each be divisible by {tokens} tokens per page")

    row_offset = 0
    components = []
    for base, stride, size in zip(bases, strides, sizes, strict=True):
        token_bytes = size // tokens
        components.append((base, stride, token_bytes, row_offset))
        row_offset += token_bytes
    return row_offset, components


# 【阅读提示】D 侧 HiSparse 目标缓存管理：register_kv_caches 只保留参与传输的
# group（Host Source + NPU Indexer），临时收窄 kv_cache_config 后复用 V2 的普通
# 注册流程；_prepare_destination_caches 校验 Host Source 必须是 CPU tensor、
# 记录 Host 池区间，并按 hisparse_block_stride 对 Indexer 缓存做采样；
# _register_transfer_buffers 把每个 view 归并到所属 Host 池只注册一次 MR。
class _HiSparseDestinationCaches(MooncakeBaseConnectorWorker):
    def _register_transfer_buffers(self, ptrs: list[int], lengths: list[int]) -> None:
        # URMA is communication-based: both P sources and D Host/Indexer destinations need MRs.
        regions: dict[int, int] = {}
        for ptr, length in zip(ptrs, lengths, strict=True):
            for base, size in getattr(self, "_host_pool_regions", {}).items():
                if base <= ptr < base + size:
                    if ptr + length > base + size:
                        raise ValueError("HiSparse transfer region exceeds its Host pool")
                    # Register the owner once instead of overlapping per-layer Source views.
                    ptr, length = base, size
                    break
            regions[ptr] = max(regions.get(ptr, 0), length)
        super()._register_transfer_buffers(list(regions), list(regions.values()))

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        config = self.kv_cache_config
        transfer_group_ids = set(config.transfer_group_ids)
        if config.hisparse_shared_host_pool and self.tp_rank != 0:
            # TP rank 0 imports the shared Host allocation for all local ranks.
            transfer_group_ids.difference_update(config.host_group_ids)
        excluded_layers = {
            name
            for group_id, group in enumerate(config.kv_cache_groups)
            if group_id not in transfer_group_ids
            for name in group.layer_names
        }
        caches = {name: cache for name, cache in kv_caches.items() if name not in excluded_layers}
        if self.kv_transfer_config.is_kv_consumer:
            self._prepare_destination_caches(caches, transfer_group_ids)

        # Keep group IDs and allocation geometry intact while narrowing the
        # layer list seen by the ordinary Mooncake registration flow.
        tensors = []
        for tensor in config.kv_cache_tensors:
            layers = [name for name in get_kv_cache_tensor_layers(tensor) if name not in excluded_layers]
            if not layers:
                continue
            logical_blocks = config.num_blocks_of(tensor)
            for name in layers:
                for cache in as_kv_cache_tensors(caches.get(name)):
                    if cache.shape[0] % logical_blocks:
                        raise ValueError(
                            f"KV cache layer {name!r} has {cache.shape[0]} physical blocks "
                            f"for {logical_blocks} logical blocks."
                        )
            tensors.append(replace(tensor, layers=layers))

        self.kv_cache_config = replace(config, kv_cache_tensors=tensors)
        try:
            super().register_kv_caches(caches)
        finally:
            self.kv_cache_config = config

    def _prepare_destination_caches(
        self, caches: dict[str, torch.Tensor | list[torch.Tensor]], transfer_group_ids: set[int]
    ) -> None:
        config = self.kv_cache_config
        context = self.vllm_config.compilation_config.static_forward_context
        host_group_ids = transfer_group_ids.intersection(config.host_group_ids)
        source_parts = [
            cache
            for group_id in host_group_ids
            for name in config.kv_cache_groups[group_id].layer_names
            for cache in as_kv_cache_tensors(caches[name])
        ]
        if host_group_ids and (not source_parts or any(cache.device.type != "cpu" for cache in source_parts)):
            raise ValueError("HiSparse PD Source must consist of Host tensors")
        self._host_pool_regions = {
            cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes() for cache in source_parts
        }
        for group_id in transfer_group_ids:
            group = config.kv_cache_groups[group_id]
            if group.role == "hisparse_indexer":
                for name in group.layer_names:
                    stride = getattr(context[name], "hisparse_block_stride", 1)
                    if stride > 1:
                        caches[name] = [cache[::stride] for cache in as_kv_cache_tensors(caches[name])]

    def _set_host_handshake_layout(self) -> None:
        metadata = self.xfer_handshake_metadata
        assert isinstance(metadata, MooncakeTransferMetadata)
        config = self.kv_cache_config
        host_groups = set(config.host_group_ids)
        host_blocks = config.hisparse_host_num_blocks
        assert host_blocks is not None
        scales = list(metadata.block_size_scales)
        for index, (group_id, name) in enumerate(zip(metadata.group_indices, metadata.layer_names, strict=True)):
            if group_id in host_groups:
                parts = as_kv_cache_tensors(self.kv_caches[name])
                scales[index] = [cache.shape[0] // host_blocks for cache in parts[: len(scales[index])]]
        host_layers = tuple(sorted(name for i in host_groups for name in config.kv_cache_groups[i].layer_names))
        self.xfer_handshake_metadata = replace(
            metadata,
            block_size_scales=scales,
            hisparse_host_layers=host_layers,
            hisparse_shared_host=config.hisparse_shared_host_pool,
        )


# 【阅读提示】把 HiSparse 的接收线程替换为 _HiSparsePullThread，并在启动前调用
# _set_host_handshake_layout 改写 handshake 元数据：Host 组的 block_size_scales
# 按 host_blocks 重算，并附加 hisparse_host_layers / hisparse_shared_host，
# 让 P 侧知道哪些层要写进 Host Source。
class _HiSparsePDWorker(_HiSparseDestinationCaches, _MemFabricPullWorker):
    receiving_thread_cls = _HiSparsePullThread

    def _create_recving_thread(self, ready_event: threading.Event) -> MooncakePullRecvingThread:
        self._set_host_handshake_layout()
        return super()._create_recving_thread(ready_event)


# 【阅读提示】P 侧 MemFabric Push：在 V2 Push worker 的逐层写基础上，为 Host 层
# 与 Indexer 层生成不同地址——Host 层按 token-major 行写入（_host_write_addresses），
# Indexer 层按 K/scale 两个 plane 写入（_indexer_write_addresses）。要求 D 只有
# 单个 PP/PCP stage 且 DCP=1。
class _MemFabricPushWorker(_MemFabricTransport, MooncakePushConnectorWorker):
    """Send restored and newly computed P pages while AscendStore holds the layer slot."""

    def _get_remote_metadata(self, params: dict[str, Any]) -> MooncakeTransferMetadataGroups:
        remote = super()._get_remote_metadata(params)
        if any(pp.hisparse_host_layers for pp in remote.metadata_by_pp_rank.values()):
            if self.dcp_size != 1 or remote.dcp_size != 1 or remote.pp_size != 1 or remote.pcp_size != 1:
                raise ValueError("Layerwise HiSparse Push requires DCP=1 and a single D PP/PCP stage")
            # The base Push worker selects an owning P replica for each D cache
            # and resolves its destination by global layer name. A P pipeline
            # stage contributes only the transfer layers registered on that stage.
            layers = set(remote.metadata_by_pp_rank[0].layer_names)
            local_layers = set(self._layer_indices)
            if not local_layers.issubset(layers) or (self.pp_size == 1 and layers != local_layers):
                raise ValueError("P and D layerwise HiSparse transfer layers differ")
        return remote

    def _build_attention_transfer_arrays(
        self,
        batch: LayerTransferBatch,
        local_index: int,
        remote_index: int,
        pp: MooncakePPTransferMetadata,
        worker: MooncakeTPTransferMetadata,
        spec: AttentionSpec,
    ) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
        host_layer = batch.layer_name in pp.hisparse_host_layers
        if not pp.hisparse_host_layers or (not host_layer and not isinstance(spec, AscendSFAIndexerCacheSpec)):
            return super()._build_attention_transfer_arrays(batch, local_index, remote_index, pp, worker, spec)

        local = self.transfer_metadata
        remote_bases = worker.kv_caches_base_addr[remote_index]
        tokens = local.layer_block_sizes[local_index] // local.block_size_scales[local_index][0]
        if isinstance(spec, AscendSFAIndexerCacheSpec) and not host_layer:
            src, dst, sizes = self._indexer_write_addresses(
                batch.requests, tokens, spec, local_index, pp, remote_index, remote_bases
            )
        else:
            local_bases = local.kv_caches_base_addr[local_index]
            if len(local_bases) not in (1, 2) or len(remote_bases) != 1:
                raise ValueError("HiSparse Push requires one Host Source and one or two P components")
            row_bytes, components = _mla_components(
                tokens,
                local_bases,
                local,
                local_index,
                pp.block_lens[remote_index][0],
                spec,
                self.vllm_config.model_config,
            )
            src, dst, sizes = self._host_write_addresses(
                batch.requests, tokens, components, row_bytes, remote_bases[0], pp.block_strides[remote_index][0]
            )
        return np.asarray(src, dtype=np.uint64), np.asarray(dst, dtype=np.uint64), np.asarray(sizes, dtype=np.uint64)

    @staticmethod
    def _host_write_addresses(
        requests: Sequence[LayerTransferRequest],
        tokens: int,
        components: Sequence[tuple[int, int, int, int]],
        row_bytes: int,
        host_base: int,
        host_stride: int,
    ) -> WriteAddresses:
        """Write only the valid part of each page directly into token-major Host Source."""
        addresses: WriteAddresses = ([], [], [])
        sources, destinations, lengths = addresses
        for req in requests:
            if len(components) == 1:
                base, stride, _, _ = components[0]
                _append_page_writes(req, tokens, (base, stride), (host_base, host_stride), (row_bytes,), addresses)
                continue
            for local_id, remote_id, start, stop in _push_pages(req, tokens):
                host_page = host_base + remote_id * host_stride
                for base, stride, width, offset in components:
                    source_page = base + local_id * stride
                    for row in range(start, stop):
                        sources.append(source_page + row * width)
                        destinations.append(host_page + row * row_bytes + offset)
                        lengths.append(width)
        return addresses

    def _indexer_write_addresses(
        self,
        requests: Sequence[LayerTransferRequest],
        tokens: int,
        spec: AscendSFAIndexerCacheSpec,
        local_index: int,
        pp: MooncakePPTransferMetadata,
        remote_index: int,
        remote_bases: Sequence[int],
    ) -> WriteAddresses:
        widths = [spec.num_kv_heads * spec.head_size * spec.dtype.itemsize]
        if spec.scale_dim:
            widths.append(spec.num_kv_heads * spec.scale_dim * spec.scale_dtype.itemsize)
        sizes = [tokens * width for width in widths]

        def planes(
            metadata: MooncakeTransferMetadata | MooncakePPTransferMetadata, index: int, pointers: Sequence[int]
        ) -> list[tuple[int, int]]:
            regions = list(zip(pointers, metadata.block_strides[index], strict=True))
            if metadata.block_lens[index] == sizes and len(regions) == len(sizes):
                return regions
            if len(regions) == 1 and metadata.block_lens[index] == [sum(sizes)] and len(sizes) == 2:
                base, stride = regions[0]
                return [(base, stride), (base + sizes[0], stride)]
            raise ValueError("HiSparse Push Indexer component sizes differ from the cache spec")

        local = self.transfer_metadata
        local_bases = local.kv_caches_base_addr[local_index]
        sources = planes(local, local_index, local_bases)
        destinations = planes(pp, remote_index, remote_bases)
        if len(local_bases) == len(remote_bases) == 1:
            transfers = [(sources[0], destinations[0], widths)]
        else:
            transfers = [(s, d, [w]) for s, d, w in zip(sources, destinations, widths, strict=True)]
        addresses: WriteAddresses = ([], [], [])
        for req in requests:
            for source, destination, row_widths in transfers:
                _append_page_writes(req, tokens, source, destination, row_widths, addresses)
        return addresses


def _push_pages(req: LayerTransferRequest, tokens: int) -> Iterator[tuple[int, int, int, int]]:
    page_start = req.start_token // tokens * tokens
    for local_id, remote_id in zip(req.local_block_ids, req.remote_block_ids, strict=True):
        yield local_id, remote_id, max(0, req.start_token - page_start), min(tokens, req.end_token - page_start)
        page_start += tokens


def _full_push_ranges(
    local_ids: Sequence[int],
    remote_ids: Sequence[int],
    source: tuple[int, int],
    destination: tuple[int, int],
    page_bytes: int,
) -> WriteAddresses:
    """Vectorize whole-page descriptors, including descending physical allocations."""
    src_base, src_stride = source
    dst_base, dst_stride = destination
    if src_stride == dst_stride == page_bytes:
        local, remote, counts = _contiguous_page_ranges(local_ids, remote_ids)
        sizes = counts * page_bytes
    else:
        local = np.fromiter(local_ids, dtype=np.uint64)
        remote = np.fromiter(remote_ids, dtype=np.uint64)
        sizes = np.full(len(local), page_bytes, dtype=np.int64)
    sources = np.uint64(src_base) + local * np.uint64(src_stride)
    destinations = np.uint64(dst_base) + remote * np.uint64(dst_stride)
    return sources.tolist(), destinations.tolist(), sizes.tolist()


def _append_page_writes(
    req: LayerTransferRequest,
    tokens: int,
    source: tuple[int, int],
    destination: tuple[int, int],
    widths: Sequence[int],
    addresses: WriteAddresses,
) -> None:
    """Join valid bytes within one request and one registered region on each peer."""
    sources, destinations, lengths = addresses
    first = len(lengths)

    def append(src: int, dst: int, size: int) -> None:
        if len(lengths) > first and sources[-1] + lengths[-1] == src and destinations[-1] + lengths[-1] == dst:
            lengths[-1] += size
        elif len(lengths) > first and src + size == sources[-1] and dst + size == destinations[-1]:
            sources[-1], destinations[-1] = src, dst
            lengths[-1] += size
        else:
            sources.append(src)
            destinations.append(dst)
            lengths.append(size)

    def append_page(index: int, start: int, stop: int) -> None:
        src = source[0] + req.local_block_ids[index] * source[1]
        dst = destination[0] + req.remote_block_ids[index] * destination[1]
        # One packed Indexer slot is [all keys][all scales]. Clip each plane
        # separately on a partial page and send the whole slot on a full page.
        for width in (sum(widths),) if (start, stop) == (0, tokens) else widths:
            append(src + start * width, dst + start * width, (stop - start) * width)
            src += tokens * width
            dst += tokens * width

    count = len(req.local_block_ids)
    if count != len(req.remote_block_ids):
        raise ValueError("HiSparse Push requires matching local and remote block counts")
    if not count:
        return
    head = req.start_token % tokens
    tail = (req.end_token - 1) % tokens + 1
    if count == 1:
        append_page(0, head, tail)
        return
    if head:
        append_page(0, head, tokens)
    full = slice(int(head > 0), count - int(tail < tokens))
    if full.stop - full.start == 1:
        append_page(full.start, 0, tokens)
    elif full.stop > full.start:
        src, dst, size = _full_push_ranges(
            req.local_block_ids[full], req.remote_block_ids[full], source, destination, tokens * sum(widths)
        )
        append(src[0], dst[0], size[0])
        sources.extend(src[1:])
        destinations.extend(dst[1:])
        lengths.extend(size[1:])
    if tail < tokens:
        append_page(-1, 0, tail)


# 【阅读提示】P 侧 HiSparse Push 的最终形态：先校验配置，再复用
# _HiSparseDestinationCaches.register_kv_caches 只发布 Host 池 owner 与各 rank 的
# NPU Indexer，最后改写 handshake 元数据，把 Host 层列表同步给 D。
class _HiSparsePushWorker(_HiSparseDestinationCaches, _MemFabricPushWorker):
    """Publish only the D Host Source owner and each rank's NPU Indexer."""

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        validate_hisparse_pd_config(self.kv_transfer_config, self.kv_cache_config)
        super().register_kv_caches(kv_caches)
        self._set_host_handshake_layout()


# 【阅读提示】配置闸门：D 侧必须恰好有 Host Source + hisparse_indexer 两个可传输
# group；P 侧必须是普通 Prefill KV（不能带 hisparse_host_num_blocks）。不满足会
# 直接抛 ValueError，避免运行到一半才出现地址错误。
def validate_hisparse_pd_config(transfer, kv_cache_config: KVCacheConfig) -> None:
    """Validate the ordinary P -> HiSparse D layout before creating the Worker."""
    if transfer.is_kv_consumer:
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("Mooncake memfabric consumer requires HiSparse Host Source")
        transferable = [group for group in kv_cache_config.kv_cache_groups if group.enable_kv_transfer]
        if len(transferable) != 2 or not transferable[0].host_resident or transferable[1].role != "hisparse_indexer":
            raise ValueError("Mooncake memfabric requires Host Source and NPU Indexer transfer groups")
    elif kv_cache_config.hisparse_host_num_blocks is not None:
        raise ValueError("Mooncake memfabric producer must use ordinary Prefill KV")


# 【阅读提示】AscendMultiConnector 的接入点：只在 use_hisparse + MemFabric 时，
# 把 V2 MooncakePullConnector 的 worker 换成 _HiSparsePDWorker；scheduler 仍复用
# V2 Pull 的实现，因为 HiSparse 差异主要在数据面（Host/Indexer 地址与注册）。
class _HiSparseMooncakePullConnector(MooncakePullConnector):
    """Use the HiSparse Worker for MemFabric Pull."""

    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> _HiSparsePDWorker:
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        validate_hisparse_pd_config(transfer, kv_cache_config)
        return _HiSparsePDWorker(vllm_config, str(self.engine_id), kv_cache_config)
