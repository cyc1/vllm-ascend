# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side handler for Ascend PreemptOffloadConnector."""

# =============================================================================
# 【源码阅读导读】抢占式 Offload 的 Worker 侧执行器（阻塞 D2H + 异步 H2D）
#
# 文件职责：
#   在模型执行进程内持有 GPU KV 视图与一份 pinned CPU 副本，按调度器下发的
#   PreemptOffloadMetadata 执行两类拷贝：
#     - store（D2H，阻塞）：抢占瞬间把块写回 CPU，必须在 GPU 块被复用/覆盖之前完成；
#     - load （H2D，异步）：请求恢复时把 CPU 块回填 GPU，由 load_stream 承载，
#       forward 流在需要时 wait_stream 等待。
#   同时处理 Mamba Conv 状态的“偏移修正”拷贝，并把完成的 store 事件上报给调度器。
#
# 在整体链路中的位置：
#   bind_connector_metadata -> handle_preemptions(D2H, sync) ->
#   start_load_kv(H2D, 提交) -> wait_for_layer_load(让 forward 流等待) ->
#   get_finished(轮询 load 事件) / build_connector_worker_meta(上报 store 完成)
#   与 manager.py 的块编号、group 语义一一对应。
#
# 阅读顺序 / 关键类：
#   1. register_kv_caches        —— 去重 GPU 视图、推导块大小系数、分配 pinned CPU 张量
#   2. handle_preemptions        —— 阻塞式 D2H，位于 _update_states 之前
#   3. start_load_kv / wait_for_layer_load —— 异步 H2D 的提交与同步点
#   4. _submit_transfer          —— 两种方向共用的拷贝实现（逐块 copy_，non_blocking）
#   5. _copy_mamba_conv_loads    —— Conv 滑窗按 accepted-token 偏移单独回填
#   6. get_finished / build_connector_worker_meta —— 完成上报
#
# 关键概念：
#   - block_size_scale：一个逻辑 KV 块对应几行物理张量（kernel block 粒度差异）；
#   - load_stream / store_stream：两条独立 NPU 流，store 同步、load 异步；
#   - _load_hwm：已完成 load 事件的最高水位，get_finished 按水位批量确认；
#   - MambaConvCacheBinding：Conv 状态张量的 shape/dtype 绑定，用于 view 还原。
#
# 注意：
#   - handle_preemptions 里先 torch.npu.synchronize() 再拷，确保此前所有流上的写已完成；
#   - Mamba 只回填前 conv_width - num_spec_tokens 行，投机槽位必须保留原值；
#   - 相同 data_ptr 的层共享同一份 CPU 副本，避免同一存储被重复登记。
# =============================================================================

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    MambaSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.metadata import (
    MambaConvLoadMeta,
    PreemptOffloadMetadata,
    PreemptOffloadWorkerMetadata,
)
from vllm_ascend.utils import get_kv_cache_tensor_layers

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


# 【类】MambaConvCacheBinding：一个需要恢复期修正的物理 Conv 状态张量的绑定信息。
# 注册时记录 shape/dtype，恢复时据此把扁平化的 CPU/GPU 张量还原成 Conv 状态视图。
@dataclass(frozen=True)
class MambaConvCacheBinding:
    """One physical Conv-state tensor requiring resume-time correction."""

    # state_shape 是单块 Conv 状态的二维形状（滑窗行数 x 每行宽度）。
    # state_dtype 是原始 dtype，view 还原时必须与原张量一致。
    state_shape: tuple[int, int]
    state_dtype: torch.dtype


# 【类】PreemptOffloadWorker：worker 进程内的搬运执行器，持有 GPU 视图与 pinned CPU 副本。
# 上游按“绑定 metadata -> handle_preemptions -> start_load_kv -> wait_for_layer_load”
# 的顺序驱动；本类不参与调度决策，块号与语义完全由 manager 决定。
class PreemptOffloadWorker:
    """Worker-side handler for recompute CPU/NPU KV cache transfers."""

    # num_gpu_blocks 是逻辑 KV 块总数，用于把物理行数换算成每块的放大系数。
    # block_size_scale 记录每个唯一张量“一个逻辑块对应几行”，拷贝时按它切片。
    num_gpu_blocks: int
    block_size_scale: dict[str, int]

    # 仅保存配置与容量口径；张量视图、pinned CPU 池和 NPU 流要等注册 KV 时才创建。
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig | None",
        cpu_capacity_bytes: int | None,
        offload_host_memory_ratio: float = 1,
    ):
        # 基础配置：vllm_config/kv_cache_config 保存上游配置；CPU 容量与倍率用于
        # 推导 num_cpu_blocks，num_spec_tokens 决定 Conv 尾部保留几个投机工作槽位不复写。
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.cpu_capacity_bytes = cpu_capacity_bytes
        self.offload_host_memory_ratio = offload_host_memory_ratio
        self.num_spec_tokens = (
            vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        )

        # 注册后填充：device 取张量所在设备；gpu_kv_caches 是按 data_ptr 去重后的视图，
        # cpu_kv_caches 是与之同名的 pinned CPU 副本，num_cpu_blocks 由容量算出。
        self.gpu_kv_caches: dict[str, torch.Tensor] | None = None
        self.cpu_kv_caches: dict[str, torch.Tensor] | None = None
        self.device: torch.device | None = None
        self.num_cpu_blocks: int = 0
        # 需要恢复期修正的 Mamba Conv 张量：cache 名 -> (shape, dtype)。
        self.mamba_conv_cache_bindings: dict[str, MambaConvCacheBinding] = {}

        # 两条独立 NPU 流：store 走同步语义，load 走异步语义。
        self.load_stream: torch.npu.Stream | None = None
        self.store_stream: torch.npu.Stream | None = None

        # 异步 load 的完成事件队列（按提交顺序），_load_hwm 为已确认的最高事件号。
        self._load_events: list[tuple[int, torch.npu.Event]] = []
        self._load_hwm: int = -1

        # 本步 metadata，以及三类事件集合：
        # pending 待确认、submitted_load 已提交（去重）、submitted_store 已提交（去重）。
        self._connector_metadata: PreemptOffloadMetadata | None = None
        self._pending_load_event_indices: set[int] = set()
        self._submitted_load_event_indices: set[int] = set()
        self._submitted_store_event_indices: set[int] = set()
        # 待上报给调度器的 store 完成计数（事件号 -> 1），上报后清空。
        self._completed_store_events: dict[int, int] = {}
        # 本步 forward 流是否已经等待过 load 流，避免重复 wait_stream。
        self._load_stream_waited = False

    # 注册 worker 实际持有的 KV 张量：按存储指针去重、推导块放大系数，
    # 再按与调度器一致的容量公式分配 pinned CPU 池和 NPU 流。
    def register_kv_caches(
        self,
        kv_caches: dict[
            str,
            torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
        ],
    ) -> None:
        """Register KV caches and initialize CPU/NPU transfer resources."""
        if not kv_caches:
            logger.warning("No KV caches to offload.")
            return

        # 取任一张量确定设备；tuple/list 形态（多层共用）取第一个元素。
        any_tensor = next(iter(kv_caches.values()))
        if isinstance(any_tensor, (tuple, list)):
            any_tensor = any_tensor[0]
        self.device = any_tensor.device

        assert self.kv_cache_config is not None
        self.num_gpu_blocks = self.kv_cache_config.num_blocks
        self.block_size_scale = {}

        # 用与调度器相同的口径（只统计带 layer 的张量）估算 CPU 块数，确保块号对齐。
        scheduler_gpu_kv_cache_tensors = []
        for t in self.kv_cache_config.kv_cache_tensors:
            if get_kv_cache_tensor_layers(t):
                scheduler_gpu_kv_cache_tensors.append(t)
        scheduler_gpu_total_bytes = sum(t.size for t in scheduler_gpu_kv_cache_tensors)
        if self.cpu_capacity_bytes is None:
            scheduler_num_cpu_blocks = max(1, int(self.offload_host_memory_ratio * self.num_gpu_blocks))
        else:
            scheduler_num_cpu_blocks = max(
                1,
                self.num_gpu_blocks * self.cpu_capacity_bytes // scheduler_gpu_total_bytes,
            )

        # 收集每个 group 的布局并识别 Mamba 层，后者需要额外的状态语义处理。
        mamba_layers: dict[str, MambaSpec] = {}
        for group in self.kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                layer_spec = get_group_layout(group)
                if isinstance(layer_spec, UniformTypeKVCacheSpecs):
                    layer_spec = layer_spec.kv_cache_specs[layer_name]
                if isinstance(layer_spec, MambaSpec):
                    mamba_layers[layer_name] = layer_spec

        # 以下遍历全部层张量：用 data_ptr 去重共享存储，避免同一份 CPU 副本被登记多次。
        unique_gpu_caches: dict[str, torch.Tensor] = {}
        cache_name_by_ptr: dict[int, str] = {}
        mamba_cache_name_by_view: dict[tuple[int, torch.Size, tuple[int, ...], torch.dtype, bool], str] = {}
        cache_name_max_size: dict[int, int] = {}
        for layer_name, layer_tensor in kv_caches.items():
            states = list(enumerate(layer_tensor)) if isinstance(layer_tensor, (tuple, list)) else [(0, layer_tensor)]
            for state_idx, single_tensor in states:
                logical_name = f"{layer_name}.{state_idx}" if isinstance(layer_tensor, (tuple, list)) else layer_name
                if single_tensor.numel() == 0:
                    continue
                mamba_spec = mamba_layers.get(layer_name)
                ptr = single_tensor.data_ptr()
                layer_tensor_scale = single_tensor.shape[0] // self.num_gpu_blocks
                # 一行物理张量就是一个 kernel block，scale 表示一个逻辑块包含多少行。
                # One tensor row is a kernel block; scale counts rows per logical block.
                layer_tensor_size = single_tensor.element_size() * single_tensor[0].numel() * layer_tensor_scale
                if mamba_spec is not None:
                    # Mamba 状态按 view 去重：Conv 与 recurrent 状态必须分离，
                    # 也不能与 attention 层共享的视图合并。
                    # Deduplicate identical Mamba states without merging them
                    # with attention views or mixing Conv and recurrent states.
                    view_key = (
                        ptr,
                        single_tensor.shape,
                        single_tensor.stride(),
                        single_tensor.dtype,
                        self._is_conv_state(mamba_spec, state_idx),
                    )
                    cache_name = mamba_cache_name_by_view.get(view_key)
                    if cache_name is None:
                        cache_name = logical_name
                        mamba_cache_name_by_view[view_key] = cache_name
                        unique_gpu_caches[cache_name] = single_tensor.view(single_tensor.shape[0], -1)
                        self.block_size_scale[cache_name] = layer_tensor_scale
                else:
                    cache_name = cache_name_by_ptr.get(ptr)
                    if cache_name is None:
                        cache_name = logical_name
                        cache_name_by_ptr[ptr] = cache_name
                    if ptr not in cache_name_max_size or layer_tensor_size > cache_name_max_size[ptr]:
                        unique_gpu_caches[cache_name] = single_tensor.view(single_tensor.shape[0], -1)
                        self.block_size_scale[cache_name] = layer_tensor_scale
                        cache_name_max_size[ptr] = layer_tensor_size

                # 只有 Conv 状态需要记录 shape/dtype 供恢复修正；recurrent 状态跳过。
                if mamba_spec is None or not self._is_conv_state(mamba_spec, state_idx):
                    continue

                state_shape = tuple(single_tensor.shape[1:])
                expected_shape = tuple(mamba_spec.shapes[state_idx])
                if len(state_shape) != 2 or state_shape != expected_shape:
                    raise RuntimeError(
                        "Unexpected Ascend Mamba Conv cache shape: "
                        f"layer={layer_name}, actual={state_shape}, "
                        f"expected={expected_shape}."
                    )
                if self.block_size_scale[cache_name] != 1:
                    raise RuntimeError(
                        "Mamba Conv cache must have one physical row per cache block: "
                        f"tensor={cache_name}, scale={self.block_size_scale[cache_name]}."
                    )

                binding = MambaConvCacheBinding(
                    state_shape=(state_shape[0], state_shape[1]),
                    state_dtype=single_tensor.dtype,
                )
                existing = self.mamba_conv_cache_bindings.get(cache_name)
                if existing is None:
                    self.mamba_conv_cache_bindings[cache_name] = binding
                elif existing != binding:
                    raise RuntimeError(
                        "Aliased Mamba Conv views must have identical shape and dtype: "
                        f"tensor={cache_name}, first={existing}, alias={binding}."
                    )

        # 按去重后的唯一张量重算每块字节数，得到 worker 实际可分配的 CPU 块数。
        per_tensor_bytes_per_block = [tensor.shape[-1] * tensor.element_size() for tensor in unique_gpu_caches.values()]
        total_bytes_per_block = sum(per_tensor_bytes_per_block)
        if self.cpu_capacity_bytes is None:
            self.num_cpu_blocks = scheduler_num_cpu_blocks
        else:
            self.num_cpu_blocks = max(1, self.cpu_capacity_bytes // total_bytes_per_block)
        # 块数以调度器为准：不一致时告警并强制对齐，否则块号会整体错位。
        if self.num_cpu_blocks != scheduler_num_cpu_blocks:
            self.num_cpu_blocks = scheduler_num_cpu_blocks
            logger.warning(
                "PreemptOffloadScheduler has different num_blocks: %d,"
                "worker-side num_block is set to %d to align with scheduler.",
                scheduler_num_cpu_blocks,
                scheduler_num_cpu_blocks,
            )

        # 按最终块数分配 pinned CPU 张量（形状 = 块数 x scale x 其余维度），并创建两条 NPU 流。
        self.gpu_kv_caches = unique_gpu_caches
        self.cpu_kv_caches = {}
        for name, gpu_tensor in unique_gpu_caches.items():
            tensor_block_size_scale = self.block_size_scale[name]
            cpu_shape = (self.num_cpu_blocks * tensor_block_size_scale,) + gpu_tensor.shape[1:]
            self.cpu_kv_caches[name] = torch.zeros(
                cpu_shape,
                dtype=gpu_tensor.dtype,
                pin_memory=True,
                device="cpu",
            )

        self.load_stream = torch.npu.Stream()
        self.store_stream = torch.npu.Stream()

        logger.info(
            "PreemptOffloadWorker scaffold registered %d unique KV tensors "
            "(%d Mamba Conv tensors), allocating %d CPU blocks (%.2f GB).",
            len(unique_gpu_caches),
            len(self.mamba_conv_cache_bindings),
            self.num_cpu_blocks,
            (self.num_cpu_blocks * total_bytes_per_block) / (1024**3),
        )

    # 判断某个 Mamba state 槽位是否为 Conv（短卷积）状态；不同后端的槽位约定不同。
    @staticmethod
    def _is_conv_state(spec: MambaSpec, state_idx: int) -> bool:
        # 纯线性注意力没有 Conv 状态；SHORT_CONV 后端则只有 Conv 状态。
        if spec.mamba_type == MambaAttentionBackendEnum.LINEAR:
            return False
        if spec.mamba_type == MambaAttentionBackendEnum.SHORT_CONV:
            return True
        # Mamba1/Mamba2/GDN 约定第 0 个槽位是 Conv 状态，其余为 recurrent 状态。
        if spec.mamba_type in (
            MambaAttentionBackendEnum.MAMBA1,
            MambaAttentionBackendEnum.MAMBA2,
            MambaAttentionBackendEnum.GDN_ATTN,
        ):
            return state_idx == 0
        # 未知后端无法安全推断语义，直接报错而不是猜测。
        raise ValueError(f"Preempt offload cannot determine Mamba state semantics for backend {spec.mamba_type}.")

    # 绑定本步 metadata，把 load 事件加入 pending，并清除上一步的“已等待”标记。
    def bind_connector_metadata(self, metadata: PreemptOffloadMetadata) -> None:
        self._connector_metadata = metadata
        self._load_stream_waited = False
        # 只有非负事件号才对应真实 load 任务，需要等待其完成。
        if metadata.preempt_load_event >= 0:
            self._pending_load_event_indices.add(metadata.preempt_load_event)

    # 清空 metadata；若 store 事件尚未真正提交，撤销其去重登记以便后续重试。
    def clear_connector_metadata(self) -> None:
        """Clear metadata after the model runner finishes the current step."""
        if self._connector_metadata is not None:
            self._submitted_store_event_indices.discard(self._connector_metadata.preempt_store_event)
        self._connector_metadata = None

    def handle_preemptions(
        self,
        kv_connector_metadata: PreemptOffloadMetadata,
    ) -> None:
        """Save preempted blocks before input preparation can overwrite them."""
        # 【阅读提示】阻塞 D2H 的关键路径：
        # 1) need_flush 时先同步所有在途事件（抢占发生时新请求要等旧拷贝落地）；
        # 2) 同一 store_event 只提交一次（_submitted_store_event_indices 去重）；
        # 3) sync=True 让本次拷贝在函数返回前完成——因为调度器可能在本步立刻复用
        #    这些 GPU 块号，晚一步就会被新 KV 覆盖，数据永久丢失。
        if kv_connector_metadata.need_flush:
            self._flush_and_sync_all()

        store_event = kv_connector_metadata.preempt_store_event
        if store_event in self._submitted_store_event_indices:
            return

        # 调度器可能在同一调度步立刻复用这些 GPU 块号，因此阻塞 D2H 必须早于
        # _update_states() 的置零处理，也早于 model forward 写入新 KV。
        # The scheduler may immediately reuse preempted block IDs in this same
        # step. This blocking D2H must therefore run before _update_states()
        # processes new_block_ids_to_zero and before model forward writes KV.
        self._submit_transfer(
            kv_connector_metadata.preempt_store_gpu_blocks,
            kv_connector_metadata.preempt_store_cpu_blocks,
            store_event,
            is_store=True,
            sync=True,
        )
        if store_event >= 0:
            self._submitted_store_event_indices.add(store_event)

    def start_load_kv(self) -> None:
        """Submit pre-forward recompute H2D transfers."""
        # 【阅读提示】H2D 提交：CPU -> GPU 的块对来自 metadata，Mamba Conv 修正信息
        # 一并传入。sync=True 表示这一步拷贝本身同步完成，forward 流随后由
        # wait_for_layer_load 再等待 load_stream（为将来异步化留出接口）。
        metadata = self._connector_metadata
        if metadata is None:
            return

        self._submit_transfer(
            metadata.preempt_load_cpu_blocks,
            metadata.preempt_load_gpu_blocks,
            metadata.preempt_load_event,
            is_store=False,
            sync=True,
            mamba_conv_loads=metadata.preempt_load_mamba_conv,
        )

    # 让当前 forward 流等待 load 流；每步只等一次，无 load 任务时直接返回。
    def wait_for_layer_load(self) -> None:
        """Make the current forward stream wait for the recompute H2D copy."""
        if self._load_stream_waited or self.load_stream is None:
            return
        metadata = self._connector_metadata
        if metadata is None or metadata.preempt_load_event < 0:
            return
        # wait_stream 只建立流间依赖（不阻塞 CPU），真正的同步由 NPU 在执行时完成。
        torch.npu.current_stream().wait_stream(self.load_stream)
        self._load_stream_waited = True

    # 同步所有在途 load 事件并清空队列；need_flush 时调用，避免新旧拷贝交错。
    def _flush_and_sync_all(self) -> None:
        """Synchronize all in-flight transfer events."""
        for event_idx, event in self._load_events:
            # 逐个等待落地，并把完成水位推进到该事件号。
            event.synchronize()
            self._load_hwm = event_idx
        # 队列与“已提交”集合都清空，后续同名事件可以重新提交。
        self._load_events.clear()
        self._submitted_load_event_indices.clear()

    # 按提交顺序收割已完成的 load 事件，返回最高完成事件号（水位）。
    def _poll_load_events(self) -> int:
        """Return the highest completed H2D event index."""
        events = self._load_events
        hwm = self._load_hwm

        while events:
            event_idx, event = events[0]
            # 队列头部未完成就停：同一流上的事件按顺序完成，后面的不会先好。
            if not event.query():
                break
            hwm = event_idx
            events.pop(0)

        self._load_hwm = hwm
        return hwm

    def _submit_transfer(
        self,
        src_block_ids: list[int],
        dst_block_ids: list[int],
        event_idx: int,
        is_store: bool,
        sync: bool = False,
        mamba_conv_loads: list[MambaConvLoadMeta] | None = None,
    ) -> None:
        """Submit a CPU<->NPU block copy and record a completion event."""
        # 【阅读提示】store 与 load 共用实现，差异只在 stream 选择与完成登记方式：
        #   - event_idx < 0 直接跳过；load 事件已提交过则幂等返回；
        #   - 空块列表但有 Mamba Conv 修正时仍要走流（只做 conv 修正）；
        #   - 每个块对 × 每个唯一 KV 张量逐次 copy_（non_blocking=True）；
        #   - 在目标流上 record event：sync=True 立刻 synchronize 并计入完成，
        #     否则 append 到 _load_events 交由 get_finished 水位轮询。
        if event_idx < 0:
            return
        if not is_store and event_idx in self._submitted_load_event_indices:
            return
        if not is_store:
            self._submitted_load_event_indices.add(event_idx)

        if not src_block_ids and not mamba_conv_loads:
            if is_store:
                self._completed_store_events[event_idx] = 1
            else:
                self._load_hwm = max(self._load_hwm, event_idx)
            return

        assert len(src_block_ids) == len(dst_block_ids)
        assert self.gpu_kv_caches is not None
        assert self.cpu_kv_caches is not None

        stream = self.store_stream if is_store else self.load_stream
        assert stream is not None
        # 进入拷贝前做一次设备级同步，确保此前所有流上的 KV 写入都已可见。
        torch.npu.synchronize()

        with torch.npu.stream(stream):
            for src_block_id, dst_block_id in zip(src_block_ids, dst_block_ids):
                for name, gpu_tensor in self.gpu_kv_caches.items():
                    cpu_tensor = self.cpu_kv_caches[name]
                    tensor_block_size_scale = self.block_size_scale[name]
                    if is_store:
                        # 后续优化：用 NPU 专用拷贝 kernel 替换 torch 的 D2H copy。
                        # TODO: Replace this D2H torch copy with the NPU copy
                        # backend dedicated kernel.
                        if tensor_block_size_scale > 1:
                            cpu_tensor[
                                dst_block_id * tensor_block_size_scale : (dst_block_id + 1) * tensor_block_size_scale
                            ].copy_(
                                gpu_tensor[
                                    src_block_id * tensor_block_size_scale : (src_block_id + 1)
                                    * tensor_block_size_scale
                                ],
                                non_blocking=True,
                            )
                        else:
                            cpu_tensor[dst_block_id].copy_(
                                gpu_tensor[src_block_id],
                                non_blocking=True,
                            )
                    else:
                        # 后续优化：用 NPU 专用拷贝 kernel 替换 torch 的 H2D copy。
                        # TODO: Replace this H2D torch copy with the NPU copy
                        # backend dedicated kernel.
                        if tensor_block_size_scale > 1:
                            gpu_tensor[
                                dst_block_id * tensor_block_size_scale : (dst_block_id + 1) * tensor_block_size_scale
                            ].copy_(
                                cpu_tensor[
                                    src_block_id * tensor_block_size_scale : (src_block_id + 1)
                                    * tensor_block_size_scale
                                ],
                                non_blocking=True,
                            )
                        else:
                            gpu_tensor[dst_block_id].copy_(
                                cpu_tensor[src_block_id],
                                non_blocking=True,
                            )
            if not is_store:
                self._copy_mamba_conv_loads(mamba_conv_loads or [])
            event = torch.npu.Event()
            event.record(stream)

        if sync:
            event.synchronize()
            if is_store:
                self._completed_store_events[event_idx] = 1
            else:
                self._load_hwm = max(self._load_hwm, event_idx)
            return

        assert not is_store
        self._load_events.append((event_idx, event))

    # 只修正 Conv 滑窗的前 conv_width - num_spec_tokens 行；普通 SSM 块恢复已在别处完成。
    def _copy_mamba_conv_loads(
        self,
        loads: list[MambaConvLoadMeta],
    ) -> None:
        """Correct Conv state without changing the normal SSM block restore."""
        assert self.gpu_kv_caches is not None
        assert self.cpu_kv_caches is not None

        if loads and not self.mamba_conv_cache_bindings:
            raise RuntimeError("No registered Mamba Conv cache tensors for preempt H2D.")

        for load in loads:
            # 把扁平化的 GPU/CPU 块视图还原成 (滑窗行数, 每行宽度) 的 Conv 状态。
            for name, binding in self.mamba_conv_cache_bindings.items():
                gpu_state = (
                    self.gpu_kv_caches[name][load.gpu_block_id].view(binding.state_dtype).view(binding.state_shape)
                )
                cpu_state = (
                    self.cpu_kv_caches[name][load.cpu_block_id].view(binding.state_dtype).view(binding.state_shape)
                )

                conv_width = binding.state_shape[0]
                # 前 conv_width - num_spec_tokens 行是下一次 forward 使用的因果卷积历史；
                # 其余行是投机工作槽，异步调度下可能残留被拒绝的候选，不应恢复。
                # The first ``conv_width - num_spec_tokens`` rows are the
                # causal-conv history consumed as the next initial state. The
                # remaining rows are speculative working slots. Restoring
                # those slots is both unnecessary and incorrect: with async
                # scheduling they can still contain rejected candidates from
                # the offloaded iteration.
                num_dst_tokens = conv_width - self.num_spec_tokens
                # 偏移或长度越界说明调度器的 Conv 映射有误，直接失败而非拷错数据。
                if load.source_offset < 0 or num_dst_tokens <= 0 or load.source_offset + num_dst_tokens > conv_width:
                    raise RuntimeError(
                        "Invalid Mamba Conv restore range: "
                        f"tensor={name}, source_offset={load.source_offset}, "
                        f"width={conv_width}."
                    )
                # 只覆盖因果卷积历史行，尾部投机槽位保留 GPU 上的现有内容。
                gpu_state[:num_dst_tokens].copy_(
                    cpu_state[load.source_offset : load.source_offset + num_dst_tokens],
                    non_blocking=True,
                )

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        """Poll recompute transfers and report completed request restores."""
        # 【阅读提示】只做“上报”，不做同步：用 _poll_load_events 得到已完成水位，
        # 把水位以下仍在 pending 的 load 事件转为 finished_recving 的请求集合，
        # 调度器收到后会释放临时 touch 的 GPU 块。
        metadata = self._connector_metadata
        if metadata is None:
            return None, None

        finished_recving: set[str] = set()
        if self._pending_load_event_indices:
            load_hwm = self._poll_load_events()
            completed_loads = [event_idx for event_idx in self._pending_load_event_indices if event_idx <= load_hwm]
            for event_idx in completed_loads:
                self._pending_load_event_indices.discard(event_idx)
                self._submitted_load_event_indices.discard(event_idx)
                finished_recving.update(metadata.preempt_load_event_to_reqs.get(event_idx, []))

        return None, finished_recving or None

    def build_connector_worker_meta(self) -> PreemptOffloadWorkerMetadata | None:
        """Return completed store events since the previous call.

        The scheduler aggregates this metadata across workers/ranks. A store
        event becomes available to recompute requests only after all expected
        workers have reported completion.
        """
        # 【阅读提示】一次消费后即清空 _completed_store_events，避免同一事件被重复计数。
        # 返回 None 表示本步没有新的 store 完成，可减少一次元数据传输。
        if not self._completed_store_events:
            return None
        meta = PreemptOffloadWorkerMetadata(
            completed_store_events=self._completed_store_events,
        )
        self._completed_store_events = {}
        return meta
