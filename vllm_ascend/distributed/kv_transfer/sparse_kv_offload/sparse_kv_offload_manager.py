# =============================================================================
# 【源码阅读导读】SFA/DSA 稀疏 KV 主机池管理器
#
# 文件职责：
#   在 Decode 侧维护 SparseKVOffload 的主机池、top-k buffer、D2H/H2D、
#   dense fill、Copy-SFA 槽位以及 fused overlap 规划。
#
# 在整体链路中的位置：
#   MooncakeConnectorV2 的 SFA consumer 与 SfaRemoteD2HConnector 的 D 侧都依赖本管理器。
#
# 阅读顺序 / 关键类：
#   1. SparseKVOffloadManager.__init__ / register_kv_caches；
#   2. offload_new_kv / _offload_new_kv_on_current_stream；
#   3. dense_fill_copy_sfa_rows / restore_copy_sfa_tails / copy_sfa_kv；
#   4. prepare_fused_overlap_external_plan；
#   5. plan_d2h_requests / launch_d2h / retire_d2h。
#
# 关键概念：
#   - Scene.SHARED 主机池：仅 TP0 持有大块内存；
#   - top-k buffer：decode 热区行；
#   - Copy-SFA：把 top-k 行复制到固定槽位；
#   - fused overlap：LIM + Copy-SFA 融合执行。
#
# 注意：
#   - 只支持 A3 且进程单例；
#   - 950 不支持；
#   - 主机池生命周期必须与请求/槽位绑定，失败要回滚。
# =============================================================================

import contextlib
import typing
from dataclasses import dataclass

import numpy as np
import torch
import torch_npu

with contextlib.suppress(Exception):
    # we should remove this after memfabric.offload is merged to master and available in ci machine.
    # Importing the package provisions an AICPU kernel on the fly, which raises its own
    # ProvisioningError rather than ImportError when the CANN build toolchain is incomplete.
    # Sparse KV offload is opt-in, so nothing here may abort worker startup.
    # 中文：待 memfabric.offload 合入 master 且 CI 机器可用后应删除这段兼容导入。
    # 导入该包会在运行期动态安装 AICPU 内核；CANN 构建链不完整时抛的是包内
    # ProvisioningError 而非 ImportError。稀疏 KV offload 是可选特性，这里
    # 任何导入失败都不能中断 worker 启动。
    from memfabric_hybrid import offload  # type: ignore
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
)
from vllm.v1.utils import CpuGpuBuffer

from vllm_ascend.ascend_config import SparseKVOffloadConfig
from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.copy_sfa_topk_slots import copy_sfa_pool_capacity
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.request_identity import RequestIdentityRegistry
from vllm_ascend.utils import AscendDeviceType, enable_custom_op, get_ascend_device_type

# Main BF16 cache:
# [k_cache, v_cache, k_cache_cpu, v_cache_cpu, topk_buffer_k, topk_buffer_v].
# Sparse LI C8 indexer caches are separate and
# remain device-resident, so they are not registered with this manager.
# 每层注册的 KV cache 元组固定 6 项：设备 K/V、主机 K/V、top-k 临时 K/V。
OFFLOAD_KV_CACHE_TUPLE_LEN = 6
OFFLOAD_K_CACHE_NPU_INDEX = 0
OFFLOAD_V_CACHE_NPU_INDEX = 1
OFFLOAD_K_CACHE_CPU_INDEX = 2
OFFLOAD_V_CACHE_CPU_INDEX = 3
OFFLOAD_TOPK_BUFFER_K_INDEX = 4
OFFLOAD_TOPK_BUFFER_V_INDEX = 5


# fused overlap 外部计划的就绪/配对标记、D2H 计划表行号、哨兵值与分块提交大小。
FSA_EXTERNAL_PLAN_READY_MARKER = 0x5A45
FSA_PAIRED_SELECTION_COPY_MARKER = 0x5A56
D2H_INVALID_GENERATION = -1
D2H_INVALID_EPOCH = -1
D2H_FAILED_EPOCH = -2
D2H_PLAN_ACTIVE_ROW = 0
D2H_PLAN_GENERATION_ROW = 1
D2H_PLAN_SOURCE_SLOT_ROW = 2
D2H_PLAN_DESTINATION_SLOT_ROW = 3
D2H_PLAN_TARGET_PREFIX_ROW = 4
D2H_PLAN_FIELD_COUNT = 5
D2H_SOURCE_EVENT_COUNT = 2
D2H_COPY_CHUNK_SIZE = 64


# FSA selection 成员映射的 int16 分区：map 区、对齐填充、控制区；控制区偏移需按对齐取整。
FSA_SELECTION_MEMBERSHIP_MAP_INT16_COUNT = 16376
FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT = 16
FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT = 8
FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT = (
    (FSA_SELECTION_MEMBERSHIP_MAP_INT16_COUNT + FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT - 1)
    // FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
    * FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
)
FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT = (
    (
        FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT
        + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT
        + FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
        - 1
    )
    // FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
    * FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
)
FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS = (
    FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT
)


# 惰性缓存的自定义算子句柄；首次使用时解析并校验，下方列出所依赖的算子名。
_SPARSE_KV_OFFLOAD_OPS = None
_SPARSE_KV_OFFLOAD_OP_NAMES = (
    "sparse_kv_warmup_lru_resident_threads",
    "sparse_kv_lru_resident_compact_with_plan_stable_rows",
    "sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows",
    "sparse_kv_restore_bfloat16_tensor",
    "sparse_kv_restore_int16_tensor",
)


# 首次使用时解析并缓存 _C_ascend 稀疏 KV 算子集合，缺失即报错要求重建。
def _sparse_kv_ops():
    global _SPARSE_KV_OFFLOAD_OPS
    if _SPARSE_KV_OFFLOAD_OPS is not None:
        return _SPARSE_KV_OFFLOAD_OPS
    # 未开启自定义算子或构建缺少 A3 算子时明确失败，不做静默降级。
    if not enable_custom_op():
        raise RuntimeError("Sparse KV offload requires custom ops to be enabled.")

    # 逐个确认所需算子在 torch.ops._C_ascend 中存在，缺失项一次性列出。
    missing_ops = [name for name in _SPARSE_KV_OFFLOAD_OP_NAMES if not hasattr(torch.ops._C_ascend, name)]
    if missing_ops:
        raise RuntimeError(
            "Sparse KV offload requires _C_ascend sparse KV ops, "
            f"missing={missing_ops}. Rebuild vllm_ascend_C with Atlas A3 support."
        )
    _SPARSE_KV_OFFLOAD_OPS = torch.ops._C_ascend
    return _SPARSE_KV_OFFLOAD_OPS


# 为单层分配 top-k 热区 K/V 缓冲：一次分配整段设备内存再切分为 K/V 两个视图。
def allocate_kv_offload_topk_buffer_pair(
    vllm_config: VllmConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    # decode 宽度含 MTP/投机 token，用于推算最大热区行数。
    decode_width = 1
    if vllm_config.speculative_config is not None:
        decode_width += vllm_config.speculative_config.num_speculative_tokens

    topk_buffer_size = sparse_kv_offload_config.topk_buffer_size
    # 中文：当前稀疏 KV offload 只支持 SFA(MLA)，因此 KV head 数固定为 1；
    # 英文原注释：sparse kv offload only support sfa(mla) now.
    num_kv_heads = 1  # sparse kv offload only support sfa(mla) now.
    k_dim = vllm_config.model_config.hf_text_config.kv_lora_rank
    v_dim = vllm_config.model_config.hf_text_config.qk_rope_head_dim
    max_num_topk_rows = min(
        vllm_config.scheduler_config.max_num_batched_tokens,
        vllm_config.scheduler_config.max_num_seqs * decode_width,
    )
    # fused Copy-SFA 需要为 LIM 热行与 graph padding 各留一份容量，并追加尾部块。
    if sparse_kv_offload_config.use_fused_copy_sfa:
        # The backend imports this manager; defer its layout constant import.
        # 中文：backend 会反向导入本 manager，因此这里延迟导入布局常量，避免循环依赖。
        from vllm_ascend.attention.sfa_kv_offload import COPY_SFA_TAIL_BLOCKS

        # LIM merges all query selections into one request-owned hot row.
        # Graph padding uses a second, private arena of the same capacity.
        # Query-row metadata still needs max_num_seqs * decode_width, but
        # multiplying the large hot K/V allocation by that width wastes HBM.
        # 中文：LIM 把所有 query 选择合并到一条请求独占的热行；graph padding
        # 使用另一块同容量的私有区域。query 行元数据仍按 max_num_seqs × decode_width
        # 预留，但若把巨大的热 K/V 分配也乘以该宽度会浪费 HBM。
        request_rows = 2 * copy_sfa_pool_capacity(vllm_config.scheduler_config.max_num_seqs)
        max_num_topk_rows = request_rows
        topk_buffer_size += COPY_SFA_TAIL_BLOCKS * vllm_config.cache_config.block_size
    topk_buffer_k_size_bytes = max_num_topk_rows * topk_buffer_size * num_kv_heads * k_dim * torch.bfloat16.itemsize
    topk_buffer_v_size_bytes = max_num_topk_rows * topk_buffer_size * num_kv_heads * v_dim * torch.bfloat16.itemsize
    # NOTE make sure to allocate k+v together and split them after allocate.
    # Refer to the comment in empty_aligned_int8_cpu_tensors for reason.
    # K/V 一次分配后按字节视图切分，保证两块地址连续、对齐一致。
    topk_buffer_raw = torch.empty([topk_buffer_k_size_bytes + topk_buffer_v_size_bytes], dtype=torch.int8, device="npu")
    topk_buffer_k = (
        topk_buffer_raw[:topk_buffer_k_size_bytes]
        .view(torch.bfloat16)
        .view([max_num_topk_rows, topk_buffer_size, num_kv_heads, k_dim])
    )
    topk_buffer_v = (
        topk_buffer_raw[topk_buffer_k_size_bytes : topk_buffer_k_size_bytes + topk_buffer_v_size_bytes]
        .view(torch.bfloat16)
        .view([max_num_topk_rows, topk_buffer_size, num_kv_heads, v_dim])
    )
    # dummy capture/replay 会读取私有热行，先清零避免脏数据进入计算图。
    if sparse_kv_offload_config.use_fused_copy_sfa:
        # Dummy copy-SFA reads its private hot rows during capture/replay.
        # 中文：dummy copy-SFA 在 capture/replay 期间会读取私有热行，先清零避免脏数据。
        topk_buffer_raw.zero_()
    return (topk_buffer_k, topk_buffer_v)


# profile 阶段为每个主机常驻层预分配一对 top-k 缓冲，并汇总总占用量。
def allocate_kv_offload_topk_profile_buffers(
    kv_cache_spec: dict[str, KVCacheSpec],
    vllm_config: VllmConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    # 仅统计标记 store_on_host 的层；没有这样的层视为配置错误。
    num_offload_layers = sum(bool(getattr(spec, "store_on_host", False)) for spec in kv_cache_spec.values())
    if num_offload_layers == 0:
        raise RuntimeError("Sparse KV offload profile did not find any host-resident SFA KV cache layers.")

    # 每层独立分配，避免跨层共享带来的地址耦合。
    buffers = [
        allocate_kv_offload_topk_buffer_pair(vllm_config, sparse_kv_offload_config) for _ in range(num_offload_layers)
    ]
    buffer_bytes = sum(tensor.numel() * tensor.element_size() for buffer_pair in buffers for tensor in buffer_pair)
    logger.info_once(
        "Sparse KV offload reserved %.2f GiB of KV offload topk buffers across %d layers for profile run.",
        buffer_bytes / (1 << 30),
        num_offload_layers,
    )
    return buffers


# 主机 KV 池按 2 MiB 对齐；下列常量估算每层最坏情况的对齐浪费上限。
_CPU_CACHE_ALIGNMENT = 2 * 1024 * 1024
# Worst-case 2 MiB-alignment waste per host layer (see empty_aligned_int8_cpu_tensors):
# 1x for rounding the raw buffer base address up to the alignment boundary, plus 1x tail
# padding for each of the two aligned tensors (k_cache_cpu, v_cache_cpu) whose sizes are
# rounded up to whole alignment chunks.
# 中文：每个主机常驻层最坏情况下的 2 MiB 对齐浪费估算：原始缓冲基址向上取整占 1 份，
# 再加上 k_cache_cpu、v_cache_cpu 两个对齐张量各自尾部向上取整到整块，共 3 份。
_CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER = 3 * _CPU_CACHE_ALIGNMENT
_VLLM_NULL_BLOCK_COUNT = 1


# 在 pinned 主机内存中分配多个 int8 张量，逐块对齐并尽量压缩彼此间隙。
def empty_aligned_int8_cpu_tensors(
    sizes: list[int],
    alignment: int = _CPU_CACHE_ALIGNMENT,
) -> list[torch.Tensor]:
    """
    Allocate multiple int8 tensors with specified sizes,
    each aligned to specified alignment,
    and minimize the gap between each tensor's data_ptr.
    Keep paired K/V allocations aligned within the shared host pool.
    """
    # 按对齐粒度换算每个张量的块数，额外多留一块用于基址上取整。
    chunk_nums = [cdiv(size, alignment) for size in sizes]
    total_chunk_num = 1 + sum(chunk_nums)
    raw_tensor = offload.empty([total_chunk_num * alignment], dtype=torch.int8, pin_memory=True)
    # 基址不在对齐边界时向后取整，首块作为对齐牺牲。
    base_addr = raw_tensor.data_ptr()
    if base_addr % alignment:
        base_addr = (base_addr // alignment + 1) * alignment
    base_offset = base_addr - raw_tensor.data_ptr()
    # 依次切出各张量视图，起始偏移按对齐块推进。
    allocate_tensors = []
    for size, chunk_num in zip(sizes, chunk_nums):
        allocate_tensors.append(raw_tensor[base_offset : base_offset + size])
        base_offset += chunk_num * alignment
    return allocate_tensors


# 稀疏 offload 内存规划的只读结果：各约束上限、最终块数、字节预算与瓶颈来源。
@dataclass(frozen=True)
class SparseKVOffloadMemoryBudget:
    # NPU/DRAM/工作负载三种约束各自的块数上限，final_num_blocks 取三者最小值。
    npu_limit_blocks: int
    dram_limit_blocks: int
    workload_limit_blocks: int
    final_num_blocks: int
    # 最终预算的字节展开、对齐预留，以及触顶的约束名。
    final_planner_bytes: int
    planned_host_bytes: int
    planned_device_bytes: int
    host_alignment_reserve_bytes: int
    limiting_factor: str


# 把 KV cache spec 拆成主机常驻与设备常驻两组，并校验两组非空、块大小一致。
def _split_host_device_kv_specs(
    kv_cache_spec: dict[str, KVCacheSpec],
) -> tuple[list[KVCacheSpec], list[KVCacheSpec]]:
    if not kv_cache_spec:
        raise ValueError("Sparse KV offload requires a non-empty kv_cache_spec")
    host_specs: list[KVCacheSpec] = []
    device_specs: list[KVCacheSpec] = []
    # 依据 store_on_host 标记分流。
    for spec in kv_cache_spec.values():
        if getattr(spec, "store_on_host", False):
            host_specs.append(spec)
        else:
            device_specs.append(spec)
    if not host_specs:
        raise ValueError("Sparse KV offload requires at least one host KV cache spec")
    if not device_specs:
        raise ValueError("Sparse KV offload requires at least one device KV cache spec")
    # 主机与设备必须共用同一 block_size，否则块地址无法统一换算。
    block_sizes = {spec.block_size for spec in host_specs + device_specs}
    if len(block_sizes) != 1:
        raise ValueError(f"Sparse KV offload memory planning requires one shared block size, got {sorted(block_sizes)}")
    return host_specs, device_specs


# 综合 NPU、DRAM 与活跃工作负载三种上限，给出最终可用的 KV 块数预算。
def plan_sparse_kv_offload_memory(
    kv_cache_spec: dict[str, KVCacheSpec],
    vllm_config: VllmConfig,
    available_device_memory_bytes: int,
    dram_limit_bytes: int,
    keep_device_kv_cache: bool,
) -> SparseKVOffloadMemoryBudget:
    """Bound sparse KV offload blocks by NPU, DRAM, and active demand."""
    host_specs, device_specs = _split_host_device_kv_specs(kv_cache_spec)
    # 先计算主机/设备单块字节与主机侧对齐预留。
    host_page_size_bytes = sum(spec.page_size_bytes for spec in host_specs)
    device_page_size_bytes = sum(spec.page_size_bytes for spec in device_specs)
    total_page_size_bytes = host_page_size_bytes + device_page_size_bytes

    host_alignment_reserve_bytes = len(host_specs) * _CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER
    usable_dram_bytes = max(dram_limit_bytes - host_alignment_reserve_bytes, 0)
    dram_limit_blocks = usable_dram_bytes // host_page_size_bytes

    # 共置调试保留设备侧分页缓存时，NPU 预算按主机+设备两块计。
    npu_page_size_bytes = total_page_size_bytes if keep_device_kv_cache else device_page_size_bytes
    npu_limit_blocks = max(available_device_memory_bytes, 0) // npu_page_size_bytes

    # 单请求最大块数 × 最大并发请求数得到工作负载上限。
    max_blocks_per_request = max(
        cdiv(
            spec.max_memory_usage_bytes(vllm_config),
            spec.page_size_bytes,
        )
        for spec in host_specs + device_specs
    )
    workload_limit_blocks = max_blocks_per_request * vllm_config.scheduler_config.max_num_seqs + _VLLM_NULL_BLOCK_COUNT

    # 取三项约束的最小值作为最终块数，并记录瓶颈来源。
    limits = {
        "npu": npu_limit_blocks,
        "dram": dram_limit_blocks,
        "workload": workload_limit_blocks,
    }
    # DRAM 先触顶时提示调大 dram_size_per_dp_GB，否则 NPU 容量被浪费。
    if dram_limit_blocks < npu_limit_blocks:
        logger.warning_once(
            "Sparse KV offload: host DRAM budget allows only %d KV blocks while NPU "
            "memory could hold %d, so batch size / max_model_len capacity is limited "
            "by host memory. Consider increasing sparse_kv_offload_config."
            "dram_size_per_dp_GB (current budget %.2f GiB) to use more of the NPU "
            "capacity.",
            dram_limit_blocks,
            npu_limit_blocks,
            dram_limit_bytes / (1 << 30),
        )
    limiting_factor = min(limits, key=lambda name: limits[name])
    final_num_blocks = limits[limiting_factor]
    final_planner_bytes = final_num_blocks * total_page_size_bytes
    planned_host_bytes = final_num_blocks * host_page_size_bytes
    planned_device_bytes = final_num_blocks * npu_page_size_bytes
    return SparseKVOffloadMemoryBudget(
        npu_limit_blocks=npu_limit_blocks,
        dram_limit_blocks=dram_limit_blocks,
        workload_limit_blocks=workload_limit_blocks,
        final_num_blocks=final_num_blocks,
        final_planner_bytes=final_planner_bytes,
        planned_host_bytes=planned_host_bytes,
        planned_device_bytes=planned_device_bytes,
        host_alignment_reserve_bytes=host_alignment_reserve_bytes,
        limiting_factor=limiting_factor,
    )


# 汇总所有主机常驻 spec，返回对齐后主机 KV 池的安全上界字节数。
def get_sparse_kv_offload_cpu_pool_size_bytes(
    kv_cache_config: KVCacheConfig,
) -> int:
    """Return a safe upper bound for aligned host KV allocations."""
    layer_specs: dict[str, KVCacheSpec] = {}
    # 展平各 group 的 spec，同时兼容统一类型与混合类型布局。
    for group in kv_cache_config.kv_cache_groups:
        if isinstance(get_group_layout(group), UniformTypeKVCacheSpecs):
            layer_specs.update(get_group_layout(group).kv_cache_specs)
        else:
            layer_specs.update((layer_name, get_group_layout(group)) for layer_name in group.layer_names)
    host_specs = [spec for spec in layer_specs.values() if getattr(spec, "store_on_host", False)]
    if not host_specs:
        raise ValueError("Sparse KV offload requires host-resident KV cache specs")
    raw_host_bytes = kv_cache_config.num_blocks * sum(spec.page_size_bytes for spec in host_specs)
    alignment_reserve_bytes = len(host_specs) * _CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER
    return raw_host_bytes + alignment_reserve_bytes


# 生成该 DP 组的 MemFabric store 端点，端口按 DP 序号偏移。
def resolve_sparse_kv_offload_store_url(
    sparse_kv_offload_config: SparseKVOffloadConfig,
    data_parallel_index: int,
) -> str:
    """Build the MemFabric store endpoint of one sparse KV offload group.

    Every TP rank of a group binds the same endpoint, while each data parallel
    group uses its own port. The base port is configurable so that independent
    services sharing a network namespace can be assigned distinct endpoints.
    """
    store_port = sparse_kv_offload_config.store_port_base + data_parallel_index
    # 端口必须落在合法 TCP 范围，否则尽早报错。
    if not 1 <= store_port <= 65535:
        raise ValueError(
            "sparse_kv_offload_config.store_port_base plus the data parallel index "
            f"must be a valid TCP port, got {store_port}."
        )
    return f"tcp://127.0.0.1:{store_port}"


# 分配主机侧与设备侧 KV 张量：主机大池仅 TP0 持有，其余 rank 为 None。
def allocate_kv_cache_tensors_for_sparse_kv_offload(
    k_tensor_size: int,
    v_tensor_size: int,
    alignment: int,
    tp_rank: int,
    keep_device_kv_cache: bool,
    npu_kv_cache_allocate_func: typing.Callable,
):
    # 只有 TP0 真正分配大块 pinned 主机内存。
    if tp_rank == 0:
        [k_tensor_cpu, v_tensor_cpu] = empty_aligned_int8_cpu_tensors(
            [k_tensor_size, v_tensor_size],
            alignment,
        )
    else:
        k_tensor_cpu = None
        v_tensor_cpu = None

    # 共置调试时保留设备侧分页 KV，否则 KV 只落在主机池。
    if keep_device_kv_cache:
        k_tensor = npu_kv_cache_allocate_func(
            k_tensor_size,
            alignment,
        )
        v_tensor = npu_kv_cache_allocate_func(
            v_tensor_size,
            alignment,
        )
    else:
        k_tensor = None
        v_tensor = None

    return (k_tensor, v_tensor, k_tensor_cpu, v_tensor_cpu, k_tensor_size + v_tensor_size)


# 把原始字节缓冲 reshape 成后端要求的 MLA K/V 形状，并追加 top-k 缓冲。
def reshape_kv_cache_tensors_for_sparse_kv_offload(
    raw_cache_tensors: tuple,
    current_kv_cache_spec: AttentionSpec,
    attn_backend: type[AttentionBackend],
    tp_rank: int,
    vllm_config: VllmConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
):
    raw_k_tensor, raw_v_tensor, raw_k_tensor_cpu, raw_v_tensor_cpu, sum_page_size_bytes = raw_cache_tensors
    assert sum_page_size_bytes % current_kv_cache_spec.page_size_bytes == 0
    # 由总页字节反推块数，必须能被单块页大小整除。
    num_blocks = sum_page_size_bytes // current_kv_cache_spec.page_size_bytes
    # 沿用注意力后端的 KV 形状约定，再按 MLA 的 lora/rope 维度切分。
    kv_cache_shape = attn_backend.get_kv_cache_shape(
        num_blocks,
        current_kv_cache_spec.block_size,
        current_kv_cache_spec.num_kv_heads,
        current_kv_cache_spec.head_size,
    )
    mla_num_blocks, mla_block_size, num_kv_heads, _ = kv_cache_shape
    k_dim = vllm_config.model_config.hf_text_config.kv_lora_rank
    v_dim = vllm_config.model_config.hf_text_config.qk_rope_head_dim
    k_shape = (
        mla_num_blocks,
        mla_block_size,
        num_kv_heads,
        k_dim,
    )
    v_shape = (
        mla_num_blocks,
        mla_block_size,
        num_kv_heads,
        v_dim,
    )
    k_cache_dtype = v_cache_dtype = current_kv_cache_spec.dtype

    k_cache = raw_k_tensor.view(k_cache_dtype).view(k_shape) if raw_k_tensor is not None else None
    v_cache = raw_v_tensor.view(v_cache_dtype).view(v_shape) if raw_v_tensor is not None else None

    # 主机侧视图只有 TP0 有意义。
    if tp_rank == 0:
        k_cache_cpu = raw_k_tensor_cpu.view(k_cache_dtype).view(k_shape)
        v_cache_cpu = raw_v_tensor_cpu.view(v_cache_dtype).view(v_shape)
    else:
        k_cache_cpu = None
        v_cache_cpu = None

    # 每层再追加一对 top-k 热区缓冲。
    topk_buffer_k, topk_buffer_v = allocate_kv_offload_topk_buffer_pair(vllm_config, sparse_kv_offload_config)
    return (k_cache, v_cache, k_cache_cpu, v_cache_cpu, topk_buffer_k, topk_buffer_v)


# owner 计数回绕时清空驻留身份与融合计划，保留缓冲地址以免破坏已捕获图。
def reset_sparse_kv_offload_request_owners(vllm_config: VllmConfig) -> None:
    """Drain old plans and invalidate resident identities before ID reuse.

    Called only when the positive int64 owner counter wraps. Keep all storage
    addresses intact, since captured graphs hold pointers to these buffers.
    The CPU full-KV pool remains valid; the next decode reloads resident KV.
    """
    manager = get_sparse_kv_offload_manager()
    # 需先等图回调与规划拷贝结束，才能在 pinned CPU 状态上做清零。
    # Graph callbacks and planner copies can run on streams other than the
    # runner's current stream. Finish them before touching pinned CPU state.
    torch_npu.npu.synchronize()
    # 逐个失效各层记录的上一请求 ID。
    for owners in getattr(manager, "lru_last_req_ids_cpu_list", ()):
        owners.fill_(-1)
    # 同时清空静态图上下文里 layer.impl 记录的 fused overlap owner。
    for layer in vllm_config.compilation_config.static_forward_context.values():
        impl = getattr(layer, "impl", None)
        owners = getattr(impl, "fused_overlap_last_req_ids", None)
        if owners is not None:
            owners.fill_(-1)
    # 丢弃缓存的融合计划元数据，迫使下一次重建。
    manager.fused_overlap_plan_owner_layer_id = None
    manager.fused_overlap_plan_topk = None
    manager.fused_overlap_plan_num_tokens = 0
    manager.fused_overlap_plan_membership_map = None
    # 再次同步，保证设备端失效在任何图重放前可见（非热路径）。
    # Make device invalidations visible before any captured graph is replayed
    # on another stream. This synchronization is outside the normal hot path.
    torch_npu.npu.synchronize()


# 为每个请求填写 owner 身份张量（请求孵化标识），并生成 token→请求 映射。
def update_sparse_kv_offload_metadata(
    num_tokens: int,
    num_reqs: int,
    num_tokens_padded: int,
    num_reqs_padded: int,
    req_ids: list[str],
    query_start_loc: CpuGpuBuffer | torch.Tensor | np.ndarray,
    offload_req_ids_tensor: CpuGpuBuffer,
    offload_token_to_req: CpuGpuBuffer,
    *,
    request_identity: RequestIdentityRegistry,
    is_dummy: bool = False,
) -> None:
    """Populate per-request identity tensors for the Sparse KV offload LRU.

    Owners identify request incarnations, not hashes or batch rows. Target and
    draft calls must share the registry for the lifetime of their resident KV.
    Padding is zero; dummy owners cannot alias real owners or the empty sentinel.
    """
    req_id_values: np.ndarray
    # dummy 用递减负数区间；真实请求向注册表申请稳定 ID；填充位与空哨兵保持 0。
    if is_dummy:
        req_id_values = np.arange(-2, -2 - num_reqs, -1, dtype=np.int64)
    else:
        if len(req_ids) < num_reqs:
            raise ValueError("Sparse KV offload requires an ID for every active request")
        active_req_ids = req_ids[:num_reqs]
        if any(not isinstance(req_id, str) for req_id in active_req_ids):
            raise TypeError("Sparse KV offload request IDs must be strings")
        req_id_values = np.asarray(
            [request_identity.get_or_create(req_id) for req_id in active_req_ids], dtype=np.int64
        )

    # 从 CPU 镜像读取 query 边界；设备张量必须先有 CPU 副本。
    if isinstance(query_start_loc, CpuGpuBuffer):
        query_start_loc_cpu = query_start_loc.cpu[: num_reqs + 1].numpy()
    elif isinstance(query_start_loc, torch.Tensor):
        if query_start_loc.device.type != "cpu":
            raise ValueError("Sparse KV offload query boundaries must have a CPU mirror")
        query_start_loc_cpu = query_start_loc[: num_reqs + 1].numpy()
    else:
        query_start_loc_cpu = query_start_loc[: num_reqs + 1]
    query_lens = np.diff(query_start_loc_cpu).astype(np.int32, copy=False)
    # 按 query 长度展开 token→请求 映射。
    token_to_req = np.repeat(np.arange(num_reqs, dtype=np.int32), query_lens)
    if token_to_req.shape[0] < num_tokens:
        raise RuntimeError(
            "KV offload token_to_req metadata is shorter than the scheduled token batch: "
            f"metadata={token_to_req.shape[0]}, tokens={num_tokens}"
        )
    # 写回 CPU 后异步拷到 GPU：填充位清零，token 映射尾部补 0。
    offload_req_ids_tensor.np[:num_reqs_padded].fill(0)
    offload_req_ids_tensor.np[:num_reqs] = req_id_values
    offload_req_ids_tensor.copy_to_gpu(num_reqs_padded)
    offload_token_to_req.np[:num_tokens] = token_to_req[:num_tokens]
    if num_tokens_padded > num_tokens:
        offload_token_to_req.np[num_tokens:num_tokens_padded].fill(0)
    offload_token_to_req.copy_to_gpu(num_tokens_padded)


# 稀疏 KV offload 管理器：维护主机池、热区缓冲、D2H/H2D 与融合计划状态。
class SparseKVOffloadManager:
    """
    A manager responsible to the Sparse KV cache Offload.
    It enlarge the available memory that scheduler can see,
    so we can schedule longer max_model_len or larger decode batch size.
    No more scheduling logic: we reuse the original block_table/slot_mapping.
    """

    # 构造管理器：推导层/TP 拓扑与容量上限，初始化 MemFabric 共享主机池。
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        sparse_kv_offload_config: SparseKVOffloadConfig,
    ):
        # 保存全局配置、KV cache 配置与本子系统的 offload 配置。
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.sparse_kv_offload_config = sparse_kv_offload_config

        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config

        # 目标模型层数与本进程的 TP rank/size；TP0 独占主机池与 D2H 写入。
        self.num_target_layers = model_config.get_num_layers(parallel_config)
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_group = get_tp_group()
        # 统一块大小、热区槽位数、top-k 大小及两个融合开关。
        self.block_size = self._infer_group_block_sizes(self.kv_cache_config)
        self.topk_buffer_size = sparse_kv_offload_config.topk_buffer_size
        self.topk = sparse_kv_offload_config.topk
        self.use_fused_overlap = sparse_kv_offload_config.use_fused_overlap
        self.use_fused_copy_sfa = sparse_kv_offload_config.use_fused_copy_sfa

        # 调度容量上限与模型最大长度，决定各 CPU 工作区的行数。
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        decode_width = 1
        if vllm_config.speculative_config is not None:
            decode_width += vllm_config.speculative_config.num_speculative_tokens
        # CPU-side num_computed_tokens is an optimistic upper bound (draft
        # tokens count before MTP rejection). Full-block eligibility waits
        # one decode width beyond the block edge so the optimistic head
        # never decides the copy; the settled tail is always steady tokens.
        # 多等一个 decode 宽度：CPU 侧 token 计数偏乐观，块边界后的 stable 尾才可靠。
        self.d2h_ready_margin = decode_width - 1
        # Device-resident DSpark draft layers (paged KV, direct transfer).
        # Populated by the runner after init; every consumer asks the role
        # API below instead of re-deriving registry membership.
        # 热区最大行数取调度 token 上限与（请求数 × decode 宽度）的较小值。
        self.max_num_topk_rows = min(
            self.max_num_tokens,
            self.max_num_reqs * decode_width,
        )
        # fused overlap 计划缓存：成员映射及其行数、owner 层、topk、token 数与映射缓冲。
        self.fused_overlap_membership_map: torch.Tensor | None = None
        self.fused_overlap_membership_map_rows = 0
        self.fused_overlap_plan_owner_layer_id: int | None = None
        self.fused_overlap_plan_topk: int | None = None
        self.fused_overlap_plan_num_tokens = 0
        self.fused_overlap_plan_membership_map: torch.Tensor | None = None
        # 提前解析自定义算子，配置错误在构造期暴露。
        _sparse_kv_ops()

        dram_limit_bytes = int(sparse_kv_offload_config.dram_size_per_dp_GB * (1 << 30))
        planned_pool_size_bytes = get_sparse_kv_offload_cpu_pool_size_bytes(kv_cache_config)
        # 规划的主机池不得超过 DRAM 上限，超限直接失败。
        if planned_pool_size_bytes > dram_limit_bytes:
            raise ValueError(
                "Sparse KV offload planned CPU pool exceeds DRAM limit after "
                "alignment: "
                f"planned={planned_pool_size_bytes / (1 << 30):.2f} GiB, "
                f"limit={sparse_kv_offload_config.dram_size_per_dp_GB} GiB, "
                f"num_blocks={kv_cache_config.num_blocks}"
            )
        # 实际取规划值与上限的较小者，并记录初始化规模。
        actual_pool_size_bytes = min(planned_pool_size_bytes, dram_limit_bytes)
        logger.info(
            "SparseKVOffloadManager starts CPU KV pool initialization: "
            "planned=%.2f GiB, configured_limit=%s GiB, num_blocks=%s.",
            actual_pool_size_bytes / (1 << 30),
            sparse_kv_offload_config.dram_size_per_dp_GB,
            kv_cache_config.num_blocks,
        )
        # MemFabric 配置：SHARED 场景下 TP0 分配大块主机池，各 rank 共享同一端点。
        config = offload.OffloadConfig()
        config.device_id = torch_npu.npu.current_device()
        config.reserve_size = actual_pool_size_bytes
        config.alloc_size = actual_pool_size_bytes if self.tp_rank == 0 else 0
        config.world_size = self.tp_size
        config.rank_id = self.tp_rank
        config.scene = offload.Scene.SHARED
        config.store_url = resolve_sparse_kv_offload_store_url(
            self.sparse_kv_offload_config,
            parallel_config.data_parallel_index,
        )
        # 初始化失败立即断言，避免后续在未就绪的池上读写。
        assert offload.initialize(config) == 0, "Sparse KV offload offload.initialize failed."
        # 预置延迟 D2H 的休眠控制态，再同步所有 TP rank 后返回。
        self._d2h_init_state()
        self.tp_group.barrier()

    # 预热外部 LRU 规划算子的 OpenMP 线程池（仅 TP0 且开启融合时），返回线程数。
    def _warmup_external_lru_planner_threads(self) -> int:
        # 非 TP0 或未开启 fused overlap 时无需参与规划。
        if not (self.use_fused_overlap and self.tp_rank == 0):
            return 0
        warmed_threads = _sparse_kv_ops().sparse_kv_warmup_lru_resident_threads(self.lru_workspace_threads)
        logger.info(
            "Warmed external LRU planner OpenMP team with %s threads",
            warmed_threads,
        )
        return warmed_threads

    # 校验所有 KV cache group 共用同一 block_size 并返回它。
    def _infer_group_block_sizes(
        self,
        kv_cache_config: KVCacheConfig,
    ) -> int:
        block_sizes = {get_group_layout(group).block_size for group in kv_cache_config.kv_cache_groups}
        if len(block_sizes) != 1:
            raise ValueError("Sparse KV offload requires one shared block size across target and draft groups.")
        return block_sizes.pop()

    # 把单张量或张量序列统一成 tuple，屏蔽不同后端的注册形态。
    @staticmethod
    def _as_cache_tuple(cache_or_caches) -> tuple[torch.Tensor, ...]:
        if isinstance(cache_or_caches, torch.Tensor):
            return (cache_or_caches,)
        return tuple(cache_or_caches)

    # 收集标记 store_on_host 的层，建立层名↔offload id 映射并统计层数。
    def _register_offload_layers(self, kv_caches: dict[str, torch.Tensor]) -> None:
        host_layer_names = set()
        # 遍历各 group；统一类型布局要按层取子 spec。
        for group in self.kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                spec = get_group_layout(group)
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    spec = spec.kv_cache_specs[layer_name]
                if getattr(spec, "store_on_host", False):
                    host_layer_names.add(layer_name)
        # 仅保留真的出现在 kv_caches 中的主机常驻层。
        self.offload_layer_names = [layer_name for layer_name in kv_caches if layer_name in host_layer_names]
        if not self.offload_layer_names:
            raise ValueError("Sparse KV offload did not find SFA KV cache layers.")

        # 建立稳定层序，后续所有层索引都基于该顺序。
        self.num_layers = len(self.offload_layer_names)
        self.layer_name_to_offload_id = {
            layer_name: layer_id for layer_id, layer_name in enumerate(self.offload_layer_names)
        }

        logger.info_once(
            "Sparse KV offload registered %s layers (%s target layers).",
            self.num_layers,
            self.num_target_layers,
        )
        # 层数多于目标层数时，多出的一层视为 MTP 草稿层。
        self.mtp_layer_id = self.num_layers - 1 if self.num_layers != self.num_target_layers else -1
        # TP0 打印层名摘要，过长时只显示首尾各四层。
        if self.tp_rank == 0:
            preview_layer_names = self.offload_layer_names[:4]
            if len(self.offload_layer_names) > 4:
                preview_layer_names += ["..."] + self.offload_layer_names[-4:]
            logger.info("Sparse KV offload layer names: %s", preview_layer_names)

    # 把层名解析为注册序号，未注册时给出已注册层提示。
    def _get_offload_layer_id(self, layer_name: str) -> int:
        layer_id = self.layer_name_to_offload_id.get(layer_name)
        if layer_id is None:
            registered_layers = ", ".join(self.offload_layer_names[:8])
            if len(self.offload_layer_names) > 8:
                registered_layers += ", ..."
            raise KeyError(
                "Sparse KV offload layer is not registered, "
                f"layer_name={layer_name}, registered_layers=[{registered_layers}]"
            )
        return layer_id

    # 用自定义算子从裸地址恢复 bf16 视图，并校验地址/形状/类型/连续性。
    def _restore_bfloat16_tensor(self, ptr: int, shape: list[int]) -> torch.Tensor:
        # 算子按 data_ptr 重建张量，返回视图必须与请求完全一致。
        view = _sparse_kv_ops().sparse_kv_restore_bfloat16_tensor(ptr, shape)
        if int(view.data_ptr()) != int(ptr):
            raise RuntimeError(
                "restore_bfloat16_tensor returned a tensor with unexpected data_ptr: "
                f"expected={ptr}, got={view.data_ptr()}"
            )
        if list(view.shape) != list(shape):
            raise RuntimeError(
                f"restore_bfloat16_tensor returned unexpected shape: expected={shape}, got={list(view.shape)}"
            )
        if view.dtype != torch.bfloat16:
            raise RuntimeError(f"restore_bfloat16_tensor returned unexpected dtype: {view.dtype}")
        if not view.is_contiguous():
            raise RuntimeError("restore_bfloat16_tensor requires a contiguous view")
        return view

    # 从裸地址恢复 int16 视图，用于跨 rank 共享的成员映射缓冲。
    def _restore_int16_tensor(self, ptr: int, shape: list[int]) -> torch.Tensor:
        view = _sparse_kv_ops().sparse_kv_restore_int16_tensor(ptr, shape)
        if int(view.data_ptr()) != int(ptr):
            raise RuntimeError(
                "restore_int16_tensor returned a tensor with an unexpected data_ptr: "
                f"expected={ptr}, got={view.data_ptr()}"
            )
        if list(view.shape) != list(shape):
            raise RuntimeError(
                f"restore_int16_tensor returned an unexpected shape: expected={shape}, got={list(view.shape)}"
            )
        if view.dtype != torch.int16:
            raise RuntimeError(f"restore_int16_tensor returned an unexpected dtype: {view.dtype}")
        if not view.is_contiguous():
            raise RuntimeError("restore_int16_tensor requires a contiguous view")
        return view

    # 分配/复用融合计划成员映射：TP0 分配并广播基址，其余 rank 恢复同一块内存视图。
    def allocate_fused_overlap_membership_map(
        self,
        row_capacity: int,
    ) -> torch.Tensor:
        # 仅融合模式可用，行容量与 topk 必须能装进控制区。
        if not self.use_fused_overlap:
            raise RuntimeError("mapped membership allocation requires kv_offload_decode_config.use_fused_overlap=true")
        if row_capacity <= 0:
            raise ValueError(f"mapped membership row capacity must be positive, got {row_capacity}")
        # topk 必须能装进控制区偏移之前，否则计划无处安放。
        if self.topk >= FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT:
            raise ValueError(
                "SFA sparse topk exceeds external plan storage: "
                f"topk={self.topk} "
                f"control_offset={FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT}"
            )

        # 已分配则只校验容量足够，直接复用。
        if getattr(self, "fused_overlap_membership_map", None) is not None:
            if row_capacity > self.fused_overlap_membership_map_rows:
                raise RuntimeError(
                    "fused_overlap membership storage was allocated for fewer "
                    f"rows: allocated={self.fused_overlap_membership_map_rows}, "
                    f"required={row_capacity}"
                )
            return self.fused_overlap_membership_map

        # 每行含 map 区、对齐填充与控制区，控制区写入就绪与配对标记。
        shape = [row_capacity, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT]
        owner_ptr = torch.zeros(1, dtype=torch.int64, device="npu")
        membership_map = None
        # TP0 分配 pinned 主机内存，并把基址写入 owner_ptr。
        if self.tp_rank == 0:
            membership_map = offload.empty(
                [row_capacity * FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT],
                dtype=torch.int16,
                pin_memory=True,
            ).view(shape)
            membership_map.fill_(-1)
            control = membership_map[
                :,
                FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT
                + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT,
            ]
            control[:, 1] = FSA_EXTERNAL_PLAN_READY_MARKER
            control[:, 2] = self.topk
            control[:, 3] = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - self.topk
            control[:, 7] = FSA_PAIRED_SELECTION_COPY_MARKER
            owner_ptr[0] = membership_map.data_ptr()
        # 广播基址后，非 TP0 用算子恢复同一块内存的视图。
        self.tp_group.broadcast(owner_ptr, src=0)
        shared_ptr = int(owner_ptr.item())
        if self.tp_rank != 0:
            membership_map = self._restore_int16_tensor(shared_ptr, shape)
        if membership_map is None:
            raise RuntimeError("mapped membership storage was not initialized")
        self.tp_group.barrier()
        # 缓存映射与行容量，供后续计划复用。
        self.fused_overlap_membership_map = membership_map
        self.fused_overlap_membership_map_rows = row_capacity
        return membership_map

    # 返回某层用于 fused overlap decode 的 CPU 全量 K/V 视图。
    def get_fused_overlap_cpu_kv_inputs(
        self,
        layer_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return CPU full KV tensors used by fused_overlap decode.

        On TP0 these are the owned CPU pools; on other ranks they are non-owning
        GVA views restored after broadcast.
        """
        if not self.use_fused_overlap:
            raise RuntimeError(
                "get_fused_overlap_cpu_kv_inputs requires kv_offload_decode_config.use_fused_overlap=true"
            )
        # 解析层序号并确认 CPU 视图已注册。
        layer_id = self._get_offload_layer_id(layer_name)
        if layer_id >= len(self.k_caches_cpu) or layer_id >= len(self.v_caches_cpu):
            raise RuntimeError(
                "fused_overlap CPU KV views are not registered: "
                f"layer_id={layer_id}, k_len={len(self.k_caches_cpu)}, "
                f"v_len={len(self.v_caches_cpu)}"
            )
        return self.k_caches_cpu[layer_id], self.v_caches_cpu[layer_id]

    # 返回 top-k 临时缓冲的 (层名, 组件 id)，这些视图不能按逻辑块 ID 清零。
    def get_topk_cache_components(self) -> set[tuple[str, int]]:
        """Identify scratch views that must not be zeroed by logical KV block ID."""
        return {
            (layer_name, component_id)
            for layer_name in self.offload_layer_names
            for component_id in (OFFLOAD_TOPK_BUFFER_K_INDEX, OFFLOAD_TOPK_BUFFER_V_INDEX)
        }

    # 注册各层 KV cache 元组，绑定 top-k/CPU 池，广播共享主机池地址并分配 D2H 状态。
    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
    ):
        self._register_offload_layers(kv_caches)

        # 登记 top-k 缓冲与 CPU KV 池；主机池引用只有 TP0 持有。
        # register topk_buffer and cpu kv_cache
        self.topk_buffers_k: list[torch.Tensor] = []
        self.topk_buffers_v: list[torch.Tensor] = []
        self.k_caches_cpu: list[torch.Tensor] = []
        self.v_caches_cpu: list[torch.Tensor] = []
        for layer_name in self.offload_layer_names:
            cache_or_caches = self._as_cache_tuple(kv_caches[layer_name])
            tuple_len = len(cache_or_caches)
            if tuple_len not in [OFFLOAD_KV_CACHE_TUPLE_LEN]:
                raise ValueError(
                    f"Sparse KV offload layer {layer_name}: expected tuple length "
                    f"{OFFLOAD_KV_CACHE_TUPLE_LEN}, got {tuple_len}"
                )
            self.topk_buffers_k.append(cache_or_caches[OFFLOAD_TOPK_BUFFER_K_INDEX])
            self.topk_buffers_v.append(cache_or_caches[OFFLOAD_TOPK_BUFFER_V_INDEX])
            if self.tp_rank == 0:
                self.k_caches_cpu.append(cache_or_caches[OFFLOAD_K_CACHE_CPU_INDEX])
                self.v_caches_cpu.append(cache_or_caches[OFFLOAD_V_CACHE_CPU_INDEX])

        # 校验 head 数与数据类型（仅支持 BF16 MLA），并换算单 token 字节。
        kv_head_num = self.topk_buffers_k[0].size(-2)
        head_dim_k = self.topk_buffers_k[0].size(-1)
        head_dim_v = self.topk_buffers_v[0].size(-1)
        dtype = self.topk_buffers_k[0].dtype
        assert kv_head_num == 1, "Sparse KV offload only support sfa(mla)"
        if dtype != torch.bfloat16:
            raise ValueError(
                "Sparse KV offload requires a BF16 main SFA cache; sparse LI "
                "C8 is supported only for the device-resident indexer cache."
            )
        self.token_size_bytes_k = kv_head_num * head_dim_k * dtype.itemsize
        self.token_size_bytes_v = kv_head_num * head_dim_v * dtype.itemsize
        # 延迟初始化场景：据实际缓冲反推 token/块容量并校验一致。
        if getattr(self, "_d2h_state_ready", False):
            source_token_capacities = {
                tensor.numel() * tensor.element_size() // token_bytes
                for tensors, token_bytes in (
                    (self.topk_buffers_k, self.token_size_bytes_k),
                    (self.topk_buffers_v, self.token_size_bytes_v),
                )
                for tensor in tensors
            }
            if len(source_token_capacities) != 1:
                raise RuntimeError(
                    f"delayed D2H resident K/V buffers have inconsistent "
                    f"token capacities: {sorted(source_token_capacities)}"
                )
            self.d2h_source_token_capacity = next(iter(source_token_capacities))
            if self.tp_rank == 0:
                host_block_capacities = {int(tensor.shape[0]) for tensor in (*self.k_caches_cpu, *self.v_caches_cpu)}
                if host_block_capacities != {self.d2h_host_num_blocks}:
                    raise RuntimeError(
                        "delayed D2H host K/V block capacity does not match kv_cache_config: "
                        f"actual={sorted(host_block_capacities)}, "
                        f"configured={self.d2h_host_num_blocks}"
                    )
        # topk_buffer_size 必须按块对齐，便于整块寻址。
        if self.topk_buffer_size % self.block_size != 0:
            raise ValueError(
                "Sparse KV offload topk_buffer_size must be divisible by "
                f"block_size, got {self.topk_buffer_size} and {self.block_size}"
            )

        # D2H descriptors commit newly produced KV into the shared host pool.
        # Both prefill (colocate debug only, gated by keep_device_kv_cache)
        # and decode can produce up to max_num_tokens rows.
        # D2H 描述符容量按 prefill+decode 两倍 token 上限预分配。
        d2h_descriptor_rows = self.max_num_tokens * 2
        device = self.topk_buffers_k[0].device
        self.d2h_src_ptrs_npu = torch.empty(d2h_descriptor_rows, dtype=torch.int64, device=device)
        self.d2h_dst_ptrs_npu = torch.empty(d2h_descriptor_rows, dtype=torch.int64, device=device)
        self.d2h_lengths_npu = torch.empty(d2h_descriptor_rows, dtype=torch.int32, device=device)
        # 融合模式额外创建保存/规划流与状态张量。
        if self.use_fused_overlap:
            self.current_kv_save_stream = torch_npu.npu.Stream()
            self.fused_plan_stream = torch_npu.npu.Stream()
            self.fused_plan_metadata_npu = torch.zeros(
                1 + self.max_num_topk_rows,
                dtype=torch.int32,
                device=device,
            )
            self.fused_plan_status_npu = self.fused_plan_metadata_npu[:1]
            self.fused_plan_current_linear_slots_npu = self.fused_plan_metadata_npu[1:]
            self.current_kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # 单批描述符数量标量与 decode token 的行索引。
        self.d2h_size_npu = torch.empty(1, dtype=torch.int32, device=device)
        self.d2h_token_indices_npu = torch.arange(self.max_num_tokens, dtype=torch.int64, device=device)

        # Base addresses of the device resident rows, shared by sparse_copy
        # descriptor assembly and the delayed D2H pipeline.
        # 记录设备热行的基址，供描述符拼装与延迟 D2H 复用。
        self.addr_k_bases: list[int] = [t.data_ptr() for t in self.topk_buffers_k]
        self.addr_v_bases: list[int] = [t.data_ptr() for t in self.topk_buffers_v]
        # Broadcast the shared host KV pool bases and shapes.
        # 准备广播 TP0 主机池的 GVA 基址、块字节与形状。
        self.gvas_k_bases: list[int] = []
        self.gvas_v_bases: list[int] = []
        # RD2H consumers need byte strides for each TP-shared host KV block.
        # 中文：RD2H 消费端需要每个 TP 共享 host KV block 的字节跨度，用于地址换算。
        self.cpu_block_lens: list[tuple[int, int]] = []
        gvas_k_tensor = torch.zeros([self.num_layers], dtype=torch.int64, device="npu")
        gvas_v_tensor = torch.zeros([self.num_layers], dtype=torch.int64, device="npu")
        cpu_block_lens_tensor = torch.zeros([self.num_layers, 2], dtype=torch.int64, device="npu")
        shape_k_tensor = torch.zeros([4], dtype=torch.int64, device="npu")
        shape_v_tensor = torch.zeros([4], dtype=torch.int64, device="npu")
        # TP0 填入各层主机池指针与每块字节数。
        if self.tp_rank == 0:
            for layer_id in range(self.num_layers):
                k_cpu = self.k_caches_cpu[layer_id]
                v_cpu = self.v_caches_cpu[layer_id]
                gvas_k_tensor[layer_id] = k_cpu.data_ptr()
                gvas_v_tensor[layer_id] = v_cpu.data_ptr()
                cpu_block_lens_tensor[layer_id, 0] = (
                    k_cpu.numel() * k_cpu.element_size() // self.kv_cache_config.num_blocks
                )
                cpu_block_lens_tensor[layer_id, 1] = (
                    v_cpu.numel() * v_cpu.element_size() // self.kv_cache_config.num_blocks
                )
            shape_k_tensor.copy_(torch.tensor(self.k_caches_cpu[0].shape, dtype=torch.int64, device="npu"))
            shape_v_tensor.copy_(torch.tensor(self.v_caches_cpu[0].shape, dtype=torch.int64, device="npu"))
        # 广播五组元数据，非 TP0 据此恢复主机池视图。
        self.tp_group.broadcast(gvas_k_tensor, src=0)
        self.tp_group.broadcast(gvas_v_tensor, src=0)
        self.tp_group.broadcast(cpu_block_lens_tensor, src=0)
        self.tp_group.broadcast(shape_k_tensor, src=0)
        self.tp_group.broadcast(shape_v_tensor, src=0)
        # 缓存 Python 侧的 GVA 基址与块字节，避免后续反复从设备读。
        for layer_id in range(self.num_layers):
            self.gvas_k_bases.append(gvas_k_tensor[layer_id].item())
            self.gvas_v_bases.append(gvas_v_tensor[layer_id].item())

            self.cpu_block_lens.append(
                (
                    cpu_block_lens_tensor[layer_id, 0].item(),
                    cpu_block_lens_tensor[layer_id, 1].item(),
                )
            )

        # 非 TP0 用自定义算子把广播来的地址还原为 bf16 视图。
        if self.tp_rank != 0:
            cpu_k_shape = [int(x) for x in shape_k_tensor.tolist()]
            cpu_v_shape = [int(x) for x in shape_v_tensor.tolist()]
            self.k_caches_cpu = [self._restore_bfloat16_tensor(ptr, cpu_k_shape) for ptr in self.gvas_k_bases]
            self.v_caches_cpu = [self._restore_bfloat16_tensor(ptr, cpu_v_shape) for ptr in self.gvas_v_bases]
            logger.info(
                "[fused_overlap_offload][init] restored shared CPU KV views on "
                "tp_rank=%s layer_count=%s k_shape=%s v_shape=%s",
                self.tp_rank,
                self.num_layers,
                cpu_k_shape,
                cpu_v_shape,
            )
        # D2H 状态就绪时补齐描述符与执行态；Copy-SFA 模式再绑定 Host/Device 基址。
        if getattr(self, "_d2h_state_ready", False):
            self._allocate_d2h_descriptor_state(device)
            self._allocate_d2h_execution_state()
        if self.use_fused_copy_sfa:
            self._bind_copy_sfa_bases()

        # 初始化融合规划的 CPU 工作区。
        if self.use_fused_overlap:
            self._init_fused_overlap_planner()

    # 为融合 overlap 算子分配全部 pinned CPU 工作区并缓存其 data_ptr。
    def _init_fused_overlap_planner(self) -> None:
        """Allocate the CPU LRU workspace used by the overlap operator."""
        # 固定线程数并预热 OpenMP 团队。
        self.lru_workspace_threads = 8
        self._warmup_external_lru_planner_threads()
        # 每行 topk 索引，以及逐层的 slot→token 映射与 LRU 状态。
        self.lru_topk_indices_cpu = torch.empty(
            [self.max_num_topk_rows, self.topk],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_slot_to_token_cpu_list = [
            torch.full(
                [self.max_num_topk_rows, self.topk_buffer_size],
                -1,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        # 初始空闲槽序列（每行 0..topk_buffer_size-1）。
        self.lru_slots_cpu_list = [
            torch.arange(
                self.topk_buffer_size,
                dtype=torch.int32,
                device="cpu",
            )
            .view(1, -1)
            .repeat(self.max_num_topk_rows, 1)
            .pin_memory()
            for _ in range(self.num_layers)
        ]
        self.lru_current_slots_cpu = torch.empty(
            [self.max_num_topk_rows, self.topk],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_miss_count_cpu_list = [
            torch.empty(
                [self.max_num_topk_rows],
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_miss_tokens_cpu_list = [
            torch.empty(
                [self.max_num_topk_rows, self.topk],
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_miss_slots_cpu_list = [
            torch.empty(
                [self.max_num_topk_rows, self.topk],
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        # 请求身份、稳定前缀、可见长度与上次 owner 记录。
        self.lru_req_ids_cpu = torch.empty([self.max_num_topk_rows], dtype=torch.int64, device="cpu", pin_memory=True)
        self.lru_stable_prefix_lens_cpu = torch.empty(
            [self.max_num_topk_rows],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_last_req_ids_cpu_list = [
            torch.full(
                [self.max_num_topk_rows],
                -1,
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_visible_seq_lens_cpu = torch.empty(
            [self.max_num_topk_rows],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

        # 每线程的临时标记/位置/槽位工作区，避免算子内部分配。
        self.lru_token_mark_workspace = torch.zeros(
            [self.lru_workspace_threads, self.max_model_len],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_token_pos_workspace = torch.full(
            [self.lru_workspace_threads, self.max_model_len],
            -1,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_slot_workspace = torch.empty(
            [self.lru_workspace_threads, self.topk_buffer_size * 3],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_miss_position_workspace = torch.empty(
            [self.lru_workspace_threads, self.topk],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_epochs = torch.zeros(
            [self.lru_workspace_threads],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        # 输出的物理行映射（3 倍行数用于中间结果）。
        self.lru_physical_row_workspace = torch.empty(
            [self.max_num_topk_rows * 3],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

        # 把各工作区地址缓存为整数，供 C++ 算子直接按指针访问。
        self.lru_req_ids_ptr = self.lru_req_ids_cpu.data_ptr()
        self.lru_stable_prefix_lens_ptr = self.lru_stable_prefix_lens_cpu.data_ptr()
        self.lru_last_req_ids_ptrs = [
            lru_last_req_ids_cpu.data_ptr() for lru_last_req_ids_cpu in self.lru_last_req_ids_cpu_list
        ]
        self.lru_visible_seq_lens_ptr = self.lru_visible_seq_lens_cpu.data_ptr()
        self.lru_topk_indices_ptr = self.lru_topk_indices_cpu.data_ptr()
        self.lru_slot_to_token_ptrs = [
            lru_slot_to_token_cpu.data_ptr() for lru_slot_to_token_cpu in self.lru_slot_to_token_cpu_list
        ]
        self.lru_slots_ptrs = [lru_slots_cpu.data_ptr() for lru_slots_cpu in self.lru_slots_cpu_list]
        self.lru_current_slots_ptr = self.lru_current_slots_cpu.data_ptr()
        self.lru_miss_count_ptrs = [
            lru_miss_count_cpu.data_ptr() for lru_miss_count_cpu in self.lru_miss_count_cpu_list
        ]
        self.lru_miss_tokens_ptrs = [
            lru_miss_tokens_cpu.data_ptr() for lru_miss_tokens_cpu in self.lru_miss_tokens_cpu_list
        ]
        self.lru_miss_slots_ptrs = [
            lru_miss_slots_cpu.data_ptr() for lru_miss_slots_cpu in self.lru_miss_slots_cpu_list
        ]
        self.lru_token_mark_workspace_ptr = self.lru_token_mark_workspace.data_ptr()
        self.lru_token_pos_workspace_ptr = self.lru_token_pos_workspace.data_ptr()
        self.lru_slot_workspace_ptr = self.lru_slot_workspace.data_ptr()
        self.lru_miss_position_workspace_ptr = self.lru_miss_position_workspace.data_ptr()
        self.lru_epochs_ptr = self.lru_epochs.data_ptr()
        self.lru_physical_row_workspace_ptr = self.lru_physical_row_workspace.data_ptr()

    # 每层绑定 Host 与 Device 的 K/V 基址，供 eager 前缀回滚时的尾块恢复。
    def _bind_copy_sfa_bases(self) -> None:
        """Pin host/device row bases used by eager prefix-rollback tail restore."""
        if not self.k_caches_cpu or not self.topk_buffers_k:
            raise RuntimeError("fused_copy_sfa tail restore requires host and device KV bases")
        # 预分配描述符缓冲，容量按最大请求数放大。
        device = self.topk_buffers_k[0].device
        descriptor_rows = 4 * (self.max_num_reqs + 2)
        self.copy_sfa_copy_src = torch.empty(descriptor_rows, dtype=torch.int64, device=device)
        self.copy_sfa_copy_dst = torch.empty_like(self.copy_sfa_copy_src)
        self.copy_sfa_host_bases = []
        self.copy_sfa_device_bases = []
        # 每层把 K/V 基址打包成 2×1 设备张量，便于与 offset 广播相加。
        for layer_id in range(len(self.topk_buffers_k)):
            self.copy_sfa_host_bases.append(
                torch.tensor(
                    [self.k_caches_cpu[layer_id].data_ptr(), self.v_caches_cpu[layer_id].data_ptr()],
                    dtype=torch.int64,
                    device=device,
                ).view(2, 1)
            )
            self.copy_sfa_device_bases.append(
                torch.tensor(
                    [self.topk_buffers_k[layer_id].data_ptr(), self.topk_buffers_v[layer_id].data_ptr()],
                    dtype=torch.int64,
                    device=device,
                ).view(2, 1)
            )

    # 前缀回滚跨越热区边界后，按 block table 从主机池整块恢复较短的稀疏行。
    def dense_fill_copy_sfa_rows(
        self,
        dense_fills: dict[int, tuple[int, int]],
        *,
        block_size: int,
        block_table: np.ndarray | torch.Tensor,
    ) -> None:
        """Restore whole short rows from the host pool after prefix rollback.

        A rollback across the hot boundary leaves a sparse-layout row under a
        dense (-3) reader. Restore it using the input batch's block table
        (a CPU mirror in V1 or a device tensor in V2) and block size, outside
        graph capture at metadata-build time. Host and device bases are bound
        during cache registration.
        """
        # 由缓冲形状推出热区每行槽数与单 token 字节。
        topk_k = self.topk_buffers_k[0]
        stride_tokens = topk_k.shape[1]
        token_bytes = torch.tensor(
            [
                [topk_k.element_size() * topk_k.shape[-1]],
                [self.topk_buffers_v[0].element_size() * self.topk_buffers_v[0].shape[-1]],
            ],
            dtype=torch.int64,
            device=topk_k.device,
        )
        # 预计算整块字节，后续把块偏移换算成字节偏移。
        block_bytes = token_bytes * block_size
        # 逐个待填充槽位计算源（主机池）与目的（设备热行）的块偏移。
        for slot, (row, computed) in dense_fills.items():
            nblocks = (computed + block_size - 1) // block_size
            # block table 可能是 V1 的 CPU 镜像或 V2 的设备张量，分别计算源偏移。
            if isinstance(block_table, torch.Tensor):
                if block_table.device != topk_k.device:
                    raise ValueError("Tensor block table must be on the same device as the top-k buffers")
                # block_bytes is a dimensioned int64 tensor, not a Python scalar.
                # The product is int64 before adding the host base, including offsets above 2 GiB.
                # 中文：block_bytes 是带维度的 int64 张量而非 Python 标量；先做 int64
                # 乘法再加 host 基址，保证超过 2 GiB 的偏移也不会溢出。
                src_offsets = block_table[row, :nblocks].view(1, -1) * block_bytes
            else:
                src_tokens = torch.tensor(
                    [int(block_table[row, b]) * block_size for b in range(nblocks)], dtype=torch.int64
                ).to(topk_k.device)
                src_offsets = src_tokens.view(1, -1) * token_bytes
            # 最后一块按实际 computed 截断，其余整块。
            lengths = torch.clamp(
                torch.arange(nblocks, dtype=torch.int64, device=topk_k.device) * (-block_size) + computed,
                min=0,
                max=block_size,
            )
            dst_block_tokens = torch.arange(nblocks, dtype=torch.int64, device=topk_k.device) * block_size
            dst_offsets = (slot * stride_tokens + dst_block_tokens.view(1, -1).expand(2, -1)) * token_bytes
            # Byte offsets need int64, but sparse_copy reads int32 lengths.
            # Passing int64 silently turns every second length into zero.
            # 描述符长度须为 int32，int64 会被算子按两段解析为零。
            lengths_bytes = (lengths.view(1, -1).expand(2, -1) * token_bytes).to(torch.int32)
            count = torch.full((1,), 2 * nblocks, dtype=torch.int32, device=topk_k.device)
            # 每层用 Host 源偏移与 Device 目的偏移加上基址后提交拷贝。
            for host_bases, device_bases in zip(self.copy_sfa_host_bases, self.copy_sfa_device_bases):
                sources = (src_offsets + host_bases).reshape(-1)
                destinations = (dst_offsets + device_bases).reshape(-1)
                self.copy_sfa_kv(sources, destinations, lengths_bytes.reshape(-1), count)

    # 前缀回滚时，按 metadata 中冻结的尾块描述符逐层重放 H2D 拷贝。
    def restore_copy_sfa_tails(self, metadata) -> None:
        """Copy the current tail descriptors for every layer. Used on prefix rollback."""
        # 描述符缺省说明本批无需恢复，直接返回。
        src_off = getattr(metadata, "copy_sfa_copy_src_offsets", None)
        dst_off = getattr(metadata, "copy_sfa_copy_dst_offsets", None)
        lengths = getattr(metadata, "copy_sfa_copy_lengths", None)
        count = getattr(metadata, "copy_sfa_copy_count", None)
        if src_off is None or dst_off is None or lengths is None or count is None:
            return
        if not getattr(self, "copy_sfa_host_bases", None):
            raise RuntimeError("fused_copy_sfa KV base addresses must be bound before tail restore")
        # 用已绑定的基址把相对偏移还原为绝对地址，再逐层提交。
        n = src_off.numel()
        for host_bases, device_bases in zip(self.copy_sfa_host_bases, self.copy_sfa_device_bases):
            torch.add(src_off.view(2, -1), host_bases, out=self.copy_sfa_copy_src[:n].view(2, -1))
            torch.add(dst_off.view(2, -1), device_bases, out=self.copy_sfa_copy_dst[:n].view(2, -1))
            self.copy_sfa_kv(self.copy_sfa_copy_src[:n], self.copy_sfa_copy_dst[:n], lengths, count)

    # 在当前计算流上提交一批有界描述符拷贝，非零返回码视为失败。
    def copy_sfa_kv(self, sources, destinations, lengths, count) -> None:
        """Enqueue bounded descriptor copies on the current compute stream."""
        result = offload.sparse_copy(sources, destinations, lengths, count, sources.device)
        if result not in (None, 0):
            raise RuntimeError(f"memfabric fused_copy_sfa tail H2D failed with result={result}")

    # 把新产生的 KV 写入主机池：解码在融合模式下走侧流，prefill 走当前流。
    def offload_new_kv(
        self,
        layer_name: str,
        slot_mapping: torch.Tensor,
        k_cache_cpu: torch.Tensor | None,
        v_cache_cpu: torch.Tensor | None,
        k_cache_npu: torch.Tensor | None,
        v_cache_npu: torch.Tensor | None,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        has_prefill: bool = False,
        capturing: bool = False,
    ) -> None:
        if not has_prefill and k is not None and v is not None and self.use_fused_overlap:
            layer_id = self._get_offload_layer_id(layer_name)
            # 缓存本层当前 decode K/V，供后续注入 selection。
            self.current_kv_by_layer[layer_id] = (k, v)
        # 仅 TP0、融合模式、图捕获中的 decode 才切换到旁路保存流。
        use_side_stream = self.tp_rank == 0 and self.use_fused_overlap and capturing and not has_prefill
        if not use_side_stream:
            self._offload_new_kv_on_current_stream(
                slot_mapping,
                k_cache_cpu,
                v_cache_cpu,
                k_cache_npu,
                v_cache_npu,
                k,
                v,
                has_prefill,
            )
            return

        # 用事件把当前流与保存流串起来，保证保存流读到已就绪的 K/V。
        current_kv_ready = torch_npu.npu.current_stream().record_event()
        with torch_npu.npu.stream(self.current_kv_save_stream):
            self.current_kv_save_stream.wait_event(current_kv_ready)
            self._offload_new_kv_on_current_stream(
                slot_mapping,
                k_cache_cpu,
                v_cache_cpu,
                k_cache_npu,
                v_cache_npu,
                k,
                v,
                has_prefill,
            )

    # 在调用方选定的流上执行真正的 D2H：组装描述符并调用 sparse_copy。
    def _offload_new_kv_on_current_stream(
        self,
        slot_mapping: torch.Tensor,
        k_cache_cpu: torch.Tensor | None,
        v_cache_cpu: torch.Tensor | None,
        # 中文：prefill（仅 colocate 调试）时 cache_npu[slot] -> cache_cpu[slot]
        k_cache_npu: torch.Tensor | None,  # prefill (colocate debug only): cache_npu[slot] -> cache_cpu[slot]
        v_cache_npu: torch.Tensor | None,  # prefill (colocate debug only): cache_npu[slot] -> cache_cpu[slot]
        # 中文：decode 时 k/v -> cache_cpu[slot]
        k: torch.Tensor | None,  # decode: k/v -> cache_cpu[slot]
        v: torch.Tensor | None,  # decode: k/v -> cache_cpu[slot]
        has_prefill: bool = False,
        capturing: bool = False,
    ) -> None:
        # prefill 路径（设备分页缓存 → 主机池）仅在单机 PD 共置调试时存在。
        # the has_prefill path (NPU paged cache -> CPU pool D2H) only exists
        # for single-node PD-colocate debug.
        if self.tp_rank != 0:
            # 只有 TP0 写主机池：decode K/V 在 TP 间复制，PD pull 从各 rank 填充不相交部分。
            # Decode-produced K/V is replicated across TP ranks, so TP0 alone
            # writes new decode tokens. PD pull fills disjoint parts of this
            # shared pool from all TP ranks through the broadcast GVA.
            return
        if k_cache_cpu is None or v_cache_cpu is None:
            raise RuntimeError("Sparse KV offload TP0 CPU cache is not registered")
        if has_prefill and not self.sparse_kv_offload_config.keep_device_kv_cache:
            raise RuntimeError(
                "Sparse KV offload prefill offload requires "
                "keep_device_kv_cache=True; a PD-disaggregated decode node "
                "never stages prefill KV in an NPU paged cache"
            )

        if has_prefill:
            if k_cache_npu is None or v_cache_npu is None:
                raise ValueError("prefill offload requires NPU paged K/V caches")
            device = k_cache_npu.device
        else:
            if k is None or v is None:
                raise ValueError("decode offload requires current-token K/V")
            device = k.device

        # 归一化 slot 为 int64，并校验不超过描述符容量。
        slots = slot_mapping.reshape(-1).to(device=device, dtype=torch.int64)
        token_count = slots.numel()
        if token_count > self.max_num_tokens:
            raise ValueError(
                "Sparse KV offload rows exceed D2H descriptor capacity, "
                f"got {token_count}, capacity={self.max_num_tokens}"
            )

        # 由 CPU 池字节换算可容纳的 token 数，K/V 必须一致。
        num_k_slots = k_cache_cpu.numel() * k_cache_cpu.element_size() // self.token_size_bytes_k
        num_v_slots = v_cache_cpu.numel() * v_cache_cpu.element_size() // self.token_size_bytes_v
        if num_k_slots != num_v_slots or num_k_slots <= 0:
            raise ValueError(
                f"Sparse KV offload CPU K/V pools have incompatible token capacities: k={num_k_slots}, v={num_v_slots}"
            )
        # 越界 slot 用长度 0 屏蔽，避免写到池外。
        valid = (slots >= 0) & (slots < num_k_slots)
        safe_slots = slots.clamp(min=0, max=num_k_slots - 1)

        # prefill 取设备分页缓存基址；decode 取当前 token 张量行基址。
        if has_prefill:
            assert k_cache_npu is not None and v_cache_npu is not None
            src_k = int(k_cache_npu.data_ptr()) + safe_slots * self.token_size_bytes_k
            src_v = int(v_cache_npu.data_ptr()) + safe_slots * self.token_size_bytes_v
        else:
            assert k is not None and v is not None
            k_rows = k.reshape(-1, self.token_size_bytes_k // k.element_size())
            v_rows = v.reshape(-1, self.token_size_bytes_v // v.element_size())
            if k_rows.shape[0] != token_count or v_rows.shape[0] != token_count:
                raise ValueError("decode K/V row counts must match slot_mapping")
            if not k_rows.is_contiguous():
                k_rows = k_rows.contiguous()
            if not v_rows.is_contiguous():
                v_rows = v_rows.contiguous()
            token_indices = self.d2h_token_indices_npu[:token_count]
            src_k = int(k_rows.data_ptr()) + token_indices * self.token_size_bytes_k
            src_v = int(v_rows.data_ptr()) + token_indices * self.token_size_bytes_v

        # 目的地址统一由主机池基址加 slot 偏移得到。
        dst_k = int(k_cache_cpu.data_ptr()) + safe_slots * self.token_size_bytes_k
        dst_v = int(v_cache_cpu.data_ptr()) + safe_slots * self.token_size_bytes_v
        # 前一半描述符写 K、后一半写 V，并填充长度与数量。
        self.d2h_src_ptrs_npu[:token_count].copy_(src_k)
        self.d2h_src_ptrs_npu[token_count : 2 * token_count].copy_(src_v)
        self.d2h_dst_ptrs_npu[:token_count].copy_(dst_k)
        self.d2h_dst_ptrs_npu[token_count : 2 * token_count].copy_(dst_v)
        self.d2h_lengths_npu[:token_count].fill_(self.token_size_bytes_k)
        self.d2h_lengths_npu[token_count : 2 * token_count].fill_(self.token_size_bytes_v)
        self.d2h_lengths_npu[:token_count].masked_fill_(~valid, 0)
        self.d2h_lengths_npu[token_count : 2 * token_count].masked_fill_(~valid, 0)
        self.d2h_size_npu.fill_(2 * token_count)

        # 提交批量 sparse_copy，非零返回码视为失败。
        result = offload.sparse_copy(
            self.d2h_src_ptrs_npu,
            self.d2h_dst_ptrs_npu,
            self.d2h_lengths_npu,
            self.d2h_size_npu,
            device,
        )
        if result not in (None, 0):
            raise RuntimeError(f"memfabric D2H sparse_copy failed with result={result}")

    # 为当前层运行外部 LRU 规划器，生成/复用成员映射计划并广播给各 rank。
    def prepare_fused_overlap_external_plan(
        self,
        layer_name: str,
        num_tokens: int,
        topk_indices_npu: torch.Tensor,
        req_ids_npu: torch.Tensor,
        stable_prefix_lens_npu: torch.Tensor,
        visible_seq_lens_npu: torch.Tensor,
        selection_membership_map: torch.Tensor,
        capturing: bool = False,
        skip_topk: bool = False,
    ) -> bool:
        # 先做形状/类型校验，再定位计划在成员映射中的列区间。
        self._validate_fused_overlap_external_plan_inputs(
            num_tokens,
            topk_indices_npu,
            req_ids_npu,
            stable_prefix_lens_npu,
            visible_seq_lens_npu,
            selection_membership_map,
        )
        layer_id = self._get_offload_layer_id(layer_name)
        # 计划区从控制区偏移减去 topk 处开始，长度覆盖控制区。
        plan_start = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - self.topk
        plan_storage = selection_membership_map[
            :num_tokens,
            plan_start:FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS,
        ]
        encoded_plan_stride = selection_membership_map.stride(0)

        # 若后续层复用同批 topk，可直接拷贝首层计划，避免重复规划。
        owner_layer_id = self.fused_overlap_plan_owner_layer_id
        owner_map = self.fused_overlap_plan_membership_map
        can_reuse_owner_plan = (
            skip_topk
            and owner_layer_id is not None
            and layer_id > owner_layer_id
            and self.fused_overlap_plan_topk == self.topk
            and self.fused_overlap_plan_num_tokens == num_tokens
            and owner_map is not None
        )
        if can_reuse_owner_plan:
            assert owner_map is not None
            # 映射地址不同则复制首层计划，捕获态下先等规划流。
            if selection_membership_map.data_ptr() != owner_map.data_ptr():
                if capturing:
                    torch_npu.npu.current_stream().wait_stream(self.fused_plan_stream)
                plan_storage.copy_(
                    owner_map[:num_tokens, plan_start:FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS],
                    non_blocking=capturing,
                )
            return True

        # 规划器在 TP0 CPU 上运行；enqueue 版本用于 graph 捕获。
        def run_planner(enqueue: bool) -> None:
            sparse_kv_ops = _sparse_kv_ops()
            planner = (
                sparse_kv_ops.sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows
                if enqueue
                else sparse_kv_ops.sparse_kv_lru_resident_compact_with_plan_stable_rows
            )
            planner(
                self.lru_req_ids_ptr,
                self.lru_last_req_ids_ptrs[layer_id],
                self.lru_topk_indices_ptr,
                self.lru_stable_prefix_lens_ptr,
                self.lru_slot_to_token_ptrs[layer_id],
                self.lru_slots_ptrs[layer_id],
                self.lru_current_slots_ptr,
                self.lru_miss_count_ptrs[layer_id],
                self.lru_miss_tokens_ptrs[layer_id],
                self.lru_miss_slots_ptrs[layer_id],
                self.lru_token_mark_workspace_ptr,
                self.lru_token_pos_workspace_ptr,
                self.lru_slot_workspace_ptr,
                self.lru_miss_position_workspace_ptr,
                self.lru_epochs_ptr,
                self.lru_physical_row_workspace_ptr,
                self.max_num_topk_rows,
                plan_storage.data_ptr(),
                encoded_plan_stride,
                num_tokens,
                self.topk,
                self.topk_buffer_size,
                self.max_model_len,
                self.lru_workspace_threads,
                self.lru_workspace_threads,
                self.lru_visible_seq_lens_ptr,
            )

        # 捕获态走独立规划流并广播元数据，避免阻塞主图。
        if capturing:
            plan_inputs_ready = torch_npu.npu.current_stream().record_event()
            with torch_npu.npu.stream(self.fused_plan_stream):
                self.fused_plan_stream.wait_event(plan_inputs_ready)
                if self.tp_rank == 0:
                    self.lru_topk_indices_cpu[:num_tokens].copy_(topk_indices_npu, non_blocking=True)
                    self.lru_req_ids_cpu[:num_tokens].copy_(req_ids_npu, non_blocking=True)
                    self.lru_stable_prefix_lens_cpu[:num_tokens].copy_(stable_prefix_lens_npu, non_blocking=True)
                    self.lru_visible_seq_lens_cpu[:num_tokens].copy_(visible_seq_lens_npu, non_blocking=True)
                    run_planner(enqueue=True)
                    self.fused_plan_current_linear_slots_npu[:num_tokens].copy_(
                        self.lru_physical_row_workspace[
                            self.max_num_topk_rows * 2 : self.max_num_topk_rows * 2 + num_tokens
                        ],
                        non_blocking=True,
                    )
                self.tp_group.broadcast(self.fused_plan_metadata_npu, src=0)
            self.fused_overlap_plan_owner_layer_id = layer_id
            self.fused_overlap_plan_topk = self.topk
            self.fused_overlap_plan_num_tokens = num_tokens
            self.fused_overlap_plan_membership_map = selection_membership_map
            return True

        # 非捕获态在 TP0 同步执行，用状态张量把异常传导给其余 rank。
        planner_error = None
        if self.tp_rank == 0:
            self.fused_plan_status_npu.zero_()
            try:
                self.lru_topk_indices_cpu[:num_tokens].copy_(topk_indices_npu)
                self.lru_req_ids_cpu[:num_tokens].copy_(req_ids_npu)
                self.lru_stable_prefix_lens_cpu[:num_tokens].copy_(stable_prefix_lens_npu)
                self.lru_visible_seq_lens_cpu[:num_tokens].copy_(visible_seq_lens_npu)
                run_planner(enqueue=False)
                self.fused_plan_current_linear_slots_npu[:num_tokens].copy_(
                    self.lru_physical_row_workspace[
                        self.max_num_topk_rows * 2 : self.max_num_topk_rows * 2 + num_tokens
                    ]
                )
            except Exception as exc:
                planner_error = exc
                self.fused_plan_status_npu.fill_(1)
        self.tp_group.broadcast(self.fused_plan_metadata_npu, src=0)
        # 任一 rank 读到失败标记即抛错，并附带 TP0 的异常信息。
        if int(self.fused_plan_status_npu.item()) != 0:
            detail = (
                f"{type(planner_error).__name__}: {planner_error}"
                if planner_error is not None
                else "TP0 external planner failed"
            )
            raise RuntimeError(
                f"SFA fused_overlap external planner failed: layer={layer_name}, tp_rank={self.tp_rank}, {detail}"
            ) from planner_error
        # 记录本批计划 owner，供后续层复用。
        self.fused_overlap_plan_owner_layer_id = layer_id
        self.fused_overlap_plan_topk = self.topk
        self.fused_overlap_plan_num_tokens = num_tokens
        self.fused_overlap_plan_membership_map = selection_membership_map
        return True

    # 校验外部计划输入：模式、行数、各张量形状及成员映射的 dtype/设备。
    def _validate_fused_overlap_external_plan_inputs(
        self,
        num_tokens: int,
        topk_indices_npu: torch.Tensor,
        req_ids_npu: torch.Tensor,
        stable_prefix_lens_npu: torch.Tensor,
        visible_seq_lens_npu: torch.Tensor,
        selection_membership_map: torch.Tensor,
    ) -> None:
        if not self.use_fused_overlap:
            raise RuntimeError("external FSA plan requires fused_overlap mode")
        if num_tokens <= 0 or num_tokens > self.max_num_topk_rows:
            raise ValueError(
                "external FSA plan rows exceed configured workspace: "
                f"num_tokens={num_tokens}, max_rows={self.max_num_topk_rows}"
            )
        expected_topk_shape = (num_tokens, self.topk)
        if tuple(topk_indices_npu.shape) != expected_topk_shape:
            raise ValueError(
                "external FSA plan requires flattened single-head TopK input: "
                f"expected={expected_topk_shape}, actual={tuple(topk_indices_npu.shape)}"
            )
        if tuple(req_ids_npu.shape) != (num_tokens,):
            raise ValueError(
                "external FSA plan requires one request id per logical row: "
                f"expected=({num_tokens},), actual={tuple(req_ids_npu.shape)}"
            )
        if tuple(stable_prefix_lens_npu.shape) != (num_tokens,):
            raise ValueError(
                "external FSA plan requires one stable prefix length per logical row: "
                f"expected=({num_tokens},), "
                f"actual={tuple(stable_prefix_lens_npu.shape)}"
            )
        if tuple(visible_seq_lens_npu.shape) != (num_tokens,):
            raise ValueError(
                "external FSA plan requires one visible KV length per logical row: "
                f"expected=({num_tokens},), "
                f"actual={tuple(visible_seq_lens_npu.shape)}"
            )
        # 成员映射必须是 CPU int16 且列数覆盖控制区。
        if (
            selection_membership_map.dim() != 2
            or selection_membership_map.shape[0] < num_tokens
            or selection_membership_map.shape[1] < FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS
            or selection_membership_map.dtype != torch.int16
            or selection_membership_map.device.type != "cpu"
        ):
            raise ValueError(
                "external FSA plan requires mapped CPU int16 membership storage: "
                f"min_shape=({num_tokens}, {FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS}), "
                f"actual_shape={tuple(selection_membership_map.shape)}, "
                f"dtype={selection_membership_map.dtype}, "
                f"device={selection_membership_map.device}"
            )

    # 把当前 decode 的 K/rope 按规划出的线性行号散射进 selection 缓冲。
    def inject_current_kv_into_selection(
        self,
        layer_name: str,
        num_tokens: int,
        selection_kv_cache: torch.Tensor,
        selection_k_rope: torch.Tensor,
        capturing: bool = False,
    ) -> None:
        layer_id = self._get_offload_layer_id(layer_name)
        # 取本层缓存的当前 K/V；缺失说明调用顺序或层注册有误。
        current_kv = self.current_kv_by_layer.get(layer_id)
        if current_kv is None:
            raise RuntimeError(f"current decode K/V is unavailable for fused layer {layer_name}")
        # 捕获态先等规划流产出线性槽位。
        if capturing:
            torch_npu.npu.current_stream().wait_stream(self.fused_plan_stream)
        current_k, current_rope = current_kv
        current_k = current_k.reshape(-1, selection_kv_cache.shape[-1])[:num_tokens]
        current_rope = current_rope.reshape(-1, selection_k_rope.shape[-1])[:num_tokens]
        # 线性槽位来自外部规划结果，作为 scatter 的行索引。
        linear_slots = self.fused_plan_current_linear_slots_npu[:num_tokens]
        indices = linear_slots.view(-1, 1)
        flat_kv = selection_kv_cache.reshape(-1, selection_kv_cache.shape[-1])
        flat_rope = selection_k_rope.reshape(-1, selection_k_rope.shape[-1])
        torch_npu.npu_scatter_nd_update_(flat_kv, indices, current_k)
        torch_npu.npu_scatter_nd_update_(flat_rope, indices, current_rope)

    # 捕获态下等待旁路保存流完成，保证主机池写入对主图可见。
    def wait_for_current_kv_writeback(self, capturing: bool = False) -> None:
        if self.use_fused_overlap and capturing and self.tp_rank == 0:
            torch_npu.npu.current_stream().wait_stream(self.current_kv_save_stream)

    # ===== Delayed batch D2H (merged 2026-10-22) =====
    # 找出唯一包含主机常驻 spec 的 KV cache group。
    @staticmethod
    def _infer_host_kv_cache_group_id(kv_cache_config: KVCacheConfig) -> int:
        host_group_ids = []
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            group_spec = get_group_layout(group)
            specs = (
                group_spec.kv_cache_specs.values() if isinstance(group_spec, UniformTypeKVCacheSpecs) else (group_spec,)
            )
            if any(getattr(spec, "store_on_host", False) for spec in specs):
                host_group_ids.append(group_id)
        # 必须恰好一个 Host group，否则主机池几何无法确定。
        if len(host_group_ids) != 1:
            raise ValueError(
                f"Sparse KV offload requires exactly one Host KV cache group, got group ids {host_group_ids}"
            )
        return host_group_ids[0]

    # 推导主机池几何并分配休眠态的延迟 D2H 控制结构。
    def _d2h_init_state(self) -> None:
        """Infer host-pool geometry and allocate the dormant D2H control state."""
        # 记录 Host group 与主机块总数，校验源/目的地址时使用。
        self.d2h_host_kv_cache_group_id = self._infer_host_kv_cache_group_id(self.kv_cache_config)
        self.d2h_host_num_blocks = self.kv_cache_config.num_blocks
        self._allocate_d2h_planner_state()
        self._d2h_state_ready = True

    # 分配延迟 D2H 的 CPU 规划表：每请求一行，含活跃/代数/源/目的/目标前缀字段。
    def _allocate_d2h_planner_state(self) -> None:
        """Allocate the dormant CPU control state for delayed D2H."""
        # 容量为最大请求数加两行余量。
        capacity = self.max_num_reqs + 2
        self.d2h_capacity = capacity
        # 槽位 owner 代数（区分请求孵化）与稳定前缀长度。
        self.d2h_owner_generations_cpu = np.full(
            capacity,
            D2H_INVALID_GENERATION,
            dtype=np.int64,
        )
        self.d2h_stable_prefixes_cpu = np.zeros(capacity, dtype=np.int64)
        # pinned 计划表按字段分行；再暴露 numpy 视图供 CPU 侧读写。
        self.d2h_plan_host = torch.zeros(
            (D2H_PLAN_FIELD_COUNT, capacity),
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self.d2h_inflight_active_host = self.d2h_plan_host[D2H_PLAN_ACTIVE_ROW]
        self.d2h_inflight_generations_host = self.d2h_plan_host[D2H_PLAN_GENERATION_ROW]
        self.d2h_inflight_source_slots_host = self.d2h_plan_host[D2H_PLAN_SOURCE_SLOT_ROW]
        self.d2h_inflight_destination_slots_host = self.d2h_plan_host[D2H_PLAN_DESTINATION_SLOT_ROW]
        self.d2h_inflight_target_prefixes_host = self.d2h_plan_host[D2H_PLAN_TARGET_PREFIX_ROW]
        self.d2h_inflight_generations_host.fill_(D2H_INVALID_GENERATION)
        # 各字段再取 numpy 视图，规划时避免重复转换。
        self.d2h_inflight_active_cpu = self.d2h_inflight_active_host.numpy()
        self.d2h_inflight_generations_cpu = self.d2h_inflight_generations_host.numpy()
        self.d2h_inflight_source_slots_cpu = self.d2h_inflight_source_slots_host.numpy()
        self.d2h_inflight_destination_slots_cpu = self.d2h_inflight_destination_slots_host.numpy()
        self.d2h_inflight_target_prefixes_cpu = self.d2h_inflight_target_prefixes_host.numpy()
        # 紧凑源/目的槽位：只放活跃请求，供设备侧描述符展开。
        self.d2h_compact_source_slots_host = torch.empty(
            capacity,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self.d2h_compact_destination_slots_host = torch.empty(
            capacity,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self.d2h_compact_source_slots_cpu = self.d2h_compact_source_slots_host.numpy()
        self.d2h_compact_destination_slots_cpu = self.d2h_compact_destination_slots_host.numpy()
        # 批次级状态：活跃计数、是否已规划/已提交、当前批代数与下一个代数。
        self.d2h_inflight_active_count = 0
        self.d2h_inflight_batch_active = False
        self.d2h_inflight_launched = False
        self.d2h_next_batch_epoch = 0
        self.d2h_inflight_batch_epoch = D2H_INVALID_EPOCH

    # 在设备上分配固定的请求计划表与全层 K/V 描述符缓冲（仅 TP0）。
    def _allocate_d2h_descriptor_state(self, device: torch.device) -> None:
        """Allocate one fixed request plan and its all-layer descriptors."""
        # 描述符只有 TP0 使用。
        if self.tp_rank != 0:
            return
        capacity = self.d2h_capacity
        # 设备副本计划表，字段行与 Host 版本对齐。
        self.d2h_plan_npu = torch.empty(
            (D2H_PLAN_FIELD_COUNT, capacity),
            dtype=torch.int64,
            device=device,
        )
        self.d2h_plan_active_npu = self.d2h_plan_npu[D2H_PLAN_ACTIVE_ROW]
        self.d2h_plan_generations_npu = self.d2h_plan_npu[D2H_PLAN_GENERATION_ROW]
        self.d2h_plan_source_slots_npu = self.d2h_plan_npu[D2H_PLAN_SOURCE_SLOT_ROW]
        self.d2h_plan_destination_slots_npu = self.d2h_plan_npu[D2H_PLAN_DESTINATION_SLOT_ROW]
        self.d2h_plan_target_prefixes_npu = self.d2h_plan_npu[D2H_PLAN_TARGET_PREFIX_ROW]

        # 描述符数上界 = 层数 × K/V × 容量。
        max_descriptor_count = self.num_layers * 2 * capacity
        # 源/目的地址、长度与偏移缓冲；末尾两项分别记录描述符数量。
        self.d2h_source_ptrs_npu = torch.empty(max_descriptor_count, dtype=torch.int64, device=device)
        self.d2h_destination_ptrs_npu = torch.empty(max_descriptor_count, dtype=torch.int64, device=device)
        self.d2h_block_lengths_npu = torch.empty(max_descriptor_count, dtype=torch.int32, device=device)
        self.d2h_address_offsets_npu = torch.empty(2 * capacity, dtype=torch.int64, device=device)
        self.d2h_compact_source_slots_npu = torch.empty(capacity, dtype=torch.int64, device=device)
        self.d2h_compact_destination_slots_npu = torch.empty(capacity, dtype=torch.int64, device=device)
        self.d2h_descriptor_count = 0
        self.d2h_descriptor_count_npu = torch.empty((1,), dtype=torch.int32, device=device)

        # 预计算每层源（设备热行）与目的（主机池）基址，形状 1×2×1 便于广播。
        source_bases = [[self.addr_k_bases[layer], self.addr_v_bases[layer]] for layer in range(self.num_layers)]
        destination_bases = [[self.gvas_k_bases[layer], self.gvas_v_bases[layer]] for layer in range(self.num_layers)]
        self.d2h_source_bases_npu = torch.tensor(source_bases, dtype=torch.int64, device=device).unsqueeze(-1)
        self.d2h_destination_bases_npu = torch.tensor(
            destination_bases,
            dtype=torch.int64,
            device=device,
        ).unsqueeze(-1)
        # 单 token 与整块的字节数，用于把槽位换算成地址偏移。
        self.d2h_token_bytes_npu = torch.tensor(
            [self.token_size_bytes_k, self.token_size_bytes_v],
            dtype=torch.int64,
            device=device,
        ).view(1, 2, 1)
        self.d2h_block_bytes_npu = torch.tensor(
            [
                self.block_size * self.token_size_bytes_k,
                self.block_size * self.token_size_bytes_v,
            ],
            dtype=torch.int64,
            device=device,
        ).view(1, 2, 1)

    # 分配 TP0 的 D2H 专用流与事件，管理单批的源就绪/完成同步。
    def _allocate_d2h_execution_state(self) -> None:
        """Allocate the minimal TP0 stream/event state for one D2H batch."""
        if self.tp_rank != 0:
            return
        runtime = torch_npu.npu
        self.d2h_stream = runtime.Stream()
        # 两个源就绪事件轮转使用，避免与上一批尚未消费的事件冲突。
        self.d2h_source_ready_events = tuple(runtime.Event() for _ in range(D2H_SOURCE_EVENT_COUNT))
        self.d2h_complete_event = runtime.Event()
        self.d2h_source_epoch = 0
        self.d2h_latest_source_event_slot: int | None = None

    # 在最终 KV 写入之后记录当前计算前沿，作为下一批 D2H 的源就绪事件。
    def record_d2h_source_ready(self) -> bool:
        """Record the latest real compute frontier after its final KV writer."""
        if self.tp_rank != 0:
            return False
        runtime = torch_npu.npu
        # 图捕获期间不能记录事件。
        if runtime.is_current_stream_capturing():
            raise RuntimeError("delayed D2H source-ready cannot be recorded during graph capture")
        # 轮转选择事件槽并推进代数。
        slot = self.d2h_source_epoch % D2H_SOURCE_EVENT_COUNT
        self.d2h_source_ready_events[slot].record(runtime.current_stream())
        self.d2h_latest_source_event_slot = slot
        self.d2h_source_epoch += 1
        return True

    # 把冻结的请求计划拷到设备，并展开成全层 K/V 绝对地址描述符。
    def prepare_d2h_descriptors(self) -> int:
        """Copy the frozen request plan and expand all-layer K/V addresses.

        The caller will place this method on the dedicated D2H stream. It
        deliberately does not launch ``sparse_copy``.
        """
        if self.tp_rank != 0:
            raise RuntimeError("Only TP0 owns delayed D2H descriptors")
        if not self.d2h_inflight_batch_active:
            raise RuntimeError("delayed D2H has no inflight request plan to expand")

        # 无活跃请求说明计划为空。
        active_count = self.d2h_inflight_active_count
        if active_count <= 0:
            raise RuntimeError("delayed D2H inflight request plan has no active requests")
        # 异步拷贝计划表与紧凑槽位到设备。
        self.d2h_plan_npu.copy_(self.d2h_plan_host, non_blocking=True)
        self.d2h_compact_source_slots_npu[:active_count].copy_(
            self.d2h_compact_source_slots_host[:active_count],
            non_blocking=True,
        )
        self.d2h_compact_destination_slots_npu[:active_count].copy_(
            self.d2h_compact_destination_slots_host[:active_count],
            non_blocking=True,
        )

        # 描述符按 层×K/V×活跃请求 展开。
        descriptor_count = self.num_layers * 2 * active_count
        source_ptrs = self.d2h_source_ptrs_npu[:descriptor_count].view(self.num_layers, 2, active_count)
        destination_ptrs = self.d2h_destination_ptrs_npu[:descriptor_count].view(
            self.num_layers,
            2,
            active_count,
        )
        lengths = self.d2h_block_lengths_npu[:descriptor_count].view(self.num_layers, 2, active_count)
        address_offsets = self.d2h_address_offsets_npu[: 2 * active_count].view(1, 2, active_count)

        # 源地址 = 设备热行基址 + 源槽 × 单 token 字节。
        torch.mul(
            self.d2h_compact_source_slots_npu[:active_count].view(1, 1, active_count),
            self.d2h_token_bytes_npu,
            out=address_offsets,
        )
        torch.add(
            self.d2h_source_bases_npu,
            address_offsets,
            out=source_ptrs,
        )
        # 目的地址 = 主机池基址 + 目的块槽 × 整块字节。
        torch.mul(
            self.d2h_compact_destination_slots_npu[:active_count].view(1, 1, active_count),
            self.d2h_block_bytes_npu,
            out=address_offsets,
        )
        torch.add(
            self.d2h_destination_bases_npu,
            address_offsets,
            out=destination_ptrs,
        )
        # 每个描述符拷贝整块字节。
        lengths.copy_(self.d2h_block_bytes_npu)
        self.d2h_descriptor_count = descriptor_count
        return descriptor_count

    # 在 TP0 专用 D2H 流上异步提交冻结批次，其余 rank 只标记已提交。
    def launch_d2h(self) -> bool:
        """Asynchronously launch the frozen full-block batch on TP0."""
        # 无活跃批次直接返回。
        if not self.d2h_inflight_batch_active:
            return False
        if self.d2h_inflight_launched:
            raise RuntimeError("delayed D2H inflight batch has already been launched")
        runtime = torch_npu.npu
        # 提交必须在图捕获之外。
        if runtime.is_current_stream_capturing():
            raise RuntimeError("delayed D2H launch must remain outside graph capture")
        # 非 TP0 共享同一份 Host 计划，但只做状态标记、不执行物理拷贝。
        if self.tp_rank != 0:
            # Every rank owns the same frozen Host plan. Non-TP0 ranks mark
            # that shared batch submitted but never issue the physical copy.
            # 中文：所有 rank 持有同一份冻结的 Host 计划；非 TP0 只把该共享批次
            # 标记为已提交，真正发起物理拷贝的只有 TP0。
            self.d2h_inflight_launched = True
            return False
        # 必须存在源就绪事件，否则说明记录顺序错误。
        source_slot = self.d2h_latest_source_event_slot
        if source_slot is None:
            raise RuntimeError("delayed D2H has no source-ready compute frontier")
        # 在 D2H 流上等待源事件、展开描述符并分块提交。
        with runtime.stream(self.d2h_stream):
            descriptor_count = self.prepare_d2h_descriptors()
            logger.info_once(
                "Delayed D2H pipeline active: first batch prepared with %d descriptors "
                "(subsequent batches log at DEBUG level)",
                descriptor_count,
            )
            logger.debug("Delayed D2H batch launched: %d descriptors", descriptor_count)
            self.d2h_stream.wait_event(self.d2h_source_ready_events[source_slot])
            # TODO: use an asynchronous SDMA copy API after its descriptor and
            # completion semantics are available; keep the existing MTE path
            # for the first implementation.
            # 分块提交以限制单次描述符数量；失败时打印诊断并抛出。
            try:
                for start in range(0, descriptor_count, D2H_COPY_CHUNK_SIZE):
                    end = min(start + D2H_COPY_CHUNK_SIZE, descriptor_count)
                    self.d2h_descriptor_count_npu.fill_(end - start)
                    result = offload.sparse_copy(
                        self.d2h_source_ptrs_npu[start:end],
                        self.d2h_destination_ptrs_npu[start:end],
                        self.d2h_block_lengths_npu[start:end],
                        self.d2h_descriptor_count_npu,
                        self.d2h_source_ptrs_npu.device,
                    )
                    if result not in (None, 0):
                        diagnostics = self._d2h_inflight_diagnostics()
                        logger.error("delayed D2H sparse_copy returned result=%s: %s", result, diagnostics)
                        raise RuntimeError(f"memfabric delayed D2H failed with result={result}; {diagnostics}")
            except Exception:
                logger.exception(
                    "delayed D2H sparse_copy submission failed: %s",
                    self._d2h_inflight_diagnostics(),
                )
                raise
            # 记录完成事件，供 retire 阶段同步。
            self.d2h_complete_event.record(self.d2h_stream)
        self.d2h_inflight_launched = True
        return True

    # 校验并推进匹配请求的稳定前缀，然后释放整批计划状态。
    def _consume_d2h_completion(self) -> int:
        """Advance matching owners and release the completed plan buffer."""
        if not self.d2h_inflight_batch_active:
            return 0
        if not self.d2h_inflight_launched:
            raise RuntimeError("delayed D2H cannot consume an unlaunched inflight batch")

        # 找出本批活跃请求。
        active = self.d2h_inflight_active_cpu != 0
        if not np.any(active):
            raise RuntimeError("delayed D2H inflight batch has no active requests")
        # 仅当 owner 代数仍匹配时才推进，避免槽位被复用后误更新。
        matching = active & (self.d2h_inflight_generations_cpu == self.d2h_owner_generations_cpu)
        if np.any(matching):
            # 目标前缀必须恰好是下一个块边界。
            expected = self.d2h_stable_prefixes_cpu[matching] + self.block_size
            targets = self.d2h_inflight_target_prefixes_cpu[matching]
            if np.any(targets != expected):
                raise RuntimeError("delayed D2H completion target is not the next stable block boundary")
            self.d2h_stable_prefixes_cpu[matching] = targets

        # 清空整批 inflight 字段并复位批次状态。
        self.d2h_inflight_active_cpu.fill(False)
        self.d2h_inflight_generations_cpu.fill(D2H_INVALID_GENERATION)
        self.d2h_inflight_source_slots_cpu.fill(0)
        self.d2h_inflight_destination_slots_cpu.fill(0)
        self.d2h_inflight_target_prefixes_cpu.fill(0)
        self.d2h_inflight_active_count = 0
        self.d2h_inflight_batch_active = False
        self.d2h_inflight_launched = False
        self.d2h_inflight_batch_epoch = D2H_INVALID_EPOCH
        return int(np.count_nonzero(matching))

    # TP=1 场景下等待 D2H 完成事件并消费该批结果。
    def retire_d2h_local(self) -> int:
        """Wait for and consume one TP=1 delayed D2H batch."""
        if self.tp_rank != 0:
            raise RuntimeError("Local delayed D2H retire is TP0-only")
        if self.tp_size != 1:
            raise RuntimeError("TP>1 delayed D2H retire requires the completion collective")
        if not self.d2h_inflight_batch_active:
            return 0
        if not self.d2h_inflight_launched:
            raise RuntimeError("delayed D2H cannot retire an unlaunched inflight batch")
        if torch_npu.npu.is_current_stream_capturing():
            raise RuntimeError("delayed D2H retire must remain outside graph capture")

        # 同步完成事件；失败时打印诊断并抛出。
        try:
            self.d2h_complete_event.synchronize()
        except Exception:
            logger.exception(
                "delayed D2H completion wait failed: %s",
                self._d2h_inflight_diagnostics(),
            )
            raise
        return self._consume_d2h_completion()

    # TP>1 场景：TP0 等待完成并广播批次代数，各 rank 一致地消费结果。
    def retire_d2h(self) -> int:
        """Retire one real batch after propagating TP0 D2H completion."""
        if self.tp_size == 1:
            return self.retire_d2h_local()
        if not self.d2h_inflight_batch_active:
            return 0
        if not self.d2h_inflight_launched:
            raise RuntimeError("delayed D2H cannot retire an unlaunched inflight batch")
        runtime = torch_npu.npu
        if runtime.is_current_stream_capturing():
            raise RuntimeError("delayed D2H retire must remain outside graph capture")

        # 记录本批代数用于完成校验。
        batch_epoch = self.d2h_inflight_batch_epoch
        if batch_epoch < 0:
            raise RuntimeError("delayed D2H inflight batch has no valid epoch")

        # TP0 等待完成；失败时代数置为失败哨兵。
        wait_error: Exception | None = None
        completion_epoch = batch_epoch
        if self.tp_rank == 0:
            try:
                self.d2h_complete_event.synchronize()
            except Exception as exc:
                wait_error = exc
                completion_epoch = D2H_FAILED_EPOCH
                logger.exception(
                    "delayed D2H TP0 completion wait failed: %s",
                    self._d2h_inflight_diagnostics(),
                )

        # Retire is already a Host-visible boundary. Broadcast the small Host
        # epoch directly so completion validation adds no NPU->CPU ``item()``
        # and no extra device stream dependency.
        # 直接广播 Host 侧代数，避免设备 item() 同步。
        received_epoch = self.tp_group.broadcast_object(
            completion_epoch if self.tp_rank == 0 else None,
            src=0,
        )
        # 失败或代数不一致都视为错误，防止跨批错配。
        if received_epoch == D2H_FAILED_EPOCH:
            raise RuntimeError(
                f"TP0 failed while waiting for delayed D2H completion; {self._d2h_inflight_diagnostics()}"
            ) from wait_error
        if received_epoch != batch_epoch:
            raise RuntimeError(
                "delayed D2H completion epoch does not match the local inflight batch: "
                f"received={received_epoch}, expected={batch_epoch}"
            )
        return self._consume_d2h_completion()

    # 把空闲主机槽位绑定到请求代数与稳定前缀，仅在旧 owner 的 DMA 完成后调用。
    def initialize_d2h_slots(
        self,
        pool_slots: np.ndarray,
        generations: np.ndarray,
        stable_prefixes: np.ndarray,
    ) -> None:
        """Bind idle D2H pool slots to request generations.

        Lifecycle integration must call this only after DMA using an older
        owner of the same slot has completed.
        """
        # 统一转 int64 并校验维度/范围/唯一性/前缀对齐。
        slots = np.asarray(pool_slots, dtype=np.int64)
        owners = np.asarray(generations, dtype=np.int64)
        prefixes = np.asarray(stable_prefixes, dtype=np.int64)
        if slots.ndim != 1 or owners.shape != slots.shape or prefixes.shape != slots.shape:
            raise ValueError("delayed D2H slot/generation/stable-prefix vectors must be 1-D and equal")
        if np.any((slots < 0) | (slots >= self.d2h_capacity)):
            raise ValueError("delayed D2H pool slot is outside the configured capacity")
        if np.unique(slots).size != slots.size:
            raise ValueError("delayed D2H pool slots must be unique")
        if np.any(owners < 0):
            raise ValueError("delayed D2H owner generations must be non-negative")
        if np.any(prefixes < 0) or np.any(prefixes % self.block_size != 0):
            raise ValueError("delayed D2H stable prefixes must be non-negative and block aligned")
        # 仍在 inflight 的槽位不得重新绑定。
        if np.any(self.d2h_inflight_active_cpu[slots]):
            raise RuntimeError("delayed D2H pool slot cannot be rebound while its block is inflight")

        # 写入新 owner 并清空该槽的 inflight 残留。
        self.d2h_owner_generations_cpu[slots] = owners
        self.d2h_stable_prefixes_cpu[slots] = prefixes
        self.d2h_inflight_generations_cpu[slots] = D2H_INVALID_GENERATION
        self.d2h_inflight_source_slots_cpu[slots] = 0
        self.d2h_inflight_destination_slots_cpu[slots] = 0
        self.d2h_inflight_target_prefixes_cpu[slots] = 0

    # 判断终止清理能否释放某个请求行（无 inflight 时才可释放）。
    def d2h_slot_releasable(self, pool_slot: int) -> bool:
        """Return whether terminal cleanup may release one request row."""
        slot = int(pool_slot)
        if slot < 0 or slot >= self.d2h_capacity:
            raise ValueError("delayed D2H pool slot is outside the configured capacity")
        return not bool(self.d2h_inflight_active_cpu[slot])

    # 请求终止后失效其 D2H 账本行，避免旧代数被复用。
    def release_d2h_slots(self, pool_slots: list[int]) -> None:
        """Invalidate terminal request rows after their last D2H retires."""
        slots = np.asarray(pool_slots, dtype=np.int64)
        if slots.ndim != 1:
            raise ValueError("delayed D2H release slots must be one-dimensional")
        if slots.size == 0:
            return
        if np.any((slots < 0) | (slots >= self.d2h_capacity)):
            raise ValueError("delayed D2H pool slot is outside the configured capacity")
        if np.unique(slots).size != slots.size:
            raise ValueError("delayed D2H release slots must be unique")
        if np.any(self.d2h_inflight_active_cpu[slots]):
            raise RuntimeError("delayed D2H pool slot cannot be released while inflight")

        # 置 owner 为无效并清零稳定前缀。
        self.d2h_owner_generations_cpu[slots] = D2H_INVALID_GENERATION
        self.d2h_stable_prefixes_cpu[slots] = 0
        # 有其它批次正在拷贝共享 staging 时不要改动它，等下一轮 planner 清理。
        # The inflight fields share the pinned request-plan staging tensor.
        # A batch for other requests may currently be copying that whole
        # tensor to the D2H stream, so do not mutate it from terminal cleanup.
        # The next planner clears every field before constructing a new plan.
        if not self.d2h_inflight_batch_active:
            self.d2h_inflight_generations_cpu[slots] = D2H_INVALID_GENERATION
            self.d2h_inflight_source_slots_cpu[slots] = 0
            self.d2h_inflight_destination_slots_cpu[slots] = 0
            self.d2h_inflight_target_prefixes_cpu[slots] = 0

    # 在 CPU 上冻结一个请求级整块 D2H 批次：不启动拷贝，也不推进稳定前缀。
    def plan_d2h_requests(
        self,
        num_computed_tokens: np.ndarray,
        pool_slots: np.ndarray,
        generations: np.ndarray,
        block_table: np.ndarray,
        active: np.ndarray,
    ) -> int:
        """Freeze one request-level full-block D2H batch on the CPU.

        The input length is the existing, rejection-corrected
        ``num_computed_tokens``. This method only freezes a plan; it does not
        launch a copy or advance ``stable_prefix``.
        """
        # 同一时刻只允许一个 inflight 批次。
        if self.d2h_inflight_batch_active:
            raise RuntimeError("delayed D2H must retire the current inflight batch before planning another")

        # 统一输入为 numpy 并校验形状一致。
        computed = np.asarray(num_computed_tokens, dtype=np.int64)
        slots = np.asarray(pool_slots, dtype=np.int64)
        request_generations = np.asarray(generations, dtype=np.int64)
        active_rows = np.asarray(active, dtype=np.bool_)
        table = np.asarray(block_table)
        row_count = computed.size
        if (
            computed.ndim != 1
            or slots.shape != (row_count,)
            or request_generations.shape != (row_count,)
            or active_rows.shape != (row_count,)
            or table.ndim != 2
            or table.shape[0] < row_count
        ):
            raise ValueError("delayed D2H planner inputs have incompatible shapes")

        self.d2h_inflight_active_cpu.fill(False)
        self.d2h_inflight_generations_cpu.fill(D2H_INVALID_GENERATION)
        self.d2h_inflight_source_slots_cpu.fill(0)
        self.d2h_inflight_destination_slots_cpu.fill(0)
        self.d2h_inflight_target_prefixes_cpu.fill(0)
        self.d2h_inflight_active_count = 0

        # 无活跃请求则返回空计划。
        if not np.any(active_rows):
            return 0
        # 校验活跃槽位范围/唯一性，且 owner 代数与池记录一致。
        active_slots = slots[active_rows]
        if np.any((active_slots < 0) | (active_slots >= self.d2h_capacity)):
            raise ValueError("Active delayed D2H request has an invalid pool slot")
        if np.unique(active_slots).size != active_slots.size:
            raise ValueError("Active delayed D2H requests must not share a pool slot")
        active_generations = request_generations[active_rows]
        if np.any(active_generations < 0):
            raise ValueError("Active delayed D2H request has an invalid generation")
        owners = self.d2h_owner_generations_cpu[active_slots]
        if np.any(active_generations != owners):
            raise RuntimeError("Active delayed D2H request does not match the pool slot owner")

        stable_prefixes = self.d2h_stable_prefixes_cpu[active_slots]
        active_computed = computed[active_rows]
        # 已算 token 与稳定前缀之差，即待提交的块进度。
        lag = active_computed - stable_prefixes
        if np.any(lag < 0):
            raise RuntimeError("delayed D2H stable prefix is ahead of num_computed_tokens")
        # The optimistic head inflates lag by at most d2h_ready_margin, so
        # the two-unretired-blocks guard uses the widened steady bound too.
        # 中文：乐观头部最多把 lag 放大 d2h_ready_margin，因此"两个未退役整块"
        # 的防护阈值也要加上这个余量，避免误报。
        if np.any(lag >= 2 * self.block_size + self.d2h_ready_margin):
            raise RuntimeError("delayed D2H planner observed two unretired full blocks")

        # 只有差值达到一个块（含乐观余量）才提交整块。
        ready_in_active = lag >= self.block_size + self.d2h_ready_margin
        if not np.any(ready_in_active):
            return 0
        ready_slots = active_slots[ready_in_active]
        ready_generations = active_generations[ready_in_active]
        ready_prefixes = stable_prefixes[ready_in_active]
        ready_rows = np.flatnonzero(active_rows)[ready_in_active]
        # 目的块槽由 block table 的逻辑块索引查出，并校验在主机池范围内。
        logical_blocks = ready_prefixes // self.block_size
        if np.any(logical_blocks >= table.shape[1]):
            raise RuntimeError("delayed D2H logical block is outside the request block table")
        destination_slots = table[ready_rows, logical_blocks]
        invalid_destinations = (destination_slots < 0) | (destination_slots >= self.d2h_host_num_blocks)
        if np.any(invalid_destinations):
            bad = np.flatnonzero(invalid_destinations)[:8]
            entries = [
                {
                    "request_row": int(ready_rows[index]),
                    "pool_slot": int(ready_slots[index]),
                    "logical_block": int(logical_blocks[index]),
                    "destination_slot": int(destination_slots[index]),
                }
                for index in bad
            ]
            raise RuntimeError(
                "delayed D2H Host destination block is outside the allocated pool: "
                f"host_group={self.d2h_host_kv_cache_group_id}, "
                f"host_num_blocks={self.d2h_host_num_blocks}, entries={entries}"
            )

        # 源槽 = 请求热区起点 + 稳定前缀在双缓冲中的位置。
        request_stride = self.topk_buffer_size + 2 * self.block_size
        source_slots = ready_slots * request_stride + self.topk_buffer_size + ready_prefixes % (2 * self.block_size)
        # 源块必须完整落在热区容量内。
        invalid_sources = (source_slots < 0) | (source_slots + self.block_size > self.d2h_source_token_capacity)
        if np.any(invalid_sources):
            bad = np.flatnonzero(invalid_sources)[:8]
            entries = [
                {
                    "request_row": int(ready_rows[index]),
                    "pool_slot": int(ready_slots[index]),
                    "source_slot": int(source_slots[index]),
                    "source_end": int(source_slots[index] + self.block_size),
                }
                for index in bad
            ]
            raise RuntimeError(
                "delayed D2H resident source block is outside the allocated buffer: "
                f"source_token_capacity={self.d2h_source_token_capacity}, entries={entries}"
            )
        # 写回 inflight 字段、紧凑槽位，并分配新批代数。
        self.d2h_inflight_active_cpu[ready_slots] = True
        self.d2h_inflight_generations_cpu[ready_slots] = ready_generations
        self.d2h_inflight_source_slots_cpu[ready_slots] = source_slots
        self.d2h_inflight_destination_slots_cpu[ready_slots] = destination_slots
        self.d2h_inflight_target_prefixes_cpu[ready_slots] = ready_prefixes + self.block_size
        ready_count = int(ready_slots.size)
        self.d2h_compact_source_slots_cpu[:ready_count] = source_slots
        self.d2h_compact_destination_slots_cpu[:ready_count] = destination_slots
        self.d2h_inflight_active_count = ready_count
        self.d2h_inflight_batch_epoch = self.d2h_next_batch_epoch
        self.d2h_next_batch_epoch += 1
        self.d2h_inflight_batch_active = True
        return ready_count

    # 汇总 inflight 批次与地址范围诊断信息，供日志定位失败。
    def _d2h_inflight_diagnostics(self) -> str:
        # 采样前几个活跃槽位的字段。
        active_slots = np.flatnonzero(self.d2h_inflight_active_cpu)
        entries = [
            {
                "pool_slot": int(pool_slot),
                "generation": int(self.d2h_inflight_generations_cpu[pool_slot]),
                "source_slot": int(self.d2h_inflight_source_slots_cpu[pool_slot]),
                "destination_slot": int(self.d2h_inflight_destination_slots_cpu[pool_slot]),
                "target_prefix": int(self.d2h_inflight_target_prefixes_cpu[pool_slot]),
            }
            for pool_slot in active_slots[:8]
        ]
        # 记录容量与地址上界，检查是否越过 48 位地址空间。
        source_capacity = getattr(self, "d2h_source_token_capacity", 0)
        host_num_blocks = getattr(self, "d2h_host_num_blocks", 0)
        source_ranges = []
        destination_ranges = []
        source_over_48_bits = []
        destination_over_48_bits = []
        address_limit = 1 << 48
        for layer_id, (source_k, source_v, destination_k, destination_v) in enumerate(
            zip(self.addr_k_bases, self.addr_v_bases, self.gvas_k_bases, self.gvas_v_bases)
        ):
            source_k_end = source_k + source_capacity * self.token_size_bytes_k
            source_v_end = source_v + source_capacity * self.token_size_bytes_v
            destination_k_end = destination_k + host_num_blocks * self.block_size * self.token_size_bytes_k
            destination_v_end = destination_v + host_num_blocks * self.block_size * self.token_size_bytes_v
            source_ranges.append(
                (
                    layer_id,
                    f"{source_k:#x}..{source_k_end:#x}",
                    f"{source_v:#x}..{source_v_end:#x}",
                )
            )
            destination_ranges.append(
                (
                    layer_id,
                    f"{destination_k:#x}..{destination_k_end:#x}",
                    f"{destination_v:#x}..{destination_v_end:#x}",
                )
            )
            if min(source_k, source_v) < 0 or max(source_k_end, source_v_end) > address_limit:
                source_over_48_bits.append(layer_id)
            if min(destination_k, destination_v) < 0 or max(destination_k_end, destination_v_end) > address_limit:
                destination_over_48_bits.append(layer_id)

        # 层数多时只采样首尾，避免日志过长。
        def sample_ranges(ranges):
            return ranges if len(ranges) <= 6 else ranges[:3] + [("...", "...", "...")] + ranges[-3:]

        return (
            f"epoch={self.d2h_inflight_batch_epoch}, "
            f"host_group={getattr(self, 'd2h_host_kv_cache_group_id', 'unknown')}, "
            f"host_num_blocks={host_num_blocks}, source_token_capacity={source_capacity}, "
            f"active_count={active_slots.size}, entries={entries}, "
            f"source_ranges={sample_ranges(source_ranges)}, "
            f"destination_ranges={sample_ranges(destination_ranges)}, "
            f"source_over_48_bits={source_over_48_bits}, "
            f"destination_over_48_bits={destination_over_48_bits}"
        )


# 进程级单例；init_sparse_kv_offload_manager 首次调用时创建。
_SPARSE_KV_OFFLOAD_MANAGER: SparseKVOffloadManager | None = None


# 创建（或返回）进程级管理器单例，仅 A3 支持。
def init_sparse_kv_offload_manager(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
):
    global _SPARSE_KV_OFFLOAD_MANAGER
    # 惰性初始化，并要求设备类型为 A3。
    if _SPARSE_KV_OFFLOAD_MANAGER is None:
        if get_ascend_device_type() != AscendDeviceType.A3:
            raise RuntimeError("Sparse KV offload is only support on A3")
        _SPARSE_KV_OFFLOAD_MANAGER = SparseKVOffloadManager(
            vllm_config,
            kv_cache_config,
            sparse_kv_offload_config,
        )
    return _SPARSE_KV_OFFLOAD_MANAGER


# 取已初始化的管理器；未初始化时断言失败。
def get_sparse_kv_offload_manager():
    assert _SPARSE_KV_OFFLOAD_MANAGER is not None, "KV offload manager is not initialized."
    return _SPARSE_KV_OFFLOAD_MANAGER


# ===== Runner-side hooks for the delayed batch D2H pipeline =====
# NPUModelRunner delegates here; its own diff stays minimal.
# 中文：延迟批量 D2H 流水线的 runner 侧钩子。NPUModelRunner 只做转发，
# 自身改动保持最小。


# 判断 runner 是否具备延迟 D2H 管道所需的 manager 与池代数状态。
def d2h_enabled(runner) -> bool:
    """Whether the delayed D2H pipeline is active on this runner."""
    model_state = getattr(runner, "model_state", None)
    return (
        getattr(runner, "sparse_kv_offload_manager", None) is not None
        and model_state is not None
        and getattr(model_state, "_offload_pool_generations", None) is not None
    )


# 先 retire 上一批，再对已抢占请求重置账本。
def d2h_retire(runner, preempted_req_ids=None) -> int:
    """Retire the previous delayed batch, then re-baseline preempted rows."""
    if not d2h_enabled(runner):
        return 0
    manager = runner.sparse_kv_offload_manager
    retired = manager.retire_d2h()
    if preempted_req_ids:
        _d2h_reset_preempted(runner, preempted_req_ids)
    return retired


# 失效被抢占请求对应的 D2H 账本行。
def _d2h_reset_preempted(runner, preempted_req_ids) -> int:
    """Invalidate the D2H ledger rows of preempted requests."""
    model_state = runner.model_state
    pool_slots = getattr(model_state, "_offload_pool_slots", None)
    input_batch = getattr(runner, "input_batch", None)
    manager = runner.sparse_kv_offload_manager
    if pool_slots is None or input_batch is None or manager is None:
        return 0
    if getattr(input_batch, "is_dummy", False):
        return 0
    num_real_reqs = input_batch.num_reqs
    # 用请求 ID 找到其主机池槽位，过滤负值并排序去重。
    slot_by_req = {input_batch.req_ids[row]: int(pool_slots.np[row]) for row in range(num_real_reqs)}
    slots = sorted(
        {slot for req_id in preempted_req_ids if (slot := slot_by_req.get(req_id)) is not None and slot >= 0}
    )
    if not slots:
        return 0
    manager.release_d2h_slots(slots)
    return len(slots)


# 记录当前计算前沿为 D2H 源就绪事件。
def d2h_record_source_ready(runner) -> bool:
    """Record the current compute frontier as the D2H source-ready event."""
    if not d2h_enabled(runner):
        return False
    return runner.sparse_kv_offload_manager.record_d2h_source_ready()


# 生成供 builder 调用的 plan/launch 闭包。
def make_d2h_plan_launch_hook(runner):
    """Create a bound plan/launch function for the builder to call."""

    # hook 读取批元数据构造计划，有活跃请求才提交。
    def hook(**kwargs) -> None:
        manager = runner.sparse_kv_offload_manager
        count = manager.plan_d2h_requests(
            kwargs["computed_tokens"],
            kwargs["pool_slots"],
            kwargs["pool_generations"],
            kwargs["block_table"],
            np.ones(kwargs["num_real_reqs"], dtype=np.bool_),
        )
        if count:
            manager.launch_d2h()

    return hook
