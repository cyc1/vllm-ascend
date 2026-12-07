# =============================================================================
# 【源码阅读导读】KV 传输通用工具集（QoS / 注册区域 / 描述符 / 拓扑映射）
#
# 文件职责：
#   为所有 KV 传输连接器与传输引擎提供与后端无关的辅助函数，可粗分为四类：
#     1. 运行时配置：inject_qos 把 qos_priority 注入 ASCEND_GLOBAL_RESOURCE_CONFIG，
#        get_transfer_timeout_value 由 HCCL 超时参数推导传输超时；
#     2. P/D 拓扑推导：get_cp_group / get_head_group_mapping /
#        get_local_remote_block_port_mappings / get_transfer_mappings，
#        用于 layerwise 场景计算“哪个 P rank 的哪个块发给哪个 D rank:port”；
#     3. 内存注册：collect_storage_merged_register_regions 按 storage 分组并合并相邻区间，
#        validate_register_region_count 校验是否超过 HCCL 单进程注册段上限；
#     4. 批量描述符：as_uint64_transfer_array / concat_uint64_chunks /
#        validate_uint64_transfer_columns，保证批量读写接口拿到连续一维 uint64 数组。
#
# 在整体链路中的位置：
#   Mooncake / MemFabric 的连接器在“建引擎 -> 注册 KV 地址 -> 批量读写”每一步都会
#   调用这里的函数；utils 本身不持有任何状态，也不感知具体后端。
#
# 阅读顺序 / 关键类：
#   1. inject_qos                       —— 引擎初始化前的 QoS 注入
#   2. get_local_remote_block_port_mappings / get_transfer_mappings —— layerwise 扇出映射
#   3. collect_storage_merged_register_regions —— 合并注册段（关键性能/上限点）
#   4. validate_register_region_count   —— 超过 256 段直接报错
#   5. as_uint64_transfer_array / validate_uint64_transfer_columns —— 描述符规范
#
# 关键概念：
#   - MAX_HCCL_REGISTER_REGIONS=256：HCCL 单进程可注册段上限；
#   - REGISTER_MERGE_GAP_BYTES=4096：间隔小于该值的区间合并，减少注册段数；
#   - storage key：untyped_storage 的 data_ptr，仅用于把同存储的视图归组，
#     不能直接拿来当注册地址（可能未对齐/未含 storage_offset）；
#   - pd_tp_ratio：P 与 D 的 TP 规模比，>1 时需要用 all_to_all 重排 K/V 头；
#   - QoS 0..7，超过 4 会告警（需确认后端与交换机支持）。
#
# 注意：
#   - 注册区间必须按“视图实际触及的字节跨度”计算，K/V strided 视图可能超出逻辑载荷；
#   - 传输列必须连续、一维、native uint64、长度一致，否则底层 C 接口会越界或截断；
#   - 拓扑映射函数有大量 assert，属于“配置自检”，不是运行时容错。
# =============================================================================

import json
import math
import os
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
import torch.distributed as dist
from vllm.logger import logger

from vllm_ascend.distributed.parallel_state import get_p_tp_group

if TYPE_CHECKING:
    from vllm.v1.request import Request


MAX_HCCL_REGISTER_REGIONS = 256
REGISTER_MERGE_GAP_BYTES = 4096

QOS_KEY = "comm_resource_config.qos"
QOS_MAX = 7
QOS_WARNING_THRESHOLD = 4


def truncate_block_hashes_fallback(request: "Request", hash_block_size: int, num_hash_lookahead_tokens: int) -> None:
    """Discard hashes invalidated by P-side truncation on vLLM versions earlier than 0.34."""
    num_valid_hashes = max(0, request.num_tokens - num_hash_lookahead_tokens) // hash_block_size
    del request.block_hashes[num_valid_hashes:]
    request._prompt_embeds_per_block_hashes.clear()


def inject_qos(extra_config: dict[str, Any]) -> None:
    """Merge P/D QoS before engine initialization, preserving all other fields."""
    # 【阅读提示】把 kv_connector_extra_config.qos_priority 翻译成
    # ASCEND_GLOBAL_RESOURCE_CONFIG.comm_resource_config.qos：必须已有环境变量时做“读-改-写”，
    # 保留用户配置的其他字段；qos>4 只告警不拦截，交由部署方确认链路能力。
    if "qos_priority" not in extra_config:
        return
    qos = extra_config["qos_priority"]
    if type(qos) is not int or not 0 <= qos <= QOS_MAX:
        raise ValueError(f"kv_connector_extra_config.qos_priority must be an integer in [0, {QOS_MAX}]")
    raw = os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG", "")
    try:
        config = json.loads(raw) if raw else {}
    except (ValueError, TypeError) as exc:
        raise ValueError("ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object") from exc
    if not isinstance(config, dict):
        raise ValueError("ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object")
    if QOS_KEY in config:
        logger.warning(
            "Overriding comm_resource_config.qos=%s from ASCEND_GLOBAL_RESOURCE_CONFIG "
            "with qos=%s from kv_connector_extra_config.",
            config[QOS_KEY],
            qos,
        )
    if qos > QOS_WARNING_THRESHOLD:
        logger.warning(
            "QoS %d in kv_connector_extra_config.qos_priority exceeds %d. "
            "Verify that the transfer backend and switch are configured for this priority.",
            qos,
            QOS_WARNING_THRESHOLD,
        )
    config[QOS_KEY] = qos
    os.environ["ASCEND_GLOBAL_RESOURCE_CONFIG"] = json.dumps(config)
    logger.info(
        "Injected comm_resource_config.qos=%d from kv_connector_extra_config into ASCEND_GLOBAL_RESOURCE_CONFIG.",
        qos,
    )


def kv_alltoall_and_rearrange(pd_tp_ratio: int, key: torch.Tensor, value: torch.TensorType):
    if pd_tp_ratio <= 1:
        return None, None
    elif key is None or value is None:
        raise ValueError("key or value is None")
    k_output = alltoall_and_rearrange(pd_tp_ratio, key)
    v_output = alltoall_and_rearrange(pd_tp_ratio, value)
    return k_output, v_output


def alltoall_and_rearrange(tp_ratio: int, input_tensor: torch.Tensor):
    num_kv_heads = input_tensor.size(1)
    output_tensor = torch.zeros_like(input_tensor)
    dist.all_to_all_single(output_tensor, input_tensor, group=get_p_tp_group().device_group)
    input_tensor = 0
    result = rearrange_output(output_tensor, tp_ratio, num_kv_heads)
    output_tensor = 0
    return result


def rearrange_output(base_output: torch.Tensor, cut_num: int, num_kv_heads: int):
    size_0 = base_output.size(0)
    if size_0 % cut_num != 0:
        raise ValueError(f"The size of dim 0 [{size_0}] must be divisible by the cut_num [{cut_num}]")
    chunk_size = size_0 // cut_num
    reshaped = base_output.view(cut_num, chunk_size, -1)
    transposed = reshaped.transpose(0, 1)
    return transposed.contiguous().view(size_0, num_kv_heads, -1)


def align_memory(tensor: torch.Tensor, alignment: int) -> torch.Tensor:
    data_ptr = tensor.data_ptr()
    aligned_addr = (data_ptr + alignment - 1) // alignment * alignment
    offset = (aligned_addr - data_ptr) // tensor.element_size()
    return tensor[int(offset) :]


def get_transfer_timeout_value():
    ascend_transfer_timeout = os.getenv("ASCEND_TRANSFER_TIMEOUT", "")
    if len(ascend_transfer_timeout) > 0:
        return int(ascend_transfer_timeout)
    hccl_rdma_timeout = int(os.getenv("HCCL_RDMA_TIMEOUT", "20"))  # type: ignore
    hccl_rdma_retry_cnt = int(os.getenv("HCCL_RDMA_RETRY_CNT", "7"))  # type: ignore
    return int((4.096 * (2**hccl_rdma_timeout)) * hccl_rdma_retry_cnt // 1000 + 3000)


@dataclass
class parallel_info:
    tp_size: int
    pcp_size: int
    dcp_size: int
    use_mla: bool
    pd_head_ratio: int


def get_cp_group(tp: int, heads: int, dcp: int):
    # Partition the second dimension of [pcp][head_group][dcp] to obtain a complete head group
    # head_group is all blocks for request in the same head
    # tp8 dcp2 heads4 return[[0,1,2,3]]
    # tp8 dcp1 heads4 return[[0,2,4,6],[1,3,5,7]]
    step = tp // heads
    if step == 0:
        return [[i for i in range(tp // dcp)]]
    else:
        return [
            set([k // dcp for h in range(heads) for k in range(h * step + i * dcp, h * step + (i + 1) * dcp)])
            for i in range(step // dcp)
        ]


def context_parallel_parameters_check(
    remote_pcp_size: int,
    remote_dcp_size: int,
    p_parallel_info: parallel_info,
    d_parallel_info: parallel_info,
    total_num_kv_heads: int,
):
    # Check whether the pcp–dcp ratio is supported
    assert (p_parallel_info.pcp_size * p_parallel_info.dcp_size) % (remote_pcp_size * remote_dcp_size) == 0
    if not p_parallel_info.use_mla:
        p_node_heads_per_rank = math.ceil(total_num_kv_heads / p_parallel_info.tp_size)
        d_node_heads_per_rank = math.ceil(total_num_kv_heads / d_parallel_info.dcp_size)
        assert d_node_heads_per_rank % p_node_heads_per_rank == 0


def get_tp_rank_head_mapping(num_key_value_heads: int, tp_size: int):
    # Get the head_idx corresponding to the tp_rank, {tp_rank:[head_indx]}
    mapping = {}
    if tp_size <= num_key_value_heads:
        if num_key_value_heads % tp_size != 0:
            raise ValueError(f"Number of heads ({num_key_value_heads}) cannot be evenly divided by TP ({tp_size}).")

        heads_per_rank = num_key_value_heads // tp_size

        for rank in range(tp_size):
            start_idx = rank * heads_per_rank
            end_idx = start_idx + heads_per_rank
            mapping[rank] = list(range(start_idx, end_idx))
    else:
        if tp_size % num_key_value_heads != 0:
            raise ValueError(f"Number of heads ({num_key_value_heads}) cannot be evenly divided by TP ({tp_size}).")
        ranks_per_head = tp_size // num_key_value_heads
        for rank in range(tp_size):
            head_idx = rank // ranks_per_head
            mapping[rank] = [head_idx]
    return mapping


def get_head_group_mapping(num_key_value_heads: int, tp_size: int, num_groups: int, select_cp_group: list[int]):
    # Get the mapping dictionary, where the key is head_group_rank and the value is head_idx
    if tp_size % num_groups != 0:
        raise ValueError(
            f"Total number of devices ({tp_size}) cannot be divided by the number of groups ({num_groups})."
        )
    ranks_per_group = tp_size // num_groups
    tp_mapping = get_tp_rank_head_mapping(num_key_value_heads, tp_size)
    group_mapping = {}
    for group_rank in range(num_groups):
        if group_rank in select_cp_group:
            start_rank = group_rank * ranks_per_group
            end_rank = start_rank + ranks_per_group
            heads_set = set()

            for rank in range(start_rank, end_rank):
                heads_set.update(tp_mapping[rank])
            group_mapping[group_rank] = sorted(list(heads_set))
    return group_mapping


def get_local_remote_block_port_mappings(
    to_trans_idx: int,
    p_parallel_info: parallel_info,
    d_parallel_info: parallel_info,
    d_hosts: list[str],
    d_port: int,
    selected_p_cp_group: list[int],
    selected_d_cp_group: list[int],
    prompt_len: int,
    block_size: int,
    req_meta,
    total_num_kv_heads: int,
    req_id: str,
):
    p_head_group_size = p_parallel_info.tp_size // p_parallel_info.dcp_size
    d_head_group_size = d_parallel_info.tp_size // d_parallel_info.dcp_size
    world_size = d_parallel_info.pcp_size * d_head_group_size * d_parallel_info.dcp_size
    # Compute which logic_block_idx corresponds to each tp_rank
    p_rank_block_mapping: list[list[list[list[int]]]] = [
        [[[] for _ in range(p_parallel_info.dcp_size)] for _ in range(p_head_group_size)]
        for _ in range(p_parallel_info.pcp_size)
    ]
    for logic_block_idx in range(to_trans_idx):
        pcp_rank = (logic_block_idx // p_parallel_info.dcp_size) % p_parallel_info.pcp_size
        dcp_rank = logic_block_idx % p_parallel_info.dcp_size
        for p_head_group_rank in range(p_head_group_size):
            if p_head_group_rank in selected_p_cp_group:
                p_rank_block_mapping[pcp_rank][p_head_group_rank][dcp_rank].append(logic_block_idx)

    # Find the remote device that holds the logic_block_idx
    d_block_rank_mapping: dict[int, dict[int, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for logic_block_idx in range(to_trans_idx):
        pcp_rank = (logic_block_idx // d_parallel_info.dcp_size) % d_parallel_info.pcp_size
        for d_head_group_rank in range(d_head_group_size):
            if d_head_group_rank in selected_d_cp_group:
                dcp_rank = logic_block_idx % d_parallel_info.dcp_size
                world_rank = (
                    pcp_rank * d_head_group_size * d_parallel_info.dcp_size
                    + d_head_group_rank * d_parallel_info.dcp_size
                    + dcp_rank
                )
                world_size = d_parallel_info.pcp_size * d_head_group_size * d_parallel_info.dcp_size
                host = d_hosts[(len(d_hosts) * world_rank) // world_size]
                port = d_port + world_rank
                block_idx = (logic_block_idx - (pcp_rank * d_parallel_info.pcp_size + dcp_rank)) // (
                    d_parallel_info.pcp_size * d_parallel_info.dcp_size
                )
                d_block_rank_mapping[logic_block_idx][d_head_group_rank] = {
                    "pcp_rank": pcp_rank,
                    "dcp_rank": dcp_rank,
                    "host": host,
                    "port": port,
                    "block_idx": block_idx,
                }
    # Get how many times each device should receive done_single for this request
    d_trans_count_mapping = {}
    trans_block_size = math.ceil(prompt_len / block_size)  # Total number of blocks
    transed_block_size = math.ceil(req_meta.remote_cache_tokens / block_size)  # Number of prefix cache hit blocks
    d_cp_size = d_parallel_info.pcp_size * d_parallel_info.dcp_size
    for d_pcp_rank in range(d_parallel_info.pcp_size):
        for d_head_group_rank in range(d_head_group_size):
            for d_dcp_rank in range(d_parallel_info.dcp_size):
                if trans_block_size >= (p_parallel_info.pcp_size * p_parallel_info.dcp_size):
                    trans_count = (p_parallel_info.pcp_size * p_parallel_info.dcp_size) // d_cp_size
                else:
                    current_rank_idx = d_pcp_rank * d_parallel_info.dcp_size + d_dcp_rank
                    total_global_blocks = transed_block_size + trans_block_size

                    target_total_count = total_global_blocks // d_cp_size
                    if current_rank_idx < (total_global_blocks % d_cp_size):
                        target_total_count += 1

                    prev_processed_count = transed_block_size // d_cp_size
                    if current_rank_idx < (transed_block_size % d_cp_size):
                        prev_processed_count += 1

                    trans_count = target_total_count - prev_processed_count
                world_rank = (
                    d_pcp_rank * d_head_group_size * d_parallel_info.dcp_size
                    + d_head_group_rank * d_parallel_info.dcp_size
                    + d_dcp_rank
                )
                host = d_hosts[(len(d_hosts) * world_rank) // world_size]
                port = d_port + world_rank
                d_trans_count_mapping[(host, port)] = trans_count * p_parallel_info.pd_head_ratio

    # Compute the mapping between local and remote head_group_rank
    p_tp_rank_head_mapping = get_head_group_mapping(
        total_num_kv_heads, p_parallel_info.tp_size, p_head_group_size, selected_p_cp_group
    )
    d_tp_rank_head_mapping = get_head_group_mapping(
        total_num_kv_heads, d_parallel_info.tp_size, d_head_group_size, selected_d_cp_group
    )
    head_to_d_groups = defaultdict(set)
    for d_rank, heads in d_tp_rank_head_mapping.items():
        for head in heads:
            head_to_d_groups[head].add(d_rank)
    pd_head_mapping = {}
    for p_rank, p_heads in p_tp_rank_head_mapping.items():
        target_d_ranks = set()
        for head in p_heads:
            if head in head_to_d_groups:
                target_d_ranks.update(head_to_d_groups[head])
            else:
                logger.info("Warning: Head %s exists in P but not in D mapping.", head)
        pd_head_mapping[p_rank] = sorted(list(target_d_ranks))
    logger.debug(
        "MooncakeLayerwiseConnector _get_kv_split_metadata req_id=%r "
        "P-side logic_block to rank mapping: %s, "
        "D-side logic_block to rank mapping: %s, "
        "P&D head_group_rank mapping: %s",
        req_id,
        p_rank_block_mapping,
        d_block_rank_mapping,
        pd_head_mapping,
    )
    return p_rank_block_mapping, d_block_rank_mapping, pd_head_mapping, d_trans_count_mapping


def get_transfer_mappings(
    p_rank_block_mapping: list[list[list[list[int]]]],
    d_block_rank_mapping: dict[int, dict[int, dict[str, Any]]],
    pd_head_mapping: dict[int, set],
    d_trans_count_mapping: dict[tuple[str, int], int],
    req_meta,
    block_group_idx: int,
    p_parallel_info: parallel_info,
    req_id: str,
    transed_idx: int,
    to_trans_idx: int,
    tp_rank: int,
    pcp_rank: int,
    dcp_rank: int,
):
    transfer_mappings: dict[tuple[str, int], dict[str, Any]] = {}
    p_head_group_rank = (tp_rank - dcp_rank) // p_parallel_info.dcp_size
    p_block_idxs: list[int] = p_rank_block_mapping[pcp_rank][p_head_group_rank][dcp_rank]
    p_block_ids = req_meta.local_block_ids[block_group_idx]
    d_block_ids = req_meta.remote_block_ids[block_group_idx]
    for p_block_idx, logic_block_idx in enumerate(p_block_idxs):
        if logic_block_idx < transed_idx or logic_block_idx >= to_trans_idx:
            continue
        for d_head_group_rank in pd_head_mapping[p_head_group_rank]:
            p_block_id = p_block_ids[p_block_idx]
            remote_host = d_block_rank_mapping[logic_block_idx][d_head_group_rank]["host"]
            remote_port = d_block_rank_mapping[logic_block_idx][d_head_group_rank]["port"]
            d_block_idx = d_block_rank_mapping[logic_block_idx][d_head_group_rank]["block_idx"]
            d_block_id = d_block_ids[d_block_idx]
            if (remote_host, remote_port) not in transfer_mappings:
                transfer_mappings[(remote_host, remote_port)] = {
                    "local_block_ids": [],
                    "remote_block_ids": [],
                    "trans_count": 0,
                }
            transfer_mappings[(remote_host, remote_port)]["local_block_ids"].append(p_block_id)
            transfer_mappings[(remote_host, remote_port)]["remote_block_ids"].append(d_block_id)
    for (host, port), block_dict in transfer_mappings.items():
        block_dict["trans_count"] = d_trans_count_mapping[(host, port)]
    logger.debug("MooncakeLayerwiseConnector Request %s transfer tasks: %s", req_id, transfer_mappings)
    return transfer_mappings


@dataclass
class RegisterRange:
    start: int
    end: int


@dataclass
class RegisterRegions:
    ptrs: list[int]
    lengths: list[int]
    logical_tensor_count: int | None = None
    logical_total_bytes: int | None = None

    @property
    def registered_bytes(self) -> int:
        return sum(self.lengths)


def iter_kv_cache_tensors(obj: Any) -> Iterator[torch.Tensor]:
    """Flatten kv_caches into tensors without materializing new tensors."""
    if obj is None:
        return

    if isinstance(obj, torch.Tensor):
        yield obj
        return

    if isinstance(obj, (tuple, list)):
        for item in obj:
            yield from iter_kv_cache_tensors(item)
        return

    if isinstance(obj, dict):
        for item in obj.values():
            yield from iter_kv_cache_tensors(item)
        return


def tensor_storage_key(tensor: torch.Tensor) -> int:
    """Return a stable grouping key for tensors sharing the same storage.

    Do NOT use this key as the register address directly. For aligned KV cache
    views, tensor.untyped_storage().data_ptr() may point to the original raw
    allocation, whose address can be unaligned. We only use it to group views.
    """
    try:
        return tensor.untyped_storage().data_ptr()
    except Exception:
        try:
            return tensor.storage().data_ptr()
        except Exception:
            return tensor.data_ptr()


def collect_storage_merged_register_regions(
    kv_caches: dict[str, Any],
) -> RegisterRegions:
    """Collect HCCL/Mooncake register regions with storage-aware merging.

    Metadata should still use each logical tensor's own data_ptr().
    register_buffer should use the merged memory ranges returned here.
    """
    # 【阅读提示】两阶段处理：
    # 1) 用 tensor_storage_key 把视图按底层存储归组，同时按“视图首地址 + strided 跨度”
    #    计算每个视图真实触及的 [start, end) 字节区间；
    # 2) 每组内部按 start 排序，凡是间隔 <= REGISTER_MERGE_GAP_BYTES 的区间合并，
    #    得到更少的注册段，避免触碰 HCCL 256 段上限。
    ranges_by_storage: OrderedDict[int, list[RegisterRange]] = OrderedDict()
    logical_tensor_count = 0
    logical_total_bytes = 0

    for tensor in iter_kv_cache_tensors(kv_caches):
        if tensor is None or tensor.numel() == 0:
            continue

        nbytes = tensor.nbytes
        start = tensor.data_ptr()
        # Strided K/V views can touch bytes beyond their logical payload.
        # Start at the view pointer so storage offsets remain accounted for.
        span_bytes = tensor.element_size() + sum(
            (size - 1) * stride * tensor.element_size() for size, stride in zip(tensor.shape, tensor.stride())
        )
        end = start + span_bytes
        storage_key = tensor_storage_key(tensor)

        logical_tensor_count += 1
        logical_total_bytes += nbytes

        ranges_by_storage.setdefault(storage_key, []).append(RegisterRange(start, end))

    register_ptrs: list[int] = []
    register_lengths: list[int] = []

    for ranges in ranges_by_storage.values():
        ranges.sort(key=lambda r: r.start)

        merged_start = ranges[0].start
        merged_end = ranges[0].end

        for region in ranges[1:]:
            if region.start <= merged_end + REGISTER_MERGE_GAP_BYTES:
                merged_end = max(merged_end, region.end)
            else:
                register_ptrs.append(merged_start)
                register_lengths.append(merged_end - merged_start)
                merged_start = region.start
                merged_end = region.end

        register_ptrs.append(merged_start)
        register_lengths.append(merged_end - merged_start)

    return RegisterRegions(
        ptrs=register_ptrs,
        lengths=register_lengths,
        logical_tensor_count=logical_tensor_count,
        logical_total_bytes=logical_total_bytes,
    )


def validate_register_region_count(regions: RegisterRegions) -> None:
    region_count = len(regions.ptrs)
    if region_count <= MAX_HCCL_REGISTER_REGIONS:
        return

    detail = f"registered_bytes={regions.registered_bytes}"
    if regions.logical_tensor_count is not None:
        detail += f", logical_tensors={regions.logical_tensor_count}, logical_bytes={regions.logical_total_bytes}"

    raise RuntimeError(
        "Mooncake register_buffer region count "
        f"{region_count} exceeds HCCL per-process limit "
        f"{MAX_HCCL_REGISTER_REGIONS}. "
        "KV cache registration would fail. "
        f"{detail}. "
        "Please reduce KV cache allocation fragmentation or merge "
        "k/v/dsa/scale allocations further."
    )


def as_uint64_transfer_array(values: Any) -> npt.NDArray[np.uint64]:
    """Coerce an integer sequence or 1D array into contiguous native uint64."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError("Transfer column must be 1D.")
        if values.dtype == np.dtype(np.uint64) and values.flags.c_contiguous:
            return values
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Transfer column must contain integer values.")
        if np.issubdtype(values.dtype, np.signedinteger) and values.size and int(values.min()) < 0:
            raise ValueError("Transfer column must not contain negative values.")
        return np.ascontiguousarray(values, dtype=np.uint64)

    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Iterable):
        raise ValueError("Transfer column must contain integer values.")
    items = list(values)
    for v in items:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 0 or int(v) >= (1 << 64):
            raise ValueError("Transfer column values must be integers in [0, 2**64).")
    return np.array(items, dtype=np.uint64)


def concat_uint64_chunks(chunks: Sequence[Any]) -> npt.NDArray[np.uint64]:
    """Concatenate 1D uint64 descriptor chunks while avoiding extra copies when possible."""
    if not chunks:
        return np.empty(0, dtype=np.uint64)
    if len(chunks) == 1:
        return as_uint64_transfer_array(chunks[0])
    normalized = [as_uint64_transfer_array(chunk) for chunk in chunks]
    return np.ascontiguousarray(np.concatenate(normalized), dtype=np.uint64)


def validate_uint64_transfer_columns(
    src_addrs: npt.NDArray[np.uint64],
    dst_addrs: npt.NDArray[np.uint64],
    lengths: npt.NDArray[np.uint64],
) -> int:
    """Verify transfer columns are contiguous 1D native uint64 arrays of equal length."""
    for col in (src_addrs, dst_addrs, lengths):
        if (
            not isinstance(col, np.ndarray)
            or col.ndim != 1
            or col.dtype != np.dtype(np.uint64)
            or not col.flags.c_contiguous
        ):
            raise ValueError("Transfer columns must be contiguous 1D native uint64.")
    num_ranges = len(src_addrs)
    if len(dst_addrs) != num_ranges or len(lengths) != num_ranges:
        raise ValueError("Transfer columns must have equal lengths.")
    return num_ranges
