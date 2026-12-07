# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Common worker-side logic for Mooncake KV transfer connectors."""

# =============================================================================
# 【源码阅读导读】Mooncake V2 Worker 公共基类
#
# 文件职责：
#   提供 Pull/Push worker 共用的能力：
#   - 计算 TP/PP/PCP/DCP rank 与 handshake 端口；
#   - 初始化 Mooncake TransferEngine / MemFabric；
#   - 注册 KV cache 地址区间，生成 MooncakeTransferMetadata；
#   - 处理 KV sharing、KVPP layer owner、packed MLA page 等布局。
#
# 在整体链路中的位置：
#   vLLM ModelRunner 创建 KV cache 后调用 register_kv_caches()
#     -> 本类把地址表发布给 scheduler
#     -> D 侧 worker 读取该表并计算 READ/WRITE 地址。
#
# 阅读顺序 / 关键类：
#   1. __init__：rank、端口、传输引擎；
#   2. register_kv_caches：遍历 kv_cache_tensors，生成地址/stride/lens；
#   3. _get_shared_page_metadata：packed MLA 的共享 page 识别；
#   4. _get_transfer_block_shape：HND/NHD 的字节等价转换；
#   5. get_handshake_metadata：把地址表交给 scheduler。
#
# 关键概念：
#   - handshake_port：每个 worker 的 ZMQ 控制端口；
#   - register region：实际注册给传输引擎的连续内存区间；
#   - KVPP owner：开启 KVPP 时，只有 owner rank 发布该层地址。
#
# 注意：
#   - 注册区间要合并同一 storage 的重叠区域，避免重复注册；
#   - packed/共享 page 布局必须保证组件在 page 内连续；
#   - 新增 KV 布局时要同时更新 P/D 两端的 shape 计算。
# =============================================================================

# 标准库：math.prod 计算 block 元素数，os.environ 注入传输超时
import math
import os
from typing import TYPE_CHECKING, Any

# 三方/框架依赖：torch 与 torch_npu 提供张量视图和 NPU 设备查询
import torch
import torch_npu  # noqa: F401
# vLLM 上游：配置、并行组、握手/结果/统计类型、日志与网络工具
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tp_group,
)
from vllm.logger import logger
from vllm.utils.network_utils import get_ip
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)

# vllm-ascend 内部：Ascend 配置、KV spec 兼容层、KVPP 层映射
from vllm_ascend.ascend_config import get_ascend_config, init_ascend_config
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec, is_circular_kv_cache_spec
from vllm_ascend.core.kv_cache_placement import map_kvpp_layers_to_owners
# 本模块元数据类型：MooncakeTransferMetadata 即握手/注册的线上格式
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakePPTransferMetadata,
    MooncakeTransferMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import (
    MooncakeKVConnectorStats,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    as_kv_cache_tensors,
    collect_configured_register_regions,
)
# 全局传输引擎单例：register_buffer 后 P/D 双方共享同一地址空间语义
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
    global_te,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    get_transfer_timeout_value,
    inject_qos,
    tensor_storage_key,
    validate_register_region_count,
)
from vllm_ascend.distributed.utils import (
    get_decode_context_model_parallel_rank,
    get_decode_context_model_parallel_world_size,
)
# get_kv_cache_tensor_layers 解析一个 kv_cache_tensor 覆盖的层名
from vllm_ascend.utils import get_kv_cache_tensor_layers

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


def _is_component_major_mla_binding(spec: KVCacheSpec, caches: tuple[torch.Tensor, ...]) -> bool:
    """Whether NoPE and RoPE are component-major views of one MLA slot.

    The supported geometry is ``[all NoPE][all RoPE][padding]`` inside each
    physical slot.  Both views share one storage and first-axis stride, while
    each component remains internally contiguous.  This is deliberately
    different from a token-interleaved parent page, where NoPE and RoPE are
    sliced along the trailing dimension of every token.
    """
    # 硬性契约：只有 MLA 且恰好两个视图（NoPE 值 + RoPE 位置）才可能是组件式布局
    # Require the two-view MLA cache contract.
    if not isinstance(spec, MLAAttentionSpec) or len(caches) != 2:
        return False

    # 视图拆名：nope 承载值向量、rope 承载位置编码，二者必须能落在同一物理 page
    nope, rope = caches
    # dtype 不同则 element_size 不同，块内偏移无法统一折算，直接判定不适用
    if nope.dtype != rope.dtype:
        return False
    # Both views must share one storage.
    # 地址计算依赖“同一块 storage 内的固定相对偏移”，两个视图必须同源
    if nope.untyped_storage().data_ptr() != rope.untyped_storage().data_ptr():
        return False
    # Their first-axis layout must match.
    # page 数与首轴 stride 必须一致，否则第 i 个 page 在两视图里指向不同物理位置
    if nope.shape[0] != rope.shape[0] or nope.stride(0) != rope.stride(0):
        return False

    # 非 4 维说明是页面内的其他打包结构（如 packed K/scale），交给通用路径
    # Component-major views are 4-D and internally contiguous apart from the
    # first-axis page stride.  A generic packed K/scale page or a token-
    # interleaved parent does not satisfy both component strides.
    if nope.ndim != 4 or rope.ndim != 4:
        return False
    # All axes other than the first axis must be contiguous.
    # 组件内部必须连续：stride(1) 等于后两维元素数，才能用 (偏移,长度) 表达一次搬运
    if nope.stride(1) != nope.shape[2] * nope.shape[3]:
        return False
    if rope.stride(1) != rope.shape[2] * rope.shape[3]:
        return False

    # 关键判据：RoPE 紧跟 NoPE 之后整整一个 block，即 [全部 NoPE][全部 RoPE] 组件主序
    nope_block_elems = nope.shape[1] * nope.shape[2] * nope.shape[3]
    return rope.storage_offset() - nope.storage_offset() == nope_block_elems


class MooncakeTransferAddressMixin:
    """Direction-independent local/remote address calculation."""

    # 下列属性由 worker / 接收线程在构造时注入，mixin 只读，保证 P/D 共用一份描述
    # Supplied by the worker and its registered cache descriptors.
    tp_rank: int
    tp_size: int
    pcp_rank: int
    pcp_size: int
    layer_names: list[str]
    # 地址表按“层 → 该层 cache tensor”两级组织，内层顺序必须始终一致
    kv_caches_base_addr: list[list[int]]
    block_shapes: list[list[tuple[int, ...]]]
    block_strides: list[list[int]]
    block_lens: list[list[int]]

    def _append_mamba_transfer_addresses(
        self,
        spec: MambaSpec,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_tp_size: int,
        transfer_entries_by_layer: dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
        remote_metadata: MooncakePPTransferMetadata,
        src_list: list[int],
        dst_list: list[int],
        length_list: list[int],
    ) -> None:
        """Append a replicated Mamba state or one producer PCP/TP head shard."""
        # tp_replicated=True 表示每个 PCP/TP worker 都持有完整状态副本，无需按 head 分片
        tp_replicated = getattr(spec, "tp_replicated", False)
        # 取该 (pcp,tp) 的远端私有表：地址只在 TP 维度私有，PCP 之间共享层布局
        remote_tp_metadata = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        # 统一展平公式：rank = tp * pcp_size + pcp，总规模 = pcp_size * tp_size
        local_rank = self.tp_rank * self.pcp_size + self.pcp_rank
        local_size = self.pcp_size * self.tp_size
        remote_rank = remote_tp_rank * len(remote_metadata.metadata_by_pcp_rank) + remote_pcp_rank
        remote_size = len(remote_metadata.metadata_by_pcp_rank) * remote_tp_size
        # 只允许整数倍关系：小规模一方每个 rank 对应大规模方连续若干 rank
        larger_tp_size = max(local_size, remote_size)
        smaller_tp_size = min(local_size, remote_size)
        # 比例非整数或规模为 0 说明拓扑不兼容，宁可报错也不能算错地址
        if smaller_tp_size <= 0 or (not tp_replicated and larger_tp_size % smaller_tp_size != 0):
            raise ValueError(
                f"Mooncake Mamba TP sizes must have an integer ratio, got local={local_size}, remote={remote_size}"
            )
        tp_ratio = larger_tp_size // smaller_tp_size
        # 三种 rank 映射：完全复制 / 远端更细（本 rank 是其子片）/ 本地更细
        if tp_replicated:
            rank_offset = 0
        # 远端更细：remote_rank % ratio 选子片，remote_rank // ratio 必须落回本地 rank
        elif remote_size >= local_size:
            rank_offset = remote_rank % tp_ratio
            if remote_rank // tp_ratio != local_rank:
                raise ValueError(f"Mooncake Mamba remote TP {remote_rank} does not belong to local TP {local_rank}")
        # 本地更细：反向校验本地 rank 归属的远端 rank，避免拼接不同 head 分片
        else:
            rank_offset = local_rank % tp_ratio
            if local_rank // tp_ratio != remote_rank:
                raise ValueError(f"Mooncake Mamba local TP {local_rank} does not belong to remote TP {remote_rank}")

        # 逐层处理：本地下标取本地地址，远端下标在远端层表里定位同名层
        for (local_layer_index, remote_layer_index), transfer_entries in transfer_entries_by_layer.items():
            # 同层内 base_addr 列表顺序 = cache tensor 顺序（conv state、temporal state 等）
            local_base_addrs = self.kv_caches_base_addr[local_layer_index]
            remote_base_addrs = remote_tp_metadata.kv_caches_base_addr[remote_layer_index]
            local_shapes = self.block_shapes[local_layer_index]
            remote_shapes = remote_metadata.block_shapes[remote_layer_index]
            # 组件数 / shape 数 / dtype 数必须完全对齐，否则说明 P/D 的 Mamba 缓存结构不一致
            if not (
                len(local_base_addrs)
                == len(remote_base_addrs)
                == len(local_shapes)
                == len(remote_shapes)
                == len(spec.dtypes)
            ):
                raise ValueError(
                    f"Mooncake Mamba cache metadata count mismatch for layer {self.layer_names[local_layer_index]!r}"
                )

            # 逐组件计算 (本地内偏移, 远端内偏移, 传输字节数)，后续按 block 展开成扁平区间
            for cache_index, (local_base_addr, remote_base_addr) in enumerate(zip(local_base_addrs, remote_base_addrs)):
                local_block_stride = self.block_strides[local_layer_index][cache_index]
                remote_block_stride = remote_metadata.block_strides[remote_layer_index][cache_index]
                local_block_len = self.block_lens[local_layer_index][cache_index]
                remote_block_len = remote_metadata.block_lens[remote_layer_index][cache_index]
                local_shape = local_shapes[cache_index]
                remote_shape = remote_shapes[cache_index]

                # address_slices 元素语义：src 相对 block 基址偏移、dst 相对偏移、本次搬运长度
                address_slices: list[tuple[int, int, int]]
                # 情形 A：状态复制到所有 worker，整块直传，不需要切分
                if tp_replicated:
                    if local_shape != remote_shape or local_block_len != remote_block_len:
                        raise ValueError(
                            f"Mooncake replicated Mamba metadata mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                        )
                    address_slices = [(0, 0, local_block_len)]
                # 情形 B：两端规模相同，rank 必须一一对应，整块直传
                elif local_size == remote_size:
                    if remote_rank != local_rank or local_block_len != remote_block_len:
                        raise ValueError(
                            f"Mooncake Mamba equal-TP metadata mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                        )
                    address_slices = [(0, 0, local_block_len)]
                # 情形 C：不等 TP 且为 2 维 conv 缓存，按投影列区间（state/conv/gate）拆成多段
                elif cache_index == 0 and len(local_shape) == len(remote_shape) == 2:
                    if local_shape[0] != remote_shape[0]:
                        raise ValueError(
                            f"Mooncake Mamba conv row mismatch for layer {self.layer_names[local_layer_index]!r}: "
                            f"local={local_shape}, remote={remote_shape}"
                        )
                    # dtype_size 用于把列宽（元素数）换算成字节偏移与传输长度
                    dtype_size = torch.tensor([], dtype=spec.dtypes[cache_index]).element_size()
                    # 按 Mamba 变体确定列布局：MAMBA1 只有 conv 一列，MAMBA2/GDN 还含 temporal state
                    mamba_type = spec.mamba_type
                    local_projection_widths: tuple[int, ...]
                    remote_projection_widths: tuple[int, ...]
                    # MAMBA1 的列布局就是单一 conv 投影，直接整列对应
                    if mamba_type == MambaAttentionBackendEnum.MAMBA1:
                        local_projection_widths = (local_shape[1],)
                        remote_projection_widths = (remote_shape[1],)
                    # MAMBA2/GDN 把 state 与两组 conv 门控拼在一列，需按各自宽度重建列布局
                    elif mamba_type in (MambaAttentionBackendEnum.MAMBA2, MambaAttentionBackendEnum.GDN_ATTN):
                        if len(local_shapes) < 2 or len(remote_shapes) < 2:
                            raise ValueError(
                                f"Mooncake {mamba_type.name} conv transfer requires a temporal state shape"
                            )
                        # temporal state 宽度 = 前两维乘积，用它从总宽里剥离出 conv 剩余部分
                        local_state_shape = local_shapes[1]
                        remote_state_shape = remote_shapes[1]
                        local_state_width = local_state_shape[0] * local_state_shape[1]
                        remote_state_width = remote_state_shape[0] * remote_state_shape[1]
                        # 剩余宽度必须非零且能二等分（in/out 两组门控），否则无法安全拆分
                        local_remainder = local_shape[1] - local_state_width
                        remote_remainder = remote_shape[1] - remote_state_width
                        if local_remainder <= 0 or remote_remainder <= 0 or local_remainder % 2 or remote_remainder % 2:
                            raise ValueError(
                                f"Mooncake {mamba_type.name} conv shape cannot be decomposed: "
                                f"local={local_shape}, remote={remote_shape}, "
                                f"local_state={local_state_shape}, remote_state={remote_state_shape}"
                            )
                        # 两种变体列序不同：MAMBA2 为 [state, conv, conv]，GDN 为 [conv, conv, state]
                        if mamba_type == MambaAttentionBackendEnum.MAMBA2:
                            local_projection_widths = (
                                local_state_width,
                                local_remainder // 2,
                                local_remainder // 2,
                            )
                            remote_projection_widths = (
                                remote_state_width,
                                remote_remainder // 2,
                                remote_remainder // 2,
                            )
                        else:
                            local_projection_widths = (
                                local_remainder // 2,
                                local_remainder // 2,
                                local_state_width,
                            )
                            remote_projection_widths = (
                                remote_remainder // 2,
                                remote_remainder // 2,
                                remote_state_width,
                            )
                    else:
                        raise NotImplementedError(
                            f"Mooncake unequal-TP conv transfer does not support Mamba type {mamba_type!r}"
                        )
                    # 校验拆分后列宽之和等于原 shape，防止布局推断与实际缓存不符
                    if (
                        sum(local_projection_widths) != local_shape[1]
                        or sum(remote_projection_widths) != remote_shape[1]
                    ):
                        raise ValueError(
                            f"Mooncake Mamba conv projections do not match cache shapes for layer "
                            f"{self.layer_names[local_layer_index]!r}: local={local_shape}, remote={remote_shape}"
                        )

                    # 对每个投影列区间，按 TP 比例切出本 rank 需要搬运的子区间
                    address_slices = []
                    local_projection_offset = 0
                    remote_projection_offset = 0
                    for local_projection_width, remote_projection_width in zip(
                        local_projection_widths, remote_projection_widths
                    ):
                        # 远端更细：本地整列 = 远端列 * ratio，按 rank_offset 选远端子列
                        if remote_size > local_size:
                            if local_projection_width != remote_projection_width * tp_ratio:
                                raise ValueError("Mooncake Mamba conv projection TP ratio mismatch")
                            local_slice_offset = local_projection_offset + rank_offset * remote_projection_width
                            remote_slice_offset = remote_projection_offset
                            transfer_width = remote_projection_width
                        # 本地更细：远端整列 = 本地列 * ratio，只搬本地 rank 对应的那一段
                        else:
                            if remote_projection_width != local_projection_width * tp_ratio:
                                raise ValueError("Mooncake Mamba conv projection TP ratio mismatch")
                            local_slice_offset = local_projection_offset
                            remote_slice_offset = remote_projection_offset + rank_offset * local_projection_width
                            transfer_width = local_projection_width
                        # conv 缓存按行组织，每行都要单独生成区间，行间不连续不能合并
                        for row_index in range(local_shape[0]):
                            address_slices.append(
                                (
                                    (row_index * local_shape[1] + local_slice_offset) * dtype_size,
                                    (row_index * remote_shape[1] + remote_slice_offset) * dtype_size,
                                    transfer_width * dtype_size,
                                )
                            )
                        # 累计列偏移，供下一个投影区间定位
                        local_projection_offset += local_projection_width
                        remote_projection_offset += remote_projection_width
                # 情形 D：不等 TP 的 state 缓存，整块按远端 block 长度切分
                elif remote_size > local_size:
                    if local_block_len != remote_block_len * tp_ratio:
                        raise ValueError(
                            f"Mooncake Mamba state TP ratio mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                        )
                    address_slices = [(rank_offset * remote_block_len, 0, remote_block_len)]
                # 情形 E：本地更细，从本地块中截取 rank_offset 对应的那一段搬给远端
                else:
                    if remote_block_len != local_block_len * tp_ratio:
                        raise ValueError(
                            f"Mooncake Mamba state TP ratio mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                        )
                    address_slices = [(0, rank_offset * local_block_len, local_block_len)]

                # 逻辑 block id → 物理地址：base + block_id * stride 得到 block 起点
                for _, local_block_ids, remote_block_ids in transfer_entries:
                    for local_block_id, remote_block_id in zip(local_block_ids, remote_block_ids):
                        local_block_addr = local_base_addr + local_block_id * local_block_stride
                        remote_block_addr = remote_base_addr + remote_block_id * remote_block_stride
                        # 每个 block 内可能有多段（conv 行 / 投影列），逐段追加一对 src/dst 与长度
                        for local_inner_offset, remote_inner_offset, transfer_len in address_slices:
                            src_list.append(local_block_addr + local_inner_offset)
                            dst_list.append(remote_block_addr + remote_inner_offset)
                            length_list.append(transfer_len)


class MooncakeBaseConnectorWorker(MooncakeTransferAddressMixin):
    """Worker implementation shared by Mooncake transfer modes."""

    @staticmethod
    def _get_transfer_max_workers(vllm_config: VllmConfig) -> int:
        assert vllm_config.kv_transfer_config is not None
        # 线程池上限来自 extra_config，默认 32，用于并发处理不同 PP/PCP/TP 桶
        max_workers = vllm_config.kv_transfer_config.get_from_extra_config("transfer_max_workers", 32)
        # bool 是 int 子类，必须显式排除，否则 True/False 会被当成 1/0 通过校验
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers <= 0:
            raise ValueError(f"Mooncake transfer_max_workers must be a positive integer, got {max_workers!r}")
        return max_workers

    # 【阅读提示】worker 初始化：
    # - handshake_port 由 kv_port + DP/PP/PCP/TP rank 计算；
    # - 初始化 Mooncake TransferEngine（或子类切换 MemFabric）；
    # - 这里的 side_channel_host/port 会被写进 handshake metadata。
    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        # 后续逻辑都依赖 kv_transfer_config，缺失说明 connector 未正确初始化
        assert vllm_config.kv_transfer_config is not None

        # 保存连接器上下文：engine_id 供对端识别，kv_cache_config 提供 group/tensor 布局
        self.vllm_config = vllm_config
        self.kv_transfer_config = vllm_config.kv_transfer_config
        # 角色校验：consumer 与 producer 必须互斥，否则无法确定本次搬运的方向
        if self.kv_transfer_config.is_kv_consumer == self.kv_transfer_config.is_kv_producer:
            raise ValueError(
                f"Mooncake worker requires exactly one KV transfer role, got {self.kv_transfer_config.kv_role!r}"
            )
        self.engine_id = engine_id
        self.kv_cache_config = kv_cache_config
        # block_size 是调度粒度（token 数），num_blocks 是物理块数，二者决定地址展开范围
        self.block_size = vllm_config.cache_config.block_size
        self.num_blocks = kv_cache_config.num_blocks

        # 读取 ascend 配置（KVPP 等），并把传输超时写入环境变量供传输引擎读取
        init_ascend_config(vllm_config)
        self.ascend_config = get_ascend_config()
        os.environ["ASCEND_TRANSFER_TIMEOUT"] = str(get_transfer_timeout_value())

        # 以下 rank 全部来自当前进程的并行组，是选远端 rank 与算端口的唯一依据
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.tp_group = get_tp_group()
        # PP rank/size 来自 pp group；DP 使用 local 维度，因为同机多实例要各自监听端口
        self.pp_rank = get_pp_group().rank_in_group
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank_local
        # 非 DP 部署拿不到 local rank，端口区间与 device 偏移都无法成立，必须快速失败
        if self.dp_rank is None:
            raise ValueError("Mooncake worker requires a local DP rank")
        self.dp_size = vllm_config.parallel_config.data_parallel_size_local
        # PCP 组来自上游 get_pcp_group；DCP=1 时 rank 恒为 0，省去无意义查询
        pcp_group = get_pcp_group()
        self.pcp_rank = pcp_group.rank_in_group
        self.pcp_size = pcp_group.world_size
        self.dcp_size = get_decode_context_model_parallel_world_size()
        self.dcp_rank = get_decode_context_model_parallel_rank() if self.dcp_size > 1 else 0

        # max_device_id 是本服务 worker 总数（TP*DP*PCP*PP）
        self.max_device_id = self.tp_size * self.dp_size * self.pcp_size * self.pp_size
        # 控制面地址：IP 取本机出口地址，端口以 kv_port 为基址按 DP 索引划分区间
        self.side_channel_host = get_ip()
        # Use the serving index, which survives dense-engine DP rank reset.
        # 用 serving 的 data_parallel_index 而非 local rank 做偏移，DP rank 重置后端口仍稳定
        self.side_channel_port = (
            self.kv_transfer_config.kv_port
            + vllm_config.parallel_config.data_parallel_index * self.tp_size * self.pp_size * self.pcp_size
        )
        # 进程内偏移 = (pp*pcp_size + pcp_rank)*tp_size + tp_rank，PP 主序、PCP 次之、TP 最细
        device_index = (self.pp_rank * self.pcp_size + self.pcp_rank) * self.tp_size + self.tp_rank
        # handshake_port = 区间基址 + device_index，保证同一 DP 区间内每个 worker 端口唯一
        self.handshake_port = self.side_channel_port + device_index

        # 多 PP 时每个进程绑定不同 NPU，必须显式传设备名；单 PP 交给引擎默认选择
        device_name = str(torch.npu.current_device()) if self.pp_size > 1 else None
        # QoS 注入按 connector extra_config 配置，必须在创建引擎前生效
        inject_qos(self.kv_transfer_config.kv_connector_extra_config)
        # 创建传输引擎并取其 RPC 端口，该端口会写进 handshake metadata 供对端建连
        self.engine = self._get_transfer_engine(device_name)
        self.te_rpc_port = self.engine.get_rpc_port()
        # 握手元数据在 register_kv_caches 后才填充，此前为 None
        self.xfer_handshake_metadata: KVConnectorHandshakeMetadata | None = None
        # 统计对象由 scheduler 每个 step 轮询取走并清零
        self.xfer_stats = MooncakeKVConnectorStats()

        logger.info("Initializing Mooncake worker %s", engine_id)

    def _get_transfer_engine(self, device_name: str | None) -> Any:
        """Initialize the default engine; subclasses may select another transport."""
        # 默认返回进程级共享的 Mooncake 传输引擎，子类可覆写为 MemFabric 等实现
        return global_te.get_transfer_engine(self.side_channel_host, device_name=device_name)

    def _register_transfer_buffers(self, ptrs: list[int], lengths: list[int]) -> None:
        """Register the memory ranges collected for KV transfer."""
        # 一次性注册全部区间，注册后对端才能用这些虚拟地址直接发起 READ
        global_te.register_buffer(ptrs, lengths)

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """Return the registered cache descriptor for either transfer mode."""
        # scheduler 通过该接口取走地址表；未注册时返回 None，握手会因缺元数据失败
        return self.xfer_handshake_metadata

    def _build_kv_cache_spec_mappings(self) -> None:
        """Flatten group specs and map each layer to its group and spec.

        A regular KV cache group contributes one spec. A uniform-type group
        contributes each distinct inner spec in layer order. Spec uniqueness is
        scoped to a group because different groups have different block tables,
        even when their specs compare equal.
        """
        # 三个索引表：spec 列表、层→group、层→spec，后两者是所有地址表输出顺序的依据
        self.kv_cache_specs: list[KVCacheSpec] = []
        self.layer_name_to_group_index: dict[str, int] = {}
        self.layer_name_to_spec_index: dict[str, int] = {}

        # 逐 group 处理：group 决定 block table，spec 去重只在 group 内进行
        for group_index, group in enumerate(self.kv_cache_config.kv_cache_groups):
            # get_group_layout 兼容新老 vLLM 的 group 结构（UniformType 或单一 spec）
            group_spec = get_group_layout(group)
            group_spec_indices: list[int] = []

            # UniformType 组内每层 spec 可能不同（如 SWA 与 full 混排），需要逐层取
            for layer_name in group.layer_names:
                if isinstance(group_spec, UniformTypeKVCacheSpecs):
                    layer_spec = group_spec.kv_cache_specs[layer_name]
                else:
                    layer_spec = group_spec
                # 在已登记的 group 内 spec 中查找相等项，相等则复用下标避免重复发布地址表
                spec_index = next(
                    (index for index in group_spec_indices if self.kv_cache_specs[index] == layer_spec),
                    -1,
                )
                # 首次出现则追加新 spec；group_spec_indices 只是本 group 的去重窗口
                if spec_index < 0:
                    spec_index = len(self.kv_cache_specs)
                    self.kv_cache_specs.append(layer_spec)
                    group_spec_indices.append(spec_index)

                # 记录层归属，供 register_kv_caches 取 spec/group 以及 D 侧对齐远端层
                self.layer_name_to_group_index[layer_name] = group_index
                self.layer_name_to_spec_index[layer_name] = spec_index

    # 【阅读提示】识别 packed MLA 的共享 page：
    # 只有多个组件共享同一 storage、block 数/stride 一致、组件在 page 内连续时才合并；
    # 合并后按原始字节传输，避免按语义 shape 拆分导致地址计算错误。
    def _get_shared_page_metadata(
        self,
        caches: tuple[torch.Tensor, ...],
    ) -> tuple[int, int, int, tuple[int, ...], int] | None:
        """Describe the enclosing span of one layer's page components.

        Sharing a storage alone is insufficient: conventional planar K/V
        views can share one allocation while their first blocks are many pages
        apart. A packed layout must place every view's first block inside one
        common page stride and use the same physical block count and stride.
        Copy internal padding along with the components, but exclude leading
        and trailing shared-page regions. This relies on the cache binding's
        page ownership and matching component offsets on P and D, just like
        whole-page transfers; tensor geometry alone cannot establish ownership.
        """
        # 前置条件：至少一个组件，且所有组件共享同一 storage（同一块显存分配）
        if not caches or len({tensor_storage_key(cache) for cache in caches}) != 1:
            return None

        # page 数与首轴字节步长必须唯一，不同 page 布局的组件不能合并成一个描述符
        tensor_num_blocks = {cache.shape[0] for cache in caches}
        page_strides = {cache.stride(0) * cache.element_size() for cache in caches}
        if len(tensor_num_blocks) != 1 or len(page_strides) != 1:
            return None

        # 取出唯一的 page 数与 page 字节步长，作为共享 page 的几何参数
        num_tensor_blocks = next(iter(tensor_num_blocks))
        page_stride = next(iter(page_strides))
        # 物理块数必须是调度块数的整数倍（block_size_scale），否则 page 与调度块无法对齐
        if num_tensor_blocks <= 0 or page_stride <= 0 or num_tensor_blocks % self.num_blocks:
            return None

        # page 基址取所有组件 data_ptr 的最小值：共享 page 起点一定不晚于任一组件
        page_base_addr = min(cache.data_ptr() for cache in caches)
        # 每个组件自身的字节长度（不含 page 维），用于确定 page 内要覆盖的跨度
        block_lens = [math.prod(cache.shape[1:]) * cache.element_size() for cache in caches]
        # Storage capacity does not prove that this layer owns a whole page:
        # its views may occupy only a subregion of a larger shared allocation.
        # Each component must be dense. Include padding between components,
        # but do not extend the transfer up to the next block's start.
        # Overlapping aliases are allowed.
        # 组件必须非空且首块连续：不连续说明块内还隔着别的数据，不能按字节直传
        if any(block_len == 0 or not cache[0].is_contiguous() for cache, block_len in zip(caches, block_lens)):
            return None
        # page 内跨度 = 最远组件的结束偏移（含组件间 padding），但不跨到下一个 block 起点
        block_len = max(cache.data_ptr() - page_base_addr + block_len for cache, block_len in zip(caches, block_lens))
        # 跨度超过 page 步长说明组件跨 page，这不是同一 page 内的打包布局
        if block_len > page_stride:
            return None

        # 用 storage 边界兜底：确保 page 区间完全落在真实分配内，避免读到未注册内存
        storage = caches[0].untyped_storage()
        storage_base_addr = storage.data_ptr()
        storage_end_addr = storage_base_addr + storage.nbytes()
        # transfer_end_addr 是最后一个 page 的结束地址，越界则拒绝合并
        transfer_end_addr = page_base_addr + (num_tensor_blocks - 1) * page_stride + block_len
        if page_base_addr < storage_base_addr or transfer_end_addr > storage_end_addr:
            return None

        # 选 shape 最大的组件作为代表，仅用于向上层报告一个可读的物理 shape
        selected_cache = max(
            zip(caches, block_lens),
            key=lambda cache_and_len: cache_and_len[1],
        )[0]
        # 返回 (page 基址, page 字节步长, page 内有效长度, 代表 shape, 每调度块物理块数)
        return (
            page_base_addr,
            page_stride,
            block_len,
            tuple(selected_cache.shape[1:]),
            num_tensor_blocks // self.num_blocks,
        )

    # 【阅读提示】把 cache 的物理 shape 转成传输用的字节等价 shape。
    # GQA 单 head 的 NHD 可以看作 [1, tokens, dim]；HND 直接保留；
    # packed/blocked 布局要求每个 block 内连续，否则拒绝注册。
    @staticmethod
    def _get_transfer_block_shape(spec: KVCacheSpec, cache: torch.Tensor) -> tuple[int, ...]:
        """Describe single-head NHD as byte-equivalent HND without changing the cache."""
        # shape[1:] 去掉 page 维，得到“单 block 内”的物理布局
        shape = tuple(cache.shape[1:])
        # 只有普通 full/SWA 的 GQA 缓存需要 HND/NHD 归一，MLA/circular/packed 保持原样
        if (
            not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec))
            or isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec, AscendSFAIndexerCacheSpec))
            or is_circular_kv_cache_spec(spec)
        ):
            return shape

        # heads 是单个 TP rank 上的 KV head 数，用于判断首/次轴谁是 head 轴
        heads = spec.num_kv_heads
        # 4 维以上的 packed HND：head 轴仍在最前，token/head_dim 被切成多个片段
        if len(shape) > 3:
            # Packed/blocked HND caches (for example C8-MXFP PA_NZ K/V and
            # E8M0 scale caches) keep the KV-head axis first while splitting
            # the token or head-dimension axes into additional fragments.
            # Mooncake transfers raw bytes, so preserve that physical shape;
            # the pull worker can still shard it by the leading head axis.
            # 首轴必须等于 head 数，否则 pull 侧无法按 head 轴切分
            if shape[0] != heads:
                raise ValueError(
                    f"MooncakeConnector packed GQA block shape {shape} does not match the spec's {heads} KV heads."
                )
            # 块内必须连续，Mooncake 只按字节搬运，无法表达块内跳步
            if not cache[0].is_contiguous():
                raise ValueError("MooncakeConnector packed HND requires contiguous bytes within each KV block.")
            return shape
        # 3 维只接受 HND=[heads,tokens,dim] 或单 head 的 NHD=[tokens,1,dim]
        if len(shape) != 3:
            raise ValueError(f"MooncakeConnector expects a three-dimensional GQA KV block, got {shape}.")
        # 两轴都等于 head 数时无法区分 HND/NHD，直接报错而不是猜
        if shape[0] == shape[1] == heads and heads > 1:
            raise ValueError(f"MooncakeConnector cannot distinguish HND from NHD for {shape} with {heads} KV heads.")
        # shape[0]==heads 即 HND，物理布局已符合传输约定，原样返回
        if shape[0] == heads:
            return shape  # HND
        # 首轴和次轴都不是 head 数，说明维度含义不匹配，拒绝注册
        if shape[1] != heads:
            raise ValueError(f"MooncakeConnector KV block shape {shape} does not match the spec's {heads} KV heads.")
        # NHD 只有在单 KV head 时才与 HND 字节等价，多 head 必须由框架转成 HND
        if heads != 1:
            raise ValueError("MooncakeConnector NHD requires exactly one KV head per TP rank.")
        # 转换前确认块内连续，否则 [1,tokens,dim] 的等价关系不成立
        if not cache[0].is_contiguous():
            raise ValueError("MooncakeConnector single-head NHD requires contiguous bytes within each KV block.")
        # NHD [tokens,1,dim] 与 HND [1,tokens,dim] 元素顺序相同，仅换轴，字节完全一致
        return (1, shape[0], shape[2])  # [tokens, 1, dim] has the same bytes as [1, tokens, dim].

    def _validate_kv_sharing_layers(
        self,
        kv_caches: dict[str, torch.Tensor | list[torch.Tensor]],
    ) -> None:
        """Accept unconfigured layers only when they borrow a configured cache."""
        # 从 kv_cache_config 收集“配置层”集合：只有独立分配的层才进传输元数据
        configured_layers = {
            layer_name
            for tensor_config in self.kv_cache_config.kv_cache_tensors
            for layer_name in get_kv_cache_tensor_layers(tensor_config)
        }
        # runner 可能额外注册 KV sharing 别名层，它们依赖被共享层，不能单独发布地址
        extra_layers = kv_caches.keys() - configured_layers
        if not extra_layers:
            return

        # 从静态前向上下文读取每层的共享目标层名，用于验证别名关系
        forward_context = self.vllm_config.compilation_config.static_forward_context
        sharing_targets = {
            name: getattr(forward_context.get(name), "kv_sharing_target_layer_name", None) for name in extra_layers
        }
        # 没有声明共享目标的额外层来源不明，无法保证地址正确，直接失败
        undeclared_layers = sorted(name for name, target in sharing_targets.items() if not target)
        if undeclared_layers:
            raise ValueError(f"KV caches contain layers absent from kv_cache_tensors: {undeclared_layers}.")
        # KVPP 下同一层会被拆给不同 owner，别名层无法确定归属，因此不支持
        if self.ascend_config.kvpp_config.size > 1:
            raise ValueError("MooncakeConnectorV2 does not support KV sharing with KV parallelism.")

        # 共享目标必须本身是配置层（持久拥有地址），不能指向另一个别名层
        for layer_name, target_name in sorted(sharing_targets.items()):
            if target_name not in configured_layers:
                raise ValueError(
                    f"KV sharing layer {layer_name!r} must target a configured owner, got {target_name!r}."
                )
            # 取出目标层真实缓存，下面逐项比对别名层是否完全指向同一内存
            target_cache = kv_caches.get(target_name)
            if target_cache is None:
                raise ValueError(f"No KV cache was registered for configured layer {target_name!r}.")
            caches = as_kv_cache_tensors(kv_caches[layer_name])
            target_caches = as_kv_cache_tensors(target_cache)
            # 要求别名层与目标层 tensor 数、device、基址、dtype、shape、stride 全部一致
            if (
                not caches
                or len(caches) != len(target_caches)
                or any(
                    cache.device != target.device
                    or cache.data_ptr() != target.data_ptr()
                    or cache.dtype != target.dtype
                    or cache.shape != target.shape
                    or cache.stride() != target.stride()
                    for cache, target in zip(caches, target_caches)
                )
            ):
                raise ValueError(f"KV sharing layer {layer_name!r} must bind to the same cache as {target_name!r}.")

    # 【阅读提示】KV 注册的核心：
    # 1) 按 kv_cache_tensors 遍历层，计算 base_addr/stride/block_len/shape；
    # 2) packed MLA 共享 page 用 _get_shared_page_metadata 合并成一个描述符；
    # 3) KVPP 只发布 owner rank 的层；
    # 4) 合并同一 storage 的注册区间，注册给传输引擎；
    # 5) 生成 MooncakeTransferMetadata 交给 scheduler。
    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor | list[torch.Tensor]],
    ) -> None:
        """Register configured KV cache allocations and publish metadata."""
        # 以 kv_cache_config 为准重设块数：runner 传入的配置可能被 resize，地址展开必须同源
        self.num_blocks = self.kv_cache_config.num_blocks
        logger.info("num_blocks: %s", self.num_blocks)
        # 保存原始 kv_caches，供注册区间收集与 KV sharing 校验复用
        self.kv_caches = kv_caches
        # 先建立层→group/spec 映射，后面所有 per-layer 表都按这个顺序输出
        self._build_kv_cache_spec_mappings()
        # Like NIXL, only independently allocated caches enter transfer metadata.
        # Validate the runner's extra shared bindings before registering memory.
        # 校验 runner 额外注册的共享别名层；只有独立分配的层才进元数据
        self._validate_kv_sharing_layers(kv_caches)
        # KVPP>1 时把层映射到 owner rank；否则为空 dict，表示所有 rank 发布全部层
        self.kvpp_layer_owners = (
            map_kvpp_layers_to_owners(self.vllm_config, kv_caches.keys())
            if self.ascend_config.kvpp_config.size > 1
            else {}
        )
        # 本 worker 在 KVPP 拓扑中的 rank：pcp 主序、tp 次序，与 handshake 展平一致
        kvpp_rank = self.pcp_rank * self.tp_size + self.tp_rank
        # 逐层输出的并行列表：层名、调度块字节数、group 下标、地址/stride/长度/shape/缩放
        layer_names: list[str] = []
        layer_block_sizes: list[int] = []
        group_indices: list[int] = []
        kv_caches_base_addr: list[list[int]] = []
        block_strides_per_layer: list[list[int]] = []
        block_lens_per_layer: list[list[int]] = []
        block_shapes_per_layer: list[list[tuple[int, ...]]] = []
        block_size_scales_per_layer: list[list[int]] = []
        # indexer 复制份数单独一列：0=非 indexer，1=未复制，>1=跨 DCP 复制
        indexer_replication_sizes: list[int] = []
        # 记录已处理配置层，防止同一层被多个 kv_cache_tensor 引用导致重复注册
        configured_layer_names: set[str] = set()

        # 遍历所有配置 tensor：这是元数据的层顺序来源，也是注册区间的计算范围
        for tensor_config in self.kv_cache_config.kv_cache_tensors:
            for layer_name in get_kv_cache_tensor_layers(tensor_config):
                # 同一层被两个 tensor 引用会生成两套地址，必须视为配置错误
                if layer_name in configured_layer_names:
                    raise ValueError(f"Layer {layer_name!r} is referenced by more than one configured KV cache tensor.")
                # 层必须属于某个 KV cache group，否则取不到 block table 与 spec
                if layer_name not in self.layer_name_to_group_index:
                    raise ValueError(f"Configured KV cache layer {layer_name!r} does not belong to a KV cache group.")

                # runner 必须为每个配置层提供缓存，缺失说明注册时机或布局不一致
                cache_or_caches = kv_caches.get(layer_name)
                if cache_or_caches is None:
                    raise ValueError(f"No KV cache was registered for configured layer {layer_name!r}.")

                configured_layer_names.add(layer_name)
                # Foreign target layers alias scratch. Publish persistent owners
                # only; MTP caches are absent from owners and remain replicated.
                # KVPP owner 过滤：非 owner 层在本地是 scratch/别名，其地址由 owner 发布
                owner = self.kvpp_layer_owners.get(layer_name)
                # owner 存在且不是本 rank 时跳过；MTP 等层不在 owner 表中，按复制处理照常发布
                if owner is not None and owner != kvpp_rank:
                    continue

                # 本层各 cache tensor 的并行数组，顺序与 caches 元组一致
                base_addrs: list[int] = []
                block_strides: list[int] = []
                block_lens: list[int] = []
                block_shapes: list[tuple[int, ...]] = []
                block_size_scales: list[int] = []

                # 通过 spec 下标取 spec：同 group 内相同 spec 共享下标，保证地址与语义一致
                spec_index = self.layer_name_to_spec_index[layer_name]
                spec = self.kv_cache_specs[spec_index]
                # 归一化为一组 tensor：单 tensor 与多组件（K/scale、NoPE/RoPE）走同一路径
                caches = as_kv_cache_tensors(cache_or_caches)
                # KVPP and layerwise reuse can store indexer K and scales in
                # separate buffers on the peer. Always advertise per-component
                # indexer addresses even when packed into one local page.
                # 仅 MLA 类 spec 才尝试识别 packed/共享 page；SFA indexer 走独立分支
                shared_page_metadata = (
                    self._get_shared_page_metadata(caches)
                    if isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
                    and not isinstance(spec, AscendSFAIndexerCacheSpec)
                    else None
                )
                # 组件主序的 MLA 绑定（[NoPE][RoPE] 共 page）→ 扁平化为一个字节块描述符
                if shared_page_metadata is not None and _is_component_major_mla_binding(spec, caches):
                    # MooncakeV2 is layout-agnostic: it only needs the raw
                    # block's base address, length, and stride.  Publish the
                    # covered physical span as a flat descriptor instead
                    # of the larger NoPE view's semantic shape.
                    # 取 page 基址/步长/长度；shape 用一维字节数表示，传输不关心内部语义
                    page_base_addr, page_stride, block_len, _, block_size_scale = shared_page_metadata
                    element_size = caches[0].element_size()
                    # 重新组装描述符：shape 换成 (block_len/element_size,)，字节总数不变
                    shared_page_metadata = (
                        page_base_addr,
                        page_stride,
                        block_len,
                        (block_len // element_size,),
                        block_size_scale,
                    )
                # 命中共享 page：一个 page 只登记一条描述符，避免 NoPE/RoPE 各算一次地址
                if shared_page_metadata is not None:
                    page_base_addr, page_stride, block_len, block_shape, block_size_scale = shared_page_metadata
                    base_addrs.append(page_base_addr)
                    block_strides.append(page_stride)
                    block_lens.append(block_len)
                    block_shapes.append(block_shape)
                    block_size_scales.append(block_size_scale)
                # 未命中：每个组件单独登记，适合 K/V 分离、组件独立分配的常规布局
                else:
                    for cache in caches:
                        # tensor_num_blocks 是物理块数，与 self.num_blocks 的比值即 block_size_scale
                        tensor_num_blocks = cache.shape[0]
                        element_size = cache.element_size()
                        # 转换成传输用 shape（NHD→HND 等价），保证 D 侧能按 head 轴切分
                        block_shape = self._get_transfer_block_shape(spec, cache)
                        # 基址取 data_ptr；stride(0) 是跨 block 的字节跨度
                        base_addrs.append(cache.data_ptr())
                        block_strides.append(cache.stride(0) * element_size)
                        # block 长度 = shape 元素数 * element_size，shape 已保证块内连续
                        block_lens.append(math.prod(block_shape) * element_size)
                        block_shapes.append(block_shape)
                        # 缩放系数：一个调度 block 对应几个物理 kernel block（SFA/packed 时 >1）
                        block_size_scales.append(tensor_num_blocks // self.num_blocks)

                layer_names.append(layer_name)
                # 默认调度块字节数直接取 spec.block_size，SFA 复制场景下面再放大
                layer_block_size = spec.block_size
                # SFA 复制 indexer 的一个调度块覆盖多个 DCP 分片，需放大 block_size 才对上 token 区间
                if isinstance(spec, AscendSFAIndexerCacheSpec):
                    # A replicated SFA indexer stores one physical kernel block
                    # per DCP rank behind each scheduler block. Publish their
                    # aggregate token span; replication size 1 deliberately
                    # remains an ordinary DCP-sharded FA block.
                    # 乘以复制份数：份数为 1 时等价普通 DCP 分片，不做 token 跨度放大
                    layer_block_size *= spec.sfa_dcp_replicated_indexer_size
                layer_block_sizes.append(layer_block_size)
                # 逐列追加到并行表，保持与 layer_names 相同下标
                group_indices.append(self.layer_name_to_group_index[layer_name])
                kv_caches_base_addr.append(base_addrs)
                block_strides_per_layer.append(block_strides)
                block_lens_per_layer.append(block_lens)
                block_shapes_per_layer.append(block_shapes)
                block_size_scales_per_layer.append(block_size_scales)
                # 非 indexer 层填 0，便于 D 侧区分“无 indexer”与“未复制 indexer”
                indexer_replication_sizes.append(
                    spec.sfa_dcp_replicated_indexer_size if isinstance(spec, AscendSFAIndexerCacheSpec) else 0
                )

        # 注册区间按 storage 聚合并合并重叠部分：同一块显存只注册一次，减少注册项
        register_regions = collect_configured_register_regions(self.kv_cache_config, kv_caches)
        # 校验区间数量上限，避免超出传输引擎注册表容量
        validate_register_region_count(register_regions)
        # 真正把区间交给传输引擎；此后对端才能用这些虚拟地址发起 READ
        self._register_transfer_buffers(register_regions.ptrs, register_regions.lengths)

        # 组装握手元数据：字段与 layer_names 一一对应，D 侧按层名匹配远端层
        transfer_metadata = MooncakeTransferMetadata(
            engine_id=self.engine_id,
            te_rpc_port=self.te_rpc_port,
            block_size=self.block_size,
            # CP/DCP 的 token 交织宽度，决定 stripe 切分粒度
            cp_kv_cache_interleave_size=self.vllm_config.parallel_config.cp_kv_cache_interleave_size,
            # 本 worker 物理块数，D 侧据此校验 block id 范围
            num_blocks=self.num_blocks,
            layer_names=layer_names,
            layer_block_sizes=layer_block_sizes,
            group_indices=group_indices,
            kv_caches_base_addr=kv_caches_base_addr,
            block_strides=block_strides_per_layer,
            block_lens=block_lens_per_layer,
            block_shapes=block_shapes_per_layer,
            block_size_scales=block_size_scales_per_layer,
            indexer_replication_sizes=indexer_replication_sizes,
            # 逐层 DCP 分片标志，决定地址是否要按 stripe 拆分
            dcp_sharded=[self.kv_cache_specs[self.layer_name_to_spec_index[name]].dcp_sharded for name in layer_names],
            # 控制面建连信息：IP + 握手端口
            local_ip=self.side_channel_host,
            handshake_port=self.handshake_port,
        )
        # 同一对象存两份：transfer_metadata 供内部/子类用，xfer_handshake_metadata 供握手接口读
        self.transfer_metadata = transfer_metadata
        self.xfer_handshake_metadata = transfer_metadata

        # 记录注册摘要：层数、块数、注册区间数与总字节数，便于核对显存布局
        logger.info(
            "Registered Mooncake KV caches: engine_id=%s, num_layers=%d, "
            "num_blocks=%d, num_regions=%d, registered_bytes=%d",
            self.engine_id,
            len(layer_names),
            self.num_blocks,
            len(register_regions.ptrs),
            sum(register_regions.lengths),
        )

        # debug 打印完整地址表与注册区间，仅在排查地址错位时开启
        logger.debug(
            "Mooncake KV cache transfer metadata: metadata=%s, register_ptrs=%s, register_lengths=%s",
            transfer_metadata,
            register_regions.ptrs,
            register_regions.lengths,
        )

    def get_finished(self) -> tuple[set[str], set[str]]:
        """Compatibility wrapper for the legacy completion API."""
        # 兼容旧接口：把合并结果拆成 (发送完成, 接收完成) 两个集合
        results = self.get_transfer_results()
        return results.finished_sending, results.finished_recving

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Return completed transfers and receive failures together."""
        # 子类（Pull/Push）必须实现真实的完成/失败查询
        raise NotImplementedError

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return local block IDs whose KV load failed."""
        # 失败 block 会触发 scheduler recompute，基类默认不支持
        raise NotImplementedError

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Return and reset transfer statistics for the current interval."""
        # 空统计返回 None，避免把无意义的零值写进 metrics
        if self.xfer_stats.is_empty():
            return None
        # clone_and_reset 保证快照与清零原子完成，下一区间从零开始累计
        return self.xfer_stats.clone_and_reset()

    def start_load_kv(self, metadata: MooncakeConnectorMetadata) -> None:
        """Start D2D KV loading described by scheduler metadata."""
        # 由子类实现：D 侧发起 READ，P 侧发起 WRITE/层推
        raise NotImplementedError


__all__ = ["MooncakeBaseConnectorWorker"]
