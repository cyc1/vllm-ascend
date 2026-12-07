# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Metadata types for Mooncake KV transfer connectors."""

# =============================================================================
# 【源码阅读导读】Mooncake V2 元数据定义
#
# 文件职责：
#   定义 P/D 握手、请求传输、Push 层推所需的数据结构。
#   scheduler 与 worker 之间通过这些 msgspec/dataclass 对象传递地址表与 block 映射。
#
# 在整体链路中的位置：
#   worker.register_kv_caches() 生成 MooncakeTransferMetadata
#     -> scheduler 的 MooncakeMetadataThread 合并为 MooncakeTransferMetadataGroups
#     -> D 侧通过 GET_META 获取后计算传输地址。
#
# 阅读顺序 / 关键类：
#   1. MooncakeTransferMetadata：单个 worker 的层/地址/stride 表；
#   2. MooncakeTPTransferMetadata / MooncakePCPTransferMetadata /
#      MooncakePPTransferMetadata：按 TP/PCP/PP 组织后的拓扑；
#   3. MooncakeTransferMetadataGroups：一个 DP scheduler 暴露的完整元数据；
#   4. ReqMeta / PushReqMeta / PushSendReqMeta：请求级传输描述；
#   5. MooncakeConnectorMetadata：scheduler 下发给 worker 的 step 级元数据。
#
# 关键概念：
#   - layer_names 的顺序必须与每层 base_addr/stride/lens/shapes 对齐；
#   - block_size_scales 表示一个 scheduler block 对应几个物理 kernel block；
#   - indexer_replication_sizes 用于 SFA/DCP 场景的 indexer 复制。
#
# 注意：
#   - 字段顺序和校验逻辑是 P/D 兼容性的核心，改动需同步两端；
#   - msgspec.Struct 的 omit_defaults 会影响线格式，不要随意调整。
# =============================================================================

# 标准库导入：Sequence 供类型标注，dataclass 定义数据结构，Any 用于透传字典值
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# vLLM 上游导入：BlockIds 表示按 group 分层的 block id，基类提供握手/step 元数据接口
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)


# 【阅读提示】单个 worker 的 handshake 地址表。
# layer_names 是层的权威顺序；每层的 base_addr/stride/lens/shapes 必须与它对齐。
# block_size_scales 表示 scheduler block 与物理 kernel block 的倍数关系。
@dataclass(frozen=True)
class MooncakeTransferMetadata(KVConnectorHandshakeMetadata):
    """Worker transfer information exchanged during the P/D handshake.

    All per-layer fields use layer_names order; each nested list preserves
    that layer's cache tensor order.
    """

    # 该 worker 所属 engine 的唯一标识，P/D 侧用它区分对端实例
    engine_id: str
    # Mooncake transfer engine 的 RPC 端口，对端据此建立数据面连接
    te_rpc_port: int
    # 一个 scheduler block 覆盖的 token 数（调度粒度的 block size）
    block_size: int
    # Token stripe width used by this worker's CP slot mapping.
    cp_kv_cache_interleave_size: int
    # 本 worker 持有的物理 block 总数，决定对端可用的 block id 上界
    num_blocks: int
    # 所有层的名字列表，是后面所有“每层”字段的权威顺序基准
    layer_names: list[str]
    # 每层一个 scheduler block 对应的字节数（外层按层）
    layer_block_sizes: list[int]
    # 每层所属的 KV cache group 下标，用于多 group（如 SWA/MLA）场景寻址
    group_indices: list[int]
    # 每层每个 cache tensor 的起始虚拟地址：外层按层，内层按该层 tensor 顺序
    kv_caches_base_addr: list[list[int]]
    # 每层每个 tensor 的 block 跨度（字节），地址 = base_addr + block_id * stride
    block_strides: list[list[int]]
    # 每层每个 tensor 单个 block 的字节长度，用于计算一次传输的 size
    block_lens: list[list[int]]
    # 每层每个 tensor 的 block 形状，供对端重建多维视图
    block_shapes: list[list[tuple[int, ...]]]
    # 每层每个 tensor 的缩放系数：一个 scheduler block 对应几个物理 kernel block
    block_size_scales: list[list[int]]
    # Per layer: 0 for non-indexer caches, 1 for unreplicated indexers,
    # >1 for replicated indexers. Distinct from kernel blocks per scheduler page.
    indexer_replication_sizes: list[int]
    # 每层是否参与 DCP 分片；True 表示该层地址需按 DCP 维度切分后传输
    dcp_sharded: list[bool]
    # 本 worker 的 IP 地址，供对端发起 RDMA/TCP 连接（默认空表示未填）
    local_ip: str = ""
    # 控制面握手端口，与 te_rpc_port 的数据面端口区分
    handshake_port: int = 0
    # hisparse 场景下由 host 内存承载的层名集合（默认空表示全部在 device）
    hisparse_host_layers: tuple[str, ...] = ()
    # hisparse 场景下是否与其他 worker 共享 host 缓冲区
    hisparse_shared_host: bool = False

    # 构造完成后立即做一致性校验，防止把错误的地址表带进握手流程
    def __post_init__(self) -> None:
        # CP interleave 宽度必须为正，否则后续 slot 映射会错位
        if self.cp_kv_cache_interleave_size <= 0:
            # 非法配置直接失败，避免静默产生错误的地址
            raise ValueError("Mooncake CP interleave size must be positive.")
        # 以 layer_names 的长度作为所有“每层”字段的基准层数
        num_layers = len(self.layer_names)
        # 校验 indexer 复制份数：长度必须与层数一致，且每个取值不能为负
        if len(self.indexer_replication_sizes) != num_layers or any(
            size < 0 for size in self.indexer_replication_sizes
        ):
            # 长度或取值非法时报错，提示 per-layer indexer 元数据有误
            raise ValueError("Invalid per-layer indexer replication sizes.")
        # 汇总“每层一个元素”的字段，便于下面的循环统一做长度校验
        per_layer_fields: tuple[tuple[str, Sequence[object]], ...] = (
            # 每层 scheduler block 的字节数
            ("layer_block_sizes", self.layer_block_sizes),
            # 每层所属的 KV cache group 下标
            ("group_indices", self.group_indices),
            # 每层是否参与 DCP 分片
            ("dcp_sharded", self.dcp_sharded),
            # 每层各 tensor 的起始地址列表
            ("kv_caches_base_addr", self.kv_caches_base_addr),
            # 每层各 tensor 的 block stride
            ("block_strides", self.block_strides),
            # 每层各 tensor 的 block 字节长度
            ("block_lens", self.block_lens),
            # 每层各 tensor 的 block 形状
            ("block_shapes", self.block_shapes),
            # 每层各 tensor 的 block 缩放系数
            ("block_size_scales", self.block_size_scales),
        )
        # 逐个字段检查其外层长度是否等于层数
        for field_name, values in per_layer_fields:
            # 长度不一致说明字段与 layer_names 未对齐，属于致命的元数据错误
            if len(values) != num_layers:
                # 报错时带上字段名和实际/期望层数，便于定位是哪个字段错位
                raise ValueError(
                    f"Mooncake transfer metadata field {field_name!r} has {len(values)} layers, expected {num_layers}."
                )

        # 再汇总“每层又一个列表”的嵌套字段，它们的内层长度还需与地址数一致
        nested_per_layer_fields: tuple[tuple[str, Sequence[Sequence[object]]], ...] = (
            # 每层的 stride 列表，内层长度应等于该层 tensor 数
            ("block_strides", self.block_strides),
            # 每层的 block 长度列表，内层长度应等于该层 tensor 数
            ("block_lens", self.block_lens),
            # 每层的 block 形状列表，内层长度应等于该层 tensor 数
            ("block_shapes", self.block_shapes),
            # 每层的 block 缩放系数列表，内层长度应等于该层 tensor 数
            ("block_size_scales", self.block_size_scales),
        )
        # 逐层遍历，索引同时用于取基址和报错信息
        for layer_index, layer_name in enumerate(self.layer_names):
            # 该层的 tensor 数目，以起始地址列表的长度为准
            num_addrs = len(self.kv_caches_base_addr[layer_index])
            # 对该层的每个嵌套字段检查内层长度
            for field_name, per_layer_values in nested_per_layer_fields:
                # 取出该字段在该层上的列表
                values = per_layer_values[layer_index]
                # 内层长度与地址数不等，说明 stride/lens/shapes 少写或多写了
                if len(values) != num_addrs:
                    # 报错信息包含层名、字段名与实际/期望数量
                    raise ValueError(
                        f"Mooncake transfer metadata for layer {layer_name!r} "
                        f"has {len(values)} {field_name}, expected {num_addrs}."
                    )


@dataclass(frozen=True)
class MooncakeTPTransferMetadata:
    """TP-private connection and KV-cache address information."""

    # 该 TP rank 连接到 Mooncake transfer engine 的 RPC 端口
    te_rpc_port: int
    # PP-union layer indices physically owned by this TP rank. The address
    # table remains aligned with the PP-union layer order; unowned entries are
    # empty lists.
    layer_indices: list[int]
    # 该 TP rank 实际拥有的各层各 tensor 起始地址（未拥有的层为空列表）
    kv_caches_base_addr: list[list[int]]
    # 该 TP rank 所在节点的 IP，供对端建立连接
    local_ip: str
    # 该 TP rank 的控制面握手端口
    handshake_port: int


@dataclass(frozen=True)
class MooncakePCPTransferMetadata:
    """Worker metadata for one PCP rank across its TP ranks."""

    # 一个 PCP rank 下按 TP rank 索引的元数据表：tp_rank -> TP 私有地址信息
    metadata_by_tp_rank: dict[int, MooncakeTPTransferMetadata]


@dataclass(frozen=True)
class MooncakePPTransferMetadata:
    """Metadata shared by all PCP replicas belonging to one PP rank."""

    # 该 PP rank 使用的 scheduler block 大小（token 数）
    block_size: int
    # Token stripe width used by this worker's CP slot mapping.
    cp_kv_cache_interleave_size: int
    # 该 PP rank 持有的物理 block 数量
    num_blocks: int
    # 该 PP rank 服务的层名列表，作为下面 per-layer 字段的顺序基准
    layer_names: list[str]
    # 每层一个 scheduler block 的字节数
    layer_block_sizes: list[int]
    # 每层所属的 KV cache group 下标
    group_indices: list[int]
    # 每层各 tensor 的 block 跨度（字节）
    block_strides: list[list[int]]
    # 每层各 tensor 单个 block 的字节长度
    block_lens: list[list[int]]
    # 每层各 tensor 的 block 形状
    block_shapes: list[list[tuple[int, ...]]]
    # 每层各 tensor 的 block 缩放系数（scheduler block -> kernel block）
    block_size_scales: list[list[int]]
    # 每层是否参与 DCP 分片
    dcp_sharded: list[bool]
    # 该 PP rank 下按 PCP rank 索引的元数据表：pcp_rank -> PCP 拓扑
    metadata_by_pcp_rank: dict[int, MooncakePCPTransferMetadata]
    # 每层 indexer 的复制份数（0=非 indexer，1=未复制，>1=复制）
    indexer_replication_sizes: list[int]
    # hisparse 场景下由 host 内存承载的层名集合（默认空表示全部在 device）
    hisparse_host_layers: tuple[str, ...] = ()


# 【阅读提示】一个 DP scheduler 对外暴露的完整拓扑：
# PP rank -> PCP rank -> TP rank -> worker 地址表。
# D 侧 worker 通过 GET_META 拿到该对象后，按自己的 rank 选择对应项。
@dataclass(frozen=True)
class MooncakeTransferMetadataGroups:
    """PP-grouped worker transfer metadata exposed by one DP scheduler."""

    # 发布这份元数据的 engine ID，D 侧据此确认对端身份
    engine_id: str
    # 该 DP scheduler 所在主机地址（D 侧 GET_META 的目标）
    scheduler_host: str
    # 该 DP scheduler 的控制面端口
    scheduler_port: int
    # pipeline parallel 规模，决定 metadata_by_pp_rank 的键范围
    pp_size: int
    # PCP（prefill context parallel）规模，决定每个 PP 下的 PCP 副本数
    pcp_size: int
    # DCP（decode context parallel）规模，用于判断地址是否需要按 DCP 切分
    dcp_size: int
    # tensor parallel 规模，决定每个 PCP 下有多少 TP rank
    tp_size: int
    # 是否启用 KV 的 pipeline 并行（跨 PP rank 传 KV）
    use_kv_pp: bool
    # 按 PP rank 索引的完整元数据：pp_rank -> PP 共享信息 + PCP/TP 子表
    metadata_by_pp_rank: dict[int, MooncakePPTransferMetadata]


# 【阅读提示】Pull 的请求级元数据：
# local_block_ids 是 D 的目标 block；remote_block_ids 是 P 的源 block；
# remote_host/port 是 P scheduler 的控制面地址。
@dataclass
class ReqMeta:
    """Request metadata required by the initial Mooncake pull path."""

    # D 侧为本请求分配的 block id（按 KV cache group 分组）
    local_block_ids: BlockIds
    # D 侧本请求的 prompt token 数，用于计算需要拉取的 token 区间
    local_num_prompt_tokens: int
    # 从外部（P 侧）可复用的 token 数，即本次需要拉取的 token 量
    num_external_tokens: int
    # D 侧已计算的 token 数，决定拉取起点
    num_computed_tokens: int
    # P 侧对应的 block id（按 KV cache group 分组），是拉取的源 block
    remote_block_ids: BlockIds
    # P 侧 metadata server / scheduler 的主机名或 IP
    remote_host: str
    # P 侧控制面端口，D 据此发起 GET_META 等请求
    remote_port: int
    # P 侧 engine ID，用于在多 engine 场景中确认来源
    remote_engine_id: str
    # P 侧该请求的 request id，与 D 侧 id 可能不同，需单独携带
    remote_request_id: str
    # P 侧记录的 prompt token 数，用于对齐两端 token 区间
    remote_num_prompt_tokens: int
    # D 侧完整的 block id 列表（未按需截断），用于计算实际传输范围
    local_full_block_ids: BlockIds
    # 是否走虚拟传输（只跑通流程不真正搬数据，用于调试/压测）
    do_virtual: bool = False


@dataclass(frozen=True)
class PushReqMeta:
    """D allocation snapshot, installed before consuming completion messages."""

    # D 侧请求 id，作为 push 请求表的键
    request_id: str
    # D 侧分配的 block id 快照（按 group 分组，不可变元组）
    local_block_ids: tuple[tuple[int, ...], ...]
    # D 侧已计算的 token 数，与 P 侧进度对齐用
    num_computed_tokens: int
    # 计划从 P 传过来的外部 token 数
    num_external_tokens: int
    # 是否走虚拟传输（只跑通流程不真正搬数据）
    do_virtual: bool = False


# 【阅读提示】Push 的 P 侧 chunk 快照：
# num_computed_tokens 包含已缓存前缀；num_scheduled_tokens 是本 step 新算的 token；
# remote_worker_addresses 是 D 每个 worker 的完成通知地址。
@dataclass(frozen=True)
class PushSendReqMeta:
    """P source blocks and the prefill range scheduled for this step.

    num_computed_tokens includes the cached prefix. Locally resident prefixes
    are ready immediately; external prefixes and new tokens need layer events.
    """

    # Full D request ID, also used by completion messages.
    request_id: str
    # P 侧持有该请求 KV 的 block id（按 group 分组），是层推的源 block
    local_block_ids: tuple[tuple[int, ...], ...]
    # 本请求的 prompt token 总数，界定层推的总体范围
    num_prompt_tokens: int
    # 已计算 token 数（含已缓存前缀），层推从该位置之后开始
    num_computed_tokens: int
    # 本 step 新调度计算的 token 数，决定本 step 需要推送的层区间
    num_scheduled_tokens: int
    # D 侧 engine ID，用于定位接收方
    remote_engine_id: str
    # D 侧 scheduler 主机地址
    remote_host: str
    # D 侧 scheduler 控制面端口
    remote_port: int
    # D 侧目标 block id（按 group 分组），P 按它计算写入地址
    remote_block_ids: tuple[tuple[int, ...], ...]
    # D 侧已计算 token 数，用于两端进度对齐
    remote_num_computed_tokens: int
    # D 侧从外部复用的 token 数
    remote_num_external_tokens: int
    # D 每个 worker 的完成通知地址：(ip, port, ...) 形式的四元组
    remote_worker_addresses: tuple[tuple[int, int, int, str], ...]
    # External prefix adopted on P, distinct from D's requested transfer range.
    num_external_tokens: int = 0


class MooncakeConnectorMetadata(KVConnectorMetadata):
    """Scheduler-to-worker metadata for Mooncake KV transfers."""

    # 初始化 step 级元数据容器：把本 step 要下发给 worker 的各种请求表清空
    def __init__(self) -> None:
        # Pull 请求表：request_id -> 一次 P/D 拉取的来源/目标 block 描述
        self.requests: dict[str, ReqMeta] = {}
        # Push 请求表：request_id -> D 侧分配快照（消费完成消息前安装）
        self.push_requests: dict[str, PushReqMeta] = {}
        # Push 层推表：request_id -> P 侧本 step 的 chunk 快照
        self.push_send_requests: dict[str, PushSendReqMeta] = {}
        # P request ID -> D completion routing, including pre-dispatch aborts.
        self.push_aborted_requests: dict[str, dict[str, Any]] = {}
        # D request ID -> whether the failed metaserver call never dispatched P.
        self.push_failed_requests: dict[str, bool] = {}
        # 需要在 step 末发送完成通知的请求：request_id -> 时间戳
        self.requests_to_send: dict[str, float] = {}
        # 本 batch 内出现过的请求 id 集合，用于区分新增与跨 step 的请求
        self.reqs_in_batch: set[str] = set()

    # 登记一个新 Pull 请求：从 kv_transfer_params 中提取远端描述并落表
    def add_new_req(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        local_num_prompt_tokens: int,
        num_external_tokens: int,
        kv_transfer_params: dict[str, Any],
        local_full_block_ids: BlockIds | None = None,
    ) -> None:
        # 组装 ReqMeta 并按 request_id 存入 Pull 请求表
        self.requests[request_id] = ReqMeta(
            # D 侧分配的 block id（目标 block）
            local_block_ids=local_block_ids,
            # D 侧 prompt token 数
            local_num_prompt_tokens=local_num_prompt_tokens,
            # 需要从外部拉取的 token 数
            num_external_tokens=num_external_tokens,
            # D 侧已计算 token 数；参数缺失时按 0 处理
            num_computed_tokens=kv_transfer_params.get("num_computed_tokens", 0),
            # P 侧源 block id（必填，缺失视为参数错误）
            remote_block_ids=kv_transfer_params["remote_block_ids"],
            # P 侧主机地址
            remote_host=kv_transfer_params["remote_host"],
            # P 侧控制面端口
            remote_port=kv_transfer_params["remote_port"],
            # P 侧 engine ID
            remote_engine_id=kv_transfer_params["remote_engine_id"],
            # P 侧 request id（与本地 id 可能不同）
            remote_request_id=kv_transfer_params["remote_request_id"],
            # P 侧 prompt token 数
            remote_num_prompt_tokens=kv_transfer_params["remote_num_prompt_tokens"],
            # 未提供完整 block 表时退化为空元组，表示不需要额外裁剪
            local_full_block_ids=local_full_block_ids or tuple(),
            # 是否虚拟传输，默认 False
            do_virtual=kv_transfer_params.get("do_virtual", False),
        )

    # 登记一个新 Push 请求：记录 D 侧的分配快照供后续消费完成消息
    def add_new_push_req(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        num_external_tokens: int,
        kv_transfer_params: dict[str, Any],
    ) -> None:
        # 组装 PushReqMeta 并写入 push 请求表
        self.push_requests[request_id] = PushReqMeta(
            # D 侧请求 id
            request_id=request_id,
            # 把嵌套 list 深拷贝成嵌套 tuple，保证快照不可变
            local_block_ids=tuple(tuple(group) for group in local_block_ids),
            # D 侧已计算 token 数（必填）
            num_computed_tokens=kv_transfer_params["num_computed_tokens"],
            # 计划从 P 拉取的外部 token 数
            num_external_tokens=num_external_tokens,
            # 是否虚拟传输，默认 False
            do_virtual=kv_transfer_params.get("do_virtual", False),
        )

    # 记录 P 侧本 step 的层推 chunk；worker 在 save_kv_layer 时按层消费
    def add_new_push_send_req(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        num_prompt_tokens: int,
        num_computed_tokens: int,
        num_scheduled_tokens: int,
        kv_transfer_params: dict[str, Any],
        num_external_tokens: int = 0,
    ) -> None:
        """Snapshot one scheduled P chunk for the layerwise worker."""
        # 组装 PushSendReqMeta 并写入层推表
        self.push_send_requests[request_id] = PushSendReqMeta(
            # 用 D 侧 request id 作为完成消息的关联键
            request_id=kv_transfer_params["remote_request_id"],
            # P 侧源 block id，拷贝为不可变的嵌套元组
            local_block_ids=tuple(tuple(group) for group in local_block_ids),
            # 本请求 prompt token 总数
            num_prompt_tokens=num_prompt_tokens,
            # 已计算 token 数（含缓存前缀）
            num_computed_tokens=num_computed_tokens,
            # 本 step 新调度的 token 数
            num_scheduled_tokens=num_scheduled_tokens,
            # P 侧从外部复用的 token 数
            num_external_tokens=num_external_tokens,
            # D 侧 engine ID
            remote_engine_id=kv_transfer_params["remote_engine_id"],
            # D 侧主机地址
            remote_host=kv_transfer_params["remote_host"],
            # D 侧控制面端口
            remote_port=kv_transfer_params["remote_port"],
            # D 侧目标 block id，同样转成不可变嵌套元组
            remote_block_ids=tuple(tuple(group) for group in kv_transfer_params["remote_block_ids"]),
            # D 侧已计算 token 数
            remote_num_computed_tokens=kv_transfer_params["remote_num_computed_tokens"],
            # D 侧外部复用 token 数
            remote_num_external_tokens=kv_transfer_params["remote_num_external_tokens"],
            # D 各 worker 完成通知地址，逐项转为元组以保持不可变
            remote_worker_addresses=tuple(tuple(worker) for worker in kv_transfer_params["remote_worker_addresses"]),
        )


# 对外导出的公共类型清单，明确本模块的 API 边界
__all__ = [
    # step 级连接器元数据
    "MooncakeConnectorMetadata",
    # PCP 维度元数据
    "MooncakePCPTransferMetadata",
    # PP 维度元数据
    "MooncakePPTransferMetadata",
    # TP 维度元数据
    "MooncakeTPTransferMetadata",
    # 单 worker 握手元数据
    "MooncakeTransferMetadata",
    # DP scheduler 暴露的元数据组
    "MooncakeTransferMetadataGroups",
    # Push 的 D 侧分配快照
    "PushReqMeta",
    # Push 的 P 侧 chunk 快照
    "PushSendReqMeta",
    # Pull 的请求元数据
    "ReqMeta",
]
