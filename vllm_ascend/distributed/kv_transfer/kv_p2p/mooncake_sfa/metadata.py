# SPDX-License-Identifier: Apache-2.0
"""Local SFA row reservations; the cross-host handshake stays Mooncake's."""

# =============================================================================
# 【源码阅读导读】Mooncake SFA 元数据：在 V2 Mooncake 元数据上附加 Copy-SFA 槽位
#
# 文件职责：
#   定义 SFA 场景专用的 metadata 结构，在 V2 Mooncake Pull 的 MooncakeConnectorMetadata
#   与 ReqMeta 基础上，为每个请求附加 copy_sfa_slot（Copy-SFA 目标槽位）。
#   跨主机 handshake 仍完全复用 Mooncake 的元数据，这里只增加本地槽位绑定。
#
# 在整体链路中的位置：
#   属于 D2RH/SFA 扩展，依赖 V2 包 kv_p2p/mooncake/metadata.py。由
#   mooncake_sfa/scheduler.py 在 build_connector_meta 时创建/扩展，再交给
#   mooncake_sfa/worker.py 与 staging.py 使用；connector.py 只负责分流。
#
# 阅读顺序 / 关键类：
#   1. MooncakeSFAReqMeta：ReqMeta + copy_sfa_slot
#   2. MooncakeSFAConnectorMetadata.from_mooncake：把普通 V2 metadata 无损扩展为 SFA 版本
#   3. add_new_req：创建请求时按 bindings 绑定槽位
#
# 关键概念：
#   - Copy-SFA：Decode 侧把 top-k 行复制到固定 slot，后续 decode 复用该 slot；
#     copy_sfa_slot 就是“该请求使用哪个 slot”的本地索引。
#   - bindings：request_id → slot 的映射，由 scheduler 侧生成，worker 侧只读。
#
# 注意：
#   - from_mooncake 通过 vars 复制所有公共字段以兼容未来新增字段；
#     requests 需要逐个重建为 MooncakeSFAReqMeta，不能直接共享。
#   - 槽位是本地概念，不参与跨节点协议；不要把它写进 Mooncake handshake。
# =============================================================================

from dataclasses import dataclass
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import MooncakeConnectorMetadata, ReqMeta


# 【阅读提示】在 V2 Pull 的 ReqMeta 上仅追加一个字段：copy_sfa_slot。None 表示
# 该请求不使用 Copy-SFA 槽位；其余字段（block ids/远端地址/拓扑）全部沿用 Mooncake。
@dataclass
class MooncakeSFAReqMeta(ReqMeta):
    copy_sfa_slot: int | None = None


# 【阅读提示】SFA metadata = 普通 V2 metadata + copy_sfa_slots 绑定表。from_mooncake
# 先复制所有公共字段（保证未来新增字段也不丢），再把 requests 逐条升级为
# MooncakeSFAReqMeta；add_new_req 则在新请求加入时按 bindings 填槽位。
class MooncakeSFAConnectorMetadata(MooncakeConnectorMetadata):
    def __init__(self, bindings: dict[str, int] | None = None) -> None:
        super().__init__()
        self.copy_sfa_slots = dict(bindings or {})

    # 【阅读提示】无损升级入口：保留父类除 requests 外的所有字段与容器（共享而非
    # 深拷贝 block 列表/传输负载），仅重建 requests 并绑定 copy_sfa_slot。
    @classmethod
    def from_mooncake(
        cls, metadata: MooncakeConnectorMetadata, bindings: dict[str, int]
    ) -> "MooncakeSFAConnectorMetadata":
        """Extend the public result without repeating its assembly lifecycle."""
        result = cls(bindings)
        # Retain every public field, including fields added by future versions.
        # The public result is consumed here; its non-request containers can be
        # shared without copying the KV block lists or transport payloads.
        result.__dict__.update(vars(metadata))
        result.copy_sfa_slots = dict(bindings)
        result.requests = {
            request_id: MooncakeSFAReqMeta(**vars(request), copy_sfa_slot=bindings.get(request_id))
            for request_id, request in metadata.requests.items()
        }
        return result

    def add_new_req(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        local_num_prompt_tokens: int,
        num_external_tokens: int,
        kv_transfer_params: dict[str, Any],
        local_full_block_ids: BlockIds | None = None,
        copy_sfa_slot: int | None = None,
    ) -> None:
        super().add_new_req(
            request_id,
            local_block_ids,
            local_num_prompt_tokens,
            num_external_tokens,
            kv_transfer_params,
            local_full_block_ids,
        )
        self.requests[request_id] = MooncakeSFAReqMeta(
            **vars(self.requests[request_id]),
            copy_sfa_slot=self.copy_sfa_slots.get(request_id) if copy_sfa_slot is None else copy_sfa_slot,
        )
