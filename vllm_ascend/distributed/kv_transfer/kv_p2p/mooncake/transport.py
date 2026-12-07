# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MemFabric transport shared by Mooncake Pull and Push workers."""

# =============================================================================
# 【源码阅读导读】Mooncake MemFabric 传输适配
#
# 文件职责：
#   为 Pull/Push worker 提供 MemFabric 传输引擎选择：
#   根据角色/协议配置 GlobalMemfabricTE，并注册 buffer。
#
# 在整体链路中的位置：
#   transfer_backend=memfabric 时由 connector 选择 _MemFabricPullWorker/_MemFabricPushWorker。
#
# 阅读顺序 / 关键类：
#   1. _MemFabricTransport._get_transfer_engine；
#   2. _register_transfer_buffers；
#   3. role/protocol 映射。
#
# 关键概念：
#   - store_server_role：由传输目标发布 session；
#   - protocol：device_urma/device_sdma 等。
#
# 注意：
#   - MemFabric 的 configure 必须先于 get_transfer_engine。
# =============================================================================

# 第三方：torch 仅用于取当前 NPU 设备号，MemFabric 需按设备注册 buffer
import torch

# 本仓库：复用 Mooncake worker 的基类生命周期，并接入进程级 MemFabric 单例
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.utils.memfabric_transfer_engine import (
    MEMFABRIC_ROLE_DECODE,
    MEMFABRIC_ROLE_PREFILL,
    MemfabricBackend,
    global_memfabric_te,
)


class _MemFabricTransport(MooncakeBaseConnectorWorker):
    # 覆写基类的引擎创建钩子：基类负责生命周期，这里只决定用哪种 MemFabric 角色/协议
    def _get_transfer_engine(self, device_name: str | None) -> MemfabricBackend:
        # extra config 可能为 None；统一用 {} 兜底，避免后续 .get 报错
        extra = self.kv_transfer_config.kv_connector_extra_config or {}
        # 协议默认 device_urma（950PR/950DT）；A3 节点通过配置覆盖为 sdma/device_rdma
        protocol = extra.get("memfabric_transfer_protocol", "device_urma")
        global_memfabric_te.configure(
            # 角色决定数据方向：consumer(D) 读、producer(P) 写；进程内只能绑定一次
            role=MEMFABRIC_ROLE_DECODE if self.kv_transfer_config.is_kv_consumer else MEMFABRIC_ROLE_PREFILL,
            # 绑定当前 NPU：注册的 buffer 与该设备的内存域对应
            device_id=torch.npu.current_device(),
            transfer_protocol=protocol,
            # The target of the transfer publishes the MemFabric session.
            # 拉取模式下 P 是被读端（数据源），由 P 发布 session；层推模式下 D 是被写端，改由 D 发布
            store_server_role=MEMFABRIC_ROLE_DECODE if extra.get("use_layerwise") else MEMFABRIC_ROLE_PREFILL,
        )
        # 用本机可达 IP 作为 hostname；get_transfer_engine 内部会校验与首次一致
        return global_memfabric_te.get_transfer_engine(self.side_channel_host)

    def _register_transfer_buffers(self, ptrs: list[int], lengths: list[int]) -> None:
        # ptrs/lengths 一一对应，表示若干段连续 KV 内存；MemFabric 只允许注册一次
        global_memfabric_te.register_buffer(ptrs, lengths)
