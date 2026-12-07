# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Select the Ascend worker while reusing the Core HiSparse scheduler."""

# =============================================================================
# 【源码阅读导读】HiSparse 连接器：保留上游调度器，替换 Worker 为 Ascend 实现
#
# 文件职责：
#   继承上游 CoreHiSparseConnector，只在一处做“按 role 分流”：
#     - Scheduler 侧：完全用父类实现（前缀/稀疏命中查询与准入逻辑不变）；
#     - Worker 侧：调用 KVConnectorBase_V1.__init__ 自行初始化，并把 connector_worker
#       换成 AscendHiSparseConnectorWorker。
#   原因：上游 Core V2 worker 假设 pageable CPU 池 + 原生 DMA，Ascend 上必须改用
#   “共享 MemFabric Host 池 + Ascend DMA”的实现。
#
# 在整体链路中的位置：
#   vLLM 通过配置名加载 HiSparseConnector -> 调度器复用 Core 实现 ->
#   worker 换为 Ascend 版，从而接入：
#     AscendHiSparseOffloadManager（接管共享 Host 区，TP0 作为 writer）、
#     _init_dma（注入 Ascend DMA 与 RecycledGroupInvalidator）、
#     _restore_pages（用 mapped registration 做 H2D）、
#     _finish_previous_step（跨 TP 同步 host 写完成）。
#   与 MooncakeConnectorV2(MemFabric) 组合时 HiSparse 必须排在前面。
#
# 阅读顺序 / 关键类：
#   1. __init__ 的 role 分支
#   2. 校验 hisparse_host_num_blocks 必须由启动配置提供
#
# 关键概念：
#   - hisparse_host_num_blocks：Ascend Host 稀疏池的块数，为 None 说明未启用 host pool；
#   - connector_scheduler / connector_worker：基类约定的两侧句柄，此处 scheduler 明确置 None。
#
# 注意：
#   - Worker 分支不能调用 super().__init__（会建上游 Core worker），因此显式调用
#     KVConnectorBase_V1.__init__ 完成基类字段初始化；
#   - 缺少 host pool 时直接抛错，避免运行到传输阶段才失败。
# =============================================================================

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector as CoreHiSparseConnector

from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker


# Ascend HiSparse 连接器：调度器侧完全沿用 Core；worker 侧自行初始化基类字段并换成
# AscendHiSparseConnectorWorker，是 Ascend 与上游 HiSparse 的唯一分叉点。
class HiSparseConnector(CoreHiSparseConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        # 【阅读提示】唯一的定制点：调度器侧完全交给父类；worker 侧绕开父类构造，
        # 只跑基类 __init__ 建立公共字段，再装 Ascend worker。
        # 这里要求 hisparse_host_num_blocks 已就绪，即 Ascend Host 稀疏池已在
        # kv_cache_config 阶段分配完成，否则 Ascend worker 无法定位 Host 区。
        # 非 worker 角色（scheduler）不需要替换实现，直接继承父类。
        if role != KVConnectorRole.WORKER:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        # worker 分支跳过父类构造（会建上游 Core worker），只调基类初始化公共字段。
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        # Host 池块数必须在 kv_cache_config 阶段已确定，缺失说明未启用 HiSparse host pool。
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        # worker 侧没有独立的调度器句柄。
        self.connector_scheduler = None
        # 安装 Ascend worker，后续 initialize 时接管共享 Host 区与 DMA。
        self.connector_worker = AscendHiSparseConnectorWorker(vllm_config, kv_cache_config)
