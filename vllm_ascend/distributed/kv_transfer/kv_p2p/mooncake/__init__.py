# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm_ascend project
"""Mooncake KV-cache transfer connector (disaggregated prefill / decode)."""

# =============================================================================
# 【源码阅读导读】Mooncake V2 包导出
#
# 文件职责：
#   导出 Mooncake V2 门面、scheduler/worker 与元数据类型。
#
# 在整体链路中的位置：
#   connector.py 及外部使用方通过本包导入公共符号。
#
# 阅读顺序 / 关键类：
#   1. __all__ 导出；
#   2. 模块级兼容别名。
#
# 关键概念：
#   - 导出稳定，避免延迟导入失败。
#
# 注意：
#   - 新增公共类时同步 __all__。
# =============================================================================

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    MooncakeBaseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import (
    MooncakeBaseConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import (
    MooncakeBaseConnector,
    MooncakeConnector,
    MooncakeConnectorV2,
    MooncakePullConnector,
    MooncakePushConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakeTransferMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import (
    MooncakePullConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_scheduler import (
    MooncakePushConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    MooncakePushConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import (
    MooncakeKVConnectorStats,
)

__all__ = [
    "MooncakeTransferMetadata",
    "MooncakeBaseConnector",
    "MooncakeBaseConnectorScheduler",
    "MooncakeBaseConnectorWorker",
    "MooncakeConnector",
    "MooncakeConnectorV2",
    "MooncakeConnectorMetadata",
    "MooncakeKVConnectorStats",
    "MooncakePullConnector",
    "MooncakePullConnectorScheduler",
    "MooncakePullConnectorWorker",
    "MooncakePushConnector",
    "MooncakePushConnectorScheduler",
    "MooncakePushConnectorWorker",
]
