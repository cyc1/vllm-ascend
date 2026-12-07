# SPDX-License-Identifier: Apache-2.0
"""Mooncake/SFA startup policy without connector or worker imports.

Connector entry points call this policy after parsing Ascend configuration.
Keep runtime imports independent of AscendConfig to avoid re-entering its
initialization through the KV-transfer package.
"""

# =============================================================================
# 【源码阅读导读】SFA 配置校验
#
# 文件职责：
#   校验 MooncakeConnectorV2 + sparse_kv_offload_config 的组合约束。
#
# 在整体链路中的位置：
#   MooncakeSFACompatibleConnector._uses_sparse_offload 调用。
#
# 阅读顺序 / 关键类：
#   1. validate_mooncake_sfa_config；
#   2. 与 use_layerwise/P/D 角色/模型能力的互斥检查。
#
# 关键概念：
#   - SFA 只支持 Pull；
#   - 不允许 use_layerwise；
#   - 需要 sparse_kv_offload_config.enabled。
#
# 注意：
#   - 启动期 fail-fast，避免运行到一半才发现配置不兼容。
# =============================================================================

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import SparseKVOffloadConfig


def validate_mooncake_sfa_config(vllm_config: VllmConfig, sparse_config: SparseKVOffloadConfig) -> None:
    """Check transport combinations while the outer connector is still visible."""
    if not sparse_config.enabled:
        return
    transfer = vllm_config.kv_transfer_config
    connector = getattr(transfer, "kv_connector", None)
    if connector == "MultiConnector" and (
        transfer.has_connector("MooncakeConnectorV2") or transfer.has_connector("MooncakePullConnector")
    ):
        raise ValueError("Mooncake SFA KV offload currently requires a direct connector, not MultiConnector")
    if connector == "MooncakePullConnector":
        raise ValueError("Mooncake SFA KV offload requires kv_connector='MooncakeConnectorV2'")
    if connector != "MooncakeConnectorV2":
        return
    # Ascend always constructs Model Runner V2; current vLLM has no runner toggle.
    if sparse_config.use_fused_overlap:
        raise ValueError("Mooncake SFA KV offload currently requires LIM + Copy-SFA")
    speculative = getattr(vllm_config, "speculative_config", None)
    if speculative is not None and speculative.method == "dspark":
        raise ValueError("Mooncake SFA KV offload has not adapted the DSpark remote prompt protocol")
    # Device main KV alone does not reset a failed remote PD handoff. Require
    # fail until the connector supports recovery to local prefill.
    if transfer.is_kv_consumer and getattr(transfer, "kv_load_failure_policy", "fail") != "fail":
        raise ValueError(
            "Mooncake SFA KV offload consumers require kv_load_failure_policy='fail'; "
            "failed PD recovery to local prefill is not supported, including keep_device_kv_cache=True"
        )
