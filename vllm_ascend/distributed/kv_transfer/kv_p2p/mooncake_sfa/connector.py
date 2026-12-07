# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry for ordinary and SFA MooncakeConnectorV2 deployments."""

# =============================================================================
# 【源码阅读导读】Mooncake SFA 兼容连接器
#
# 文件职责：
#   保持 MooncakeConnectorV2 配置名不变，在启用 sparse_kv_offload_config 时
#   切换到 SFA/DSA 专用 scheduler/worker；否则退回普通 Pull/Push。
#
# 在整体链路中的位置：
#   kv_transfer/__init__.py 把 MooncakeConnectorV2 注册到本类
#     -> __new__ 判断 sparse offload 是否启用
#     -> 普通场景返回 MooncakeConnectorV2/PullConnector
#     -> SFA 场景返回本类，并在 _create_scheduler/_create_worker 中创建 SFA 实现。
#
# 阅读顺序 / 关键类：
#   1. __new__：普通路径与 SFA 路径的分流；
#   2. _uses_sparse_offload：读取 SparseKVOffloadConfig 并校验；
#   3. _create_scheduler / _create_worker：SFA 实现注入；
#   4. get_copy_sfa_slot_bindings / prepare_copy_sfa_decode：Copy-SFA 接口。
#
# 关键概念：
#   - SFA：Sparse Flash Attention，主 KV 与 indexer KV 分组管理；
#   - Copy-SFA：把 top-k 行复制到固定槽位，供后续 decode 复用；
#   - sparse_kv_offload_config：Decode 侧主机池与 top-k buffer 配置。
#
# 注意：
#   - SFA KV offload 要求 Pull 模式，禁止 use_layerwise；
#   - P/D 必须使用相同的原始 prompt，不能追加 P 的首 token。
# =============================================================================

from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

from vllm_ascend.ascend_config import SparseKVOffloadConfig
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import (
    MooncakeBaseConnector,
    MooncakeConnectorV2,
    MooncakePullConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakePullConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.config import validate_mooncake_sfa_config

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


# 【阅读提示】这个类本身很薄，核心是分流：
# sparse offload 关闭时，行为与 MooncakeConnectorV2/PullConnector 完全一致；
# 开启时，scheduler/worker 换成 SFA 专用实现，并禁用 use_layerwise。
class MooncakeSFACompatibleConnector(MooncakePullConnector):
    """Keep the V2 config name while isolating optional SFA policy."""

    def __new__(
        cls,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> MooncakeBaseConnector:
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        if not cls._uses_sparse_offload(vllm_config):
            if transfer.kv_connector == "MooncakePullConnector":
                return MooncakePullConnector(vllm_config, role, kv_cache_config)
            return MooncakeConnectorV2(vllm_config, role, kv_cache_config)
        if transfer.kv_connector_extra_config.get("use_layerwise", False):
            raise ValueError("Mooncake SFA KV offload requires pull mode (use_layerwise=false)")
        return super().__new__(cls)

    def _create_scheduler(
        self, vllm_config: VllmConfig, kv_cache_config: "KVCacheConfig"
    ) -> MooncakePullConnectorScheduler:
        if self._uses_sparse_offload(vllm_config):
            from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.scheduler import MooncakeSFAConnectorScheduler

            return MooncakeSFAConnectorScheduler(vllm_config, str(self.engine_id), kv_cache_config)
        return super()._create_scheduler(vllm_config, kv_cache_config)

    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: "KVCacheConfig") -> MooncakePullConnectorWorker:
        if self._uses_sparse_offload(vllm_config):
            from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.worker import MooncakeSFAConnectorWorker

            return MooncakeSFAConnectorWorker(vllm_config, str(self.engine_id), kv_cache_config)
        return super()._create_worker(vllm_config, kv_cache_config)

    # 【阅读提示】从 additional_config.sparse_kv_offload_config 读取配置并校验。
    # 注意这里不能提前初始化 AscendConfig，否则会影响普通连接器的初始化生命周期。
    @staticmethod
    def _uses_sparse_offload(vllm_config: VllmConfig) -> bool:
        # Selection must not initialize shared Ascend configuration before
        # an ordinary connector enters its original initialization lifecycle.
        additional_config = vllm_config.additional_config or {}
        config = SparseKVOffloadConfig.from_additional_config(
            vllm_config, additional_config.get("sparse_kv_offload_config", {})
        )
        validate_mooncake_sfa_config(vllm_config, config)
        return config.enabled

    def get_copy_sfa_slot_bindings(self) -> dict[str, int]:
        state = getattr(self.connector_worker, "_sfa_pd_state", None)
        return dict(state.bindings) if state is not None else {}

    def handle_preemptions(self, kv_connector_metadata) -> None:
        """Publish SFA reservations at the existing pre-attention boundary.

        Ascend calls this even without preemptions, before attention prepares
        its slots. The later pre-forward call sees the same metadata; the SFA
        worker binds it idempotently without starting READs or device copies.
        """
        super().handle_preemptions(kv_connector_metadata)
        self.prepare_sparse_kv_offload(kv_connector_metadata)

    def prepare_copy_sfa_decode(self, input_batch, slots, block_tables, dense_fills, *, restore_tails: bool):
        prepare = getattr(self.connector_worker, "prepare_copy_sfa_decode", None)
        if prepare is None:
            return restore_tails, dense_fills, None
        return prepare(input_batch, slots, block_tables, dense_fills, restore_tails=restore_tails)

    def prepare_sparse_kv_offload(self, metadata) -> None:
        prepare = getattr(self.connector_worker, "prepare_sparse_kv_offload", None)
        if prepare is not None:
            prepare(metadata)
