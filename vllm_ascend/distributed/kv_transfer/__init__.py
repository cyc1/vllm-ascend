#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# =============================================================================
# 【源码阅读导读】KV Connector 注册总入口
#
# 文件职责：
#   把 vLLM-Ascend 提供的 KV 连接器注册到 vLLM 的 KVConnectorFactory /
#   OffloadingSpecFactory，使 --kv-transfer-config 里的字符串配置能够
#   解析到 Ascend 的具体实现。
#
# 在整体链路中的位置：
#   vllm_ascend.register_connector()
#     -> 本文件 register_connector()
#     -> KVConnectorFactory.register_connector(name, module_path, class_name)
#     -> 运行时由 vLLM 按 kv_connector 配置名实例化。
#
# 阅读顺序：
#   1. 先看本文件的注册表，建立“配置名 -> 类 -> 场景”的全局映射；
#   2. 再看 kv_p2p/mooncake/connector.py，理解 Pull/Push 门面；
#   3. 然后看 kv_pool/ascend_store/ascend_store_connector.py，理解池化；
#   4. 最后看 kv_pool/kv_offload/ 与 hisparse，理解卸载和特殊路径。
#
# 关键概念：
#   - config name：--kv-transfer-config 中的 kv_connector 字段；
#   - class-name alias：MultiConnector 用类名聚合统计，因此需要双注册；
#   - override：vllm-ascend 接管上游同名连接器时的显式覆盖。
#
# 注意：
#   - register_connector 对重复注册敏感；覆盖必须先 pop；
#   - 新增连接器时，同时考虑是否需要类名别名；
#   - 用户可见变更需要补 release note（见 AGENTS.md）。
# =============================================================================

from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.logger import logger


# 【阅读提示】注册一个连接器，并在配置名与类名不一致时同时注册类名别名。
# 典型场景：MooncakeConnectorV2 的配置名与 MooncakeSFACompatibleConnector 类名不同，
# 但 MultiConnector 的统计按 __class__.__name__ 索引，所以两个 key 都要能解析到
# 同一个实现，否则统计重建会抛 ValueError。
def _register_with_class_name_alias(name: str, module_path: str, class_name: str, *, override: bool = False) -> None:
    """Register a connector under its config name and, when they differ, under
    its class name as well.

    MultiConnector keys transfer stats by ``__class__.__name__`` and resolves
    those keys through KVConnectorFactory, which is otherwise indexed by the
    ``kv_connector`` config name. Without the class-name alias, stats
    reconstruction raises ValueError and tears down EngineCore.

    Each registration key needs its own override switch, because
    ``register_connector`` rejects duplicates:

    - ``override=True`` replaces an existing entry under the **config name**
      (used when vllm-ascend takes over an upstream connector). This is the
      only supported way to re-register a name, and it is never silent: the
      caller asks for it explicitly.
    - The **class-name** entry is popped only when this connector is the one
      claiming that class name, after warning if another connector already
      holds it.
    """
    if override:
        KVConnectorFactory._registry.pop(name, None)
    KVConnectorFactory.register_connector(name, module_path, class_name)
    if class_name != name:
        if class_name in KVConnectorFactory._registry:
            logger.warning(
                "Class name '%s' is already registered under a different "
                "config name; overriding it with the alias for module %s.",
                class_name,
                module_path,
            )
        KVConnectorFactory._registry.pop(class_name, None)
        KVConnectorFactory.register_connector(class_name, module_path, class_name)


def register_connector():
    # 【阅读提示】第一组：接管 vLLM 原生 Offloading 的“规格工厂”。
    # Scheduler 侧的 manager 仍复用上游；Worker 侧换成 NPU 实现，
    # 使用 torch.npu stream 与 Ascend batched memcpy。
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    for name, class_name in (
        ("CPUOffloadingSpec", "NPUOffloadingSpec"),
        ("TieringOffloadingSpec", "NPUTieringOffloadingSpec"),
    ):
        OffloadingSpecFactory._registry.pop(name, None)
        OffloadingSpecFactory.register_spec(
            name,
            "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu",
            class_name,
        )

    # 【阅读提示】第二组：Ascend 自己的 MultiConnector。
    # 它负责子连接器排序、HMA 校验、HiSparse/AscendStore 生命周期等，
    # 是组合多个连接器时的统一入口。
    if "MultiConnector" in KVConnectorFactory._registry:
        KVConnectorFactory._registry.pop("MultiConnector")
    KVConnectorFactory.register_connector(
        "MultiConnector", "vllm_ascend.distributed.kv_transfer.ascend_multi_connector", "AscendMultiConnector"
    )

    # 【阅读提示】第三组：HiSparse 稀疏注意力 Host 镜像连接器。
    # 它覆盖上游同名连接器，Worker 侧使用 Ascend 的 Host pool/DMA 实现。
    if "HiSparseConnector" in KVConnectorFactory._registry:
        _register_with_class_name_alias(
            "HiSparseConnector", "vllm_ascend.hisparse.connector", "HiSparseConnector", override=True
        )

    # 【阅读提示】第四组：PD 分离（P2P）连接器。
    # V1 是旧版单体实现；V2 是推荐的结构化实现（Pull/Push）；
    # D2RH 是 P HBM -> D DRAM -> D HBM 的两级搬运。
    KVConnectorFactory.register_connector(
        "MooncakeConnectorV1", "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector", "MooncakeConnector"
    )

    KVConnectorFactory.register_connector(
        "MooncakeD2RHConnectorV1",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_d2rh_connector",
        "MooncakeD2RHConnectorV1",
    )

    # 【阅读提示】V2 同时支持 Pull（默认）和 Push（use_layerwise=true）。
    # 这里同时注册配置名和类名别名，保证 MultiConnector 统计可解析。
    _register_with_class_name_alias(
        "MooncakeConnectorV2",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector",
        "MooncakeSFACompatibleConnector",
    )

    KVConnectorFactory.register_connector(
        "MooncakePullConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector",
        "MooncakeSFACompatibleConnector",
    )

    KVConnectorFactory.register_connector(
        "MooncakePushConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector",
        "MooncakePushConnector",
    )

    KVConnectorFactory.register_connector(
        "MooncakeHybridConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector",
        "MooncakeConnector",
    )

    # 【阅读提示】第五组：KV Pool（AscendStore）。
    # 兼容旧配置名 MooncakeConnectorStoreV1，新部署建议直接用 AscendStoreConnector。
    KVConnectorFactory.register_connector(
        "MooncakeConnectorStoreV1",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector",
        "AscendStoreConnector",
    )

    KVConnectorFactory.register_connector(
        "AscendStoreConnector",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector",
        "AscendStoreConnector",
    )

    KVConnectorFactory.register_connector(
        "MooncakeLayerwiseConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector",
        "MooncakeLayerwiseConnector",
    )

    # 【阅读提示】第六组：外部 UCM 与 NPU Offloading/PreemptOffload。
    # UCMConnectorV1 是外部 ucm 库的透传封装；OffloadingConnector 只替换
    # worker 侧规范化边界，复用上游 scheduler/manager/metrics 生命周期。
    _register_with_class_name_alias(
        "UCMConnector",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ucm_connector.connector",
        "UCMConnectorV1",
    )

    # vLLM's native offloading worker assumes attention KV caches are packed
    # into one Tensor. Ascend keeps K/V as separate tensors, so replace only
    # the connector's worker-side canonicalization boundary while reusing the
    # upstream scheduler, manager, metrics, and transfer lifecycle.
    _register_with_class_name_alias(
        "OffloadingConnector",
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector",
        "AscendOffloadingConnector",
        override=True,
    )

    # No class-name alias here: this connector does not override
    # get_kv_connector_stats, so it never emits stats to reconstruct.
    KVConnectorFactory.register_connector(
        "PreemptOffloadConnector",
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.preempt_offload_connector",
        "PreemptOffloadConnectorV1",
    )

    # 【阅读提示】第七组：SFA Decode offload 专用连接器。
    # 它使用独立的 MemFabric 协议，把主 KV 拉进 SparseKVOffloadManager 的 CPU 池。
    KVConnectorFactory.register_connector(
        "SfaRemoteD2HConnector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector",
        "SfaRemoteD2HConnector",
    )
