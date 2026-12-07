# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The layerwise data-plane interface implemented by every backend plane."""

# =============================================================================
# 【源码阅读导读】Layerwise 数据面抽象
#
# 文件职责：
#   定义 layerwise plane 接口：保存/加载/提交/撤销。
#
# 在整体链路中的位置：
#   block_key 与 gva 两种 plane 实现同一接口。
#
# 阅读顺序 / 关键类：
#   1. Plane 基类；
#   2. 保存/加载回调；
#   3. 生命周期方法。
#
# 关键概念：
#   - plane：一层 KV 的实际数据面；
#   - block_key plane 以 key 为单位，gva plane 以地址为单位。
#
# 注意：
#   - 新数据面只需实现 plane 接口，不要改上层调度逻辑。
# =============================================================================

from __future__ import annotations

# ABC 提供抽象基类语义，abstractmethod 强制子类实现。
from abc import ABC, abstractmethod
# 仅用于类型检查的导入开关。
from typing import TYPE_CHECKING

# 只在类型检查时导入 ReqMeta，避免运行时循环依赖。
if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta


# 数据面接口：worker 保留通用簿记，plane 只负责后端相关的会话与地址准备。
class LayerwiseDataPlane(ABC):
    """Step-level protocol for one layerwise backend data plane.

    The layerwise worker delegates the plane-specific parts of a transfer
    step to this interface and keeps the shared machinery (key construction,
    store I/O helpers, session tracking) on itself. Implementations hold a
    worker reference and must resolve worker helpers at call time instead of
    caching bound methods, so swapping a helper keeps affecting the whole
    step.
    """

    # 子类必须实现：准备本步各 group 的请求视图与读写会话。
    @abstractmethod
    def prepare_sessions(self, requests: list[ReqMeta]) -> dict[int, list[ReqMeta]]:
        """Prepare the step's transfers before the per-layer save loop.

        Implementations open pool sessions and/or resolve backend transfer
        targets here, holding their own internal ordering invariants.
        Returns the per-group request views the save/load loops consume; an
        empty dict means the loops keep the requests unchanged.
        """

    # 子类必须实现：本步结束时释放或结转池侧 load 会话。
    @abstractmethod
    def finish_sessions(self) -> None:
        """Release the step's pool-side load sessions."""
