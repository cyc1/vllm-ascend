# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request incarnation identities for one worker's resident sparse KV state."""

# =============================================================================
# 【源码阅读导读】稀疏 KV 请求身份注册
#
# 文件职责：
#   维护请求 ID 与稀疏 offload 状态的映射，避免跨请求串扰。
#
# 在整体链路中的位置：
#   SparseKVOffloadManager 的请求级状态管理使用。
#
# 阅读顺序 / 关键类：
#   1. RequestIdentityRegistry 的注册/查询/清理。
#
# 关键概念：
#   - 请求身份：req_id + 内部状态；
#   - 生命周期与 request_finished 对齐。
#
# 注意：
#   - 失败/取消路径要清理，避免状态泄漏。
# =============================================================================

from collections.abc import Callable

# 正 int64 owner 的上界：0 留给 padding、负数留给 dummy/sentinel，因此只发放正数。
MAX_OWNER_ID = (1 << 63) - 1


# RequestIdentityRegistry：把字符串 req_id 映射为稳定且唯一的正整数 owner_id，
# 供稀疏 KV 的 resident 行/在途计划引用，避免不同请求之间互相串扰。
# 位置：runner 持有本注册表，并注入 target 与 draft 的元数据；请求状态移除才算一次 incarnation 结束。
# 约束：owner 号在回绕前不复用；回绕点必须经 on_wrap 排空在途工作并失效所有 resident 引用。
class RequestIdentityRegistry:
    """Assign positive int64 owners, invalidating resident state before wrap.

    The runner owns this registry and shares it with target and draft metadata.
    Removing a local request releases its string key. Owners are not recycled
    within an allocation cycle: a resident row or an outstanding plan can still
    refer to a retired owner. Before wrap, ``on_wrap`` must drain outstanding
    work and invalidate every resident owner reference, including draft layers.
    Owners live at wrap stay reserved for the whole next cycle, even if their
    requests finish, since those requests can populate resident rows again.
    ``on_wrap`` may be omitted only when no resident state uses this registry.
    Only request-state removal, not removal from the scheduled batch, ends an
    incarnation. The runner's input preparation serializes all access.
    """

    def __init__(self, *, on_wrap: Callable[[], None] | None = None) -> None:
        # req_id -> owner_id 的当前映射；_next_owner_id 是下一个待发放的正数号；
        # _on_wrap 在号段回绕前排空在途工作；_reserved_owner_ids 保存回绕后仍被占用的号。
        self._owner_ids: dict[str, int] = {}
        self._next_owner_id = 1
        self._on_wrap = on_wrap
        self._reserved_owner_ids: set[int] = set()

    def get_or_create(self, req_id: str) -> int:
        # 只接受字符串 ID：req_id 会作为字典键参与身份匹配，非字符串没有身份语义。
        if not isinstance(req_id, str):
            raise TypeError("Sparse KV offload request IDs must be strings")
        # 同一请求复用已有 owner，保证其 incarnation 内编号稳定。
        owner_id = self._owner_ids.get(req_id)
        if owner_id is not None:
            return owner_id
        # 号段耗尽时回绕：先排空在途工作，再把当前全部活动 owner 保留到下一轮，
        # 之后线性探测一个未被保留的号，避免与仍在使用的行/计划冲突。
        while True:
            if self._next_owner_id > MAX_OWNER_ID:
                if len(self._owner_ids) >= MAX_OWNER_ID:
                    raise RuntimeError("Sparse KV offload has no free request owner IDs")
                if self._on_wrap is not None:
                    self._on_wrap()
                self._reserved_owner_ids = set(self._owner_ids.values())
                # Keep zero padding and the negative dummy/sentinel domain out.
                # 回绕后仍从 1 开始，跳过 0（padding）与负数（dummy/sentinel）。
                self._next_owner_id = (self._next_owner_id - 1) % MAX_OWNER_ID + 1
            owner_id = self._next_owner_id
            self._next_owner_id += 1
            if owner_id not in self._reserved_owner_ids:
                break
        # 绑定在方法内一次性发布；调用方保证访问串行，无需额外加锁。
        self._owner_ids[req_id] = owner_id
        return owner_id

    def remove(self, req_id: str) -> None:
        # 只释放字符串键；该 owner 号在本分配周期内不再发放，防止在途行/计划误指新请求。
        self._owner_ids.pop(req_id, None)

    @staticmethod
    def dummy_owner_id(row: int) -> int:
        # 虚拟行使用负 owner 号：0 是 padding、-1 是 native planner 的空行哨兵，故从 -2 起递减。
        # Zero is padding and -1 is the native planner's empty-row sentinel.
        return -2 - row
