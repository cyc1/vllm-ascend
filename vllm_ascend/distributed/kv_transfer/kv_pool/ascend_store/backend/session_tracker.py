#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#

# =============================================================================
# 【源码阅读导读】Layerwise session 生命周期跟踪
#
# 文件职责：
#   跟踪每个请求/层的 session 状态，确保 start/end/revoke 成对出现。
#
# 在整体链路中的位置：
#   被 layerwise 发送/接收线程使用。
#
# 阅读顺序 / 关键类：
#   1. SessionTracker 的注册/完成/失败；
#   2. 与请求完成事件对齐。
#
# 关键概念：
#   - 未关闭 session 会阻止资源回收；
#   - 失败路径必须 revoke。
#
# 注意：
#   - 并发访问需要锁保护；不要跨线程复用可变 session 对象。
# =============================================================================

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping


# 【阅读提示】一个请求的 layerwise 生命周期分三段：
#   1) put 已发出但未提交：记 pending_put_owners，提交成功才允许后续 chunk 读取；
#   2) 已提交的 key：进入 request_load_entries，供同请求后续 chunk 复用；
#   3) 已发起 get：记 load_key_owners，最后一个 owner 结束时才真正 end session。
# 失败路径必须 revoke/释放，否则 key 上的租约会阻止对象回收。
class LayerwiseSessionTracker:
    """Track backend sessions that may span chunked-prefill steps."""

    def __init__(self) -> None:
        # RLock：释放路径会嵌套调用内部 _locked 辅助函数
        self._lock = threading.RLock()
        # req -> {key: (group_id, block_index)}：该请求已提交、后续 chunk 可读的 key
        self._request_load_entries: dict[str, dict[str, tuple[int, int]]] = {}
        # key -> {req: (group_id, block_index)}：put 已登记但尚未 commit 的归属
        self._pending_put_owners: dict[str, dict[str, tuple[int, int]]] = {}
        # key -> 仍在读该 key 的请求集合；空集合时才能 end session
        self._load_key_owners: dict[str, set[str]] = {}

    # 按 (group_id, block_index) 位置去重：同一块被新 key 替换时，
    # 旧 key 必须从 entries 中删除，避免同一位置出现两个候选。
    @staticmethod
    def _replace_block_entries(
        entries: dict[str, tuple[int, int]],
        replacements: list[tuple[str, tuple[int, int]]],
    ) -> None:
        if not replacements:
            return
        # 位置 -> key 的反向索引，用于 O(1) 找到被替换的旧 key
        keys_by_position = {position: key for key, position in entries.items()}
        for key, position in replacements:
            # 该 key 之前占用的位置要释放，否则会残留旧映射
            old_position = entries.get(key)
            if old_position is not None:
                del keys_by_position[old_position]
            # 该位置已有其它 key：替换掉它，保证一个 block 位置只有一个 key
            replaced_key = keys_by_position.get(position)
            if replaced_key is not None:
                del entries[replaced_key]
            entries[key] = position
            keys_by_position[position] = key

    # put 发出后登记归属；此时 key 还不可读，只有 commit 后才进入 load 集合
    def register_put_keys(self, req_id: str, entries: Iterable[tuple[str, int]], group_id: int = 0) -> None:
        """Remember which requests should consume a key after commit succeeds."""
        with self._lock:
            for key, block_index in entries:
                self._pending_put_owners.setdefault(key, {})[req_id] = (group_id, block_index)

    # 提交成功：把 pending 归属提升为各请求的 load 条目，供后续 chunk 读取
    def commit_put_keys(self, keys: Iterable[str]) -> None:
        """Promote committed keys into each owner's future load set."""
        with self._lock:
            updates: dict[str, list[tuple[str, tuple[int, int]]]] = {}
            for key in keys:
                # pop 即"消费"：同一 key 只会被提交一次，避免重复登记
                request_entries = self._pending_put_owners.pop(key, {})
                for req_id, block_index in request_entries.items():
                    updates.setdefault(req_id, []).append((key, block_index))
            for req_id, replacements in updates.items():
                entries = self._request_load_entries.setdefault(req_id, {})
                self._replace_block_entries(entries, replacements)

    # 提交失败/中断：只丢弃 pending 归属，key 从未进入可读集合
    def revoke_put_keys(self, keys: Iterable[str]) -> None:
        with self._lock:
            for key in keys:
                self._pending_put_owners.pop(key, None)

    # 合并"本轮远端命中"与"之前 chunk 已提交"的条目，只返回当前组，
    # 这样同一请求跨 chunk 可以复用前缀，而不同组不会串 key。
    def prepare_load_entries(
        self,
        req_id: str,
        current_entries: Iterable[tuple[str, int]],
        group_id: int = 0,
    ) -> list[tuple[str, int]]:
        """Merge current remote hits with keys committed by earlier chunks."""
        with self._lock:
            entries = self._request_load_entries.setdefault(req_id, {})
            self._replace_block_entries(entries, [(key, (group_id, index)) for key, index in current_entries])
            return [(key, index) for key, (group, index) in entries.items() if group == group_id]

    # 记录 get 结果：成功则登记 owner；失败直接清空该 key 的全部 owner，
    # 因为失败意味着数据不可用，所有持有者都必须放弃这次 session。
    def record_get_result(
        self,
        key: str,
        req_ids: Iterable[str],
        *,
        succeeded: bool,
    ) -> None:
        with self._lock:
            if succeeded:
                self._load_key_owners.setdefault(key, set()).update(req_ids)
            else:
                self._load_key_owners.pop(key, None)

    # get-start 失败时只释放参与本次尝试的 owner；仍被其它请求持有的 key 保留，
    # 返回的 keys 是 owner 已清空、可以真正 end session 的 key。
    def release_failed_get_attempts(
        self,
        request_ids_by_key: Mapping[str, Iterable[str]],
    ) -> list[str]:
        """Release only owners involved in a failed get-start attempt."""
        with self._lock:
            keys_to_end: list[str] = []
            for key, req_ids in request_ids_by_key.items():
                owners = self._load_key_owners.get(key)
                # 没有 owner 记录说明 session 早已释放，直接视为可 end
                if owners is None:
                    keys_to_end.append(key)
                    continue
                owners.difference_update(req_ids)
                if not owners:
                    keys_to_end.append(key)
                    del self._load_key_owners[key]
            return keys_to_end

    # 无锁版本：调用方必须已持有 self._lock（RLock 可重入）
    def _release_active_owners_locked(self, req_ids: set[str]) -> list[str]:
        keys_to_end: list[str] = []
        for key, owners in list(self._load_key_owners.items()):
            owners.difference_update(req_ids)
            # 最后一个 owner 消失时才把 key 交还给调用方去 end session
            if not owners:
                keys_to_end.append(key)
                del self._load_key_owners[key]
        return keys_to_end

    # 可重试失败：只结束活跃 session，保留 request entries，重试时还能复用已提交 key
    def release_for_retry(self, req_ids: set[str]) -> list[str]:
        """Release active sessions while retaining request entries for retry."""
        if not req_ids:
            return []
        with self._lock:
            return self._release_active_owners_locked(req_ids)

    # 终态（完成/取消）：结束 session 并删除该请求的所有状态，防止泄漏
    def release_terminal(self, req_ids: set[str]) -> list[str]:
        """Release sessions and delete all state owned by terminal requests."""
        if not req_ids:
            return []
        with self._lock:
            keys_to_end = self._release_active_owners_locked(req_ids)
            # 清掉该请求的已提交 key 集合
            for req_id in req_ids:
                self._request_load_entries.pop(req_id, None)
            # 清掉该请求尚未 commit 的 put 归属；key 无其它 owner 时整个条目删除
            for key, owners in list(self._pending_put_owners.items()):
                for req_id in req_ids:
                    owners.pop(req_id, None)
                if not owners:
                    del self._pending_put_owners[key]
            return keys_to_end
