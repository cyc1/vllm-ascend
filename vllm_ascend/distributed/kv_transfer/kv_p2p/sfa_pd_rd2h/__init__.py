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
# 【源码阅读导读】SFA Remote D2H 包导出
#
# 文件职责：
#   导出 SfaRemoteD2HConnector 及其 scheduler/worker 类型。
#
# 在整体链路中的位置：
#   kv_transfer/__init__.py 注册时使用。
#
# 阅读顺序 / 关键类：
#   1. 导出列表；
#   2. 模块级别名。
#
# 关键概念：
#   - 该路径使用独立 MemFabric 协议，不复用 V2 Pull/Push。
#
# 注意：
#   - 保持导出稳定。
# =============================================================================

from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group


def get_prebound_copy_sfa_slots() -> dict[str, int]:
    """Return Copy-SFA row reservations made before PD KV transfer."""
    if not has_kv_transfer_group():
        return {}
    connector = get_kv_transfer_group()
    getter = getattr(connector, "get_copy_sfa_slot_bindings", None)
    if getter is None:
        return {}
    return getter() or {}
