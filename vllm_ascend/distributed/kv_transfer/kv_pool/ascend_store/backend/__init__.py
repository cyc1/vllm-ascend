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
#

# =============================================================================
# 【源码阅读导读】AscendStore 后端注册表
#
# 文件职责：
#   维护 backend 名称到实现类的映射，供 AscendStoreConnector 选择。
#
# 在整体链路中的位置：
#   extra_config.backend = mooncake/memcache/yuanrong。
#
# 阅读顺序 / 关键类：
#   1. 注册表；
#   2. get_backend_class。
#
# 关键概念：
#   - layerwise_data_plane 由 Backend 类声明。
#
# 注意：
#   - 新增后端时同时补注册表与文档。
# =============================================================================

import importlib
from collections.abc import Mapping
from typing import Any

backend_map: dict[str, dict[str, str]] = {
    "mooncake": {
        "name": "MooncakeBackend",
        "path": "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend",
    },
    "memcache": {
        "name": "MemcacheBackend",
        "path": "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend",
    },
    "yuanrong": {
        "name": "YuanrongBackend",
        "path": "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.yuanrong_backend",
    },
}


def get_backend_class(backend_name: str) -> type[Any] | None:
    """Resolve a backend without constructing its store client."""
    return _load_backend_class(backend_name.strip().lower())


def resolve_backend(extra_config: Mapping[str, Any]) -> tuple[str, type[Any] | None]:
    """Resolve the configured name and class, preserving strict whitespace validation."""
    backend_name = str(extra_config.get("backend", "mooncake")).lower()
    return backend_name, _load_backend_class(backend_name)


def _load_backend_class(backend_name: str) -> type[Any] | None:
    backend = backend_map.get(backend_name)
    if backend is None:
        return None
    return getattr(importlib.import_module(backend["path"]), backend["name"])
