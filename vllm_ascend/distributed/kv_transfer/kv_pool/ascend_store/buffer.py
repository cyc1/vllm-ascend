# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Memory geometry shared by pool workers and transport backends."""

# =============================================================================
# 【源码阅读导读】AscendStore buffer 描述
#
# 文件职责：
#   定义 BufferDescriptor / MemoryLocation，统一 Host/Device 注册区间。
#
# 在整体链路中的位置：
#   各 backend 的 register_buffer 与 batch copy 使用。
#
# 阅读顺序 / 关键类：
#   1. MemoryLocation；
#   2. BufferDescriptor；
#   3. buffer_arrays。
#
# 关键概念：
#   - Host buffer 需要 checked registration；
#   - Device buffer 直接注册 NPU 地址。
#
# 注意：
#   - 地址/长度必须与 KV cache 生命周期一致，不能注册临时视图。
# =============================================================================

from dataclasses import dataclass
from enum import Enum

# Device registration includes an aligned slab prefix. Host ranges must never
# be rounded down: bytes before a Host allocation do not belong to the pool.
DEVICE_BUFFER_ALIGNMENT = 2 * 1024 * 1024


class MemoryLocation(Enum):
    """Location of the local memory addressed by a pool transfer."""

    HOST = "host"
    DEVICE = "device"


@dataclass(frozen=True, kw_only=True)
class BufferDescriptor:
    address: int
    size_bytes: int
    memory_location: MemoryLocation = MemoryLocation.DEVICE
    alignment_bytes: int = 1

    def __post_init__(self) -> None:
        alignment = self.alignment_bytes
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("Pool buffer alignment must be a positive power of two")
        if self.address <= 0 or self.size_bytes <= 0:
            raise ValueError("Pool buffer address and size must be positive")
        if self.address % alignment:
            raise ValueError(f"Pool buffer address must be aligned to {alignment} bytes")


def buffer_arrays(buffers: list[BufferDescriptor]) -> tuple[list[int], list[int]]:
    """Lower registration descriptors only at the SDK boundary."""
    return [buffer.address for buffer in buffers], [buffer.size_bytes for buffer in buffers]
