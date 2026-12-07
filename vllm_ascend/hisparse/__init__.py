# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HiSparse cache operations, layouts and Core backend integration."""

# 包级说明：hisparse 子包按 Host 池/镜像、PCP 分片、回收失效、worker 与 connector 拆分；
# 本 __init__ 不含导出逻辑，使用方按需从具体模块直接导入。
