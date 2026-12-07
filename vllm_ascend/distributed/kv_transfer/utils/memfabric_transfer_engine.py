# SPDX-License-Identifier: Apache-2.0
"""Process-wide MemFabric transfer-engine initialization.

This module is intentionally separate from ``mooncake_transfer_engine`` so
the existing Mooncake singleton and its initialization contract remain
unchanged.
"""

# =============================================================================
# 【源码阅读导读】MemFabric TransferEngine 的进程级单例（与 Mooncake 的差异）
#
# 文件职责：
#   提供与 mooncake_transfer_engine 同构的 MemFabric 后端封装：
#     - GlobalMemfabricTE.configure：在创建引擎之前**先绑定** role（Prefill/Decode）、
#       device_id、传输协议与 store_server_role，且不允许重复配置；
#     - get_transfer_engine：按配置懒建引擎，并记住 hostname；
#     - register_buffer：注册本地内存段（只支持一次）。
#   另含 MemfabricBackend，把 MemFabric 的返回值统一归一化为 0/-1。
#
# 在整体链路中的位置：
#   PD 分离类连接器（MooncakeConnectorV2 的 MemFabric 变体、SfaRemoteD2H 等）
#   在 worker 启动时调用 global_memfabric_te.configure(...)，随后用
#   global_memfabric_te.get_transfer_engine(hostname) 拿引擎做 batch_transfer_sync_*。
#
# 阅读顺序 / 关键类：
#   1. MemfabricBackend            —— 返回值归一化与错误日志
#   2. GlobalMemfabricTE.configure —— 一次性角色/设备/协议绑定
#   3. get_transfer_engine         —— 懒建 + hostname 一致性校验
#   4. _build_engine               —— 调用 memfabric_hybrid 完成 initialize
#   5. register_buffer             —— 本地内存注册
#
# 关键概念：
#   - store_server_role：由哪个角色充当配置中心（默认 Prefill）；
#   - transfer_protocol：sdma / device_rdma（A3 节点）、device_urma（950PR&950DT）；
#   - unique_id = "{hostname}:{rpc_port}"：对端用来定位本进程的握手标识；
#   - MemFabric 用 store_url（tcp://hostname）+ role + data_op_type 初始化，
#     与 Mooncake 的 "P2PHANDSHAKE" + "ascend" 协议风格不同。
#
# 注意：
#   - configure 的四个参数一旦设定就不可更改，进程内只能有一种角色；
#   - hostname 必须是数值 IPv4（对端可达），且后续调用必须与首次一致；
#   - 协议名在 configure 与 _get_transfer_protocol 两处校验，尽早失败。
# =============================================================================

# 延迟注解求值，避免类型注解在 import 阶段被求值。
from __future__ import annotations

# 引擎懒建与 buffer 注册各用一把锁，保证单例状态机串行。
import threading
# Any 仅用于类型标注。
from typing import Any

# 统一日志器：初始化参数、失败原因都通过它输出。
from vllm.logger import logger

# 后端名称常量，供 connector 选择传输后端时比较。
BACKEND_MEMFABRIC = "memfabric"
# 两个合法角色：Prefill 生产 KV，Decode 消费 KV。
MEMFABRIC_ROLE_PREFILL = "Prefill"
MEMFABRIC_ROLE_DECODE = "Decode"
# 角色白名单，configure 时用于快速校验。
_VALID_MEMFABRIC_ROLES = (MEMFABRIC_ROLE_PREFILL, MEMFABRIC_ROLE_DECODE)
# MemFabric data-path protocol, selected via kv_connector_extra_config so this
# module never needs to branch on machine type: sdma/device_rdma for A3 nodes,
# device_urma for 950PR&950DT Products.
# 合法传输协议：sdma/device_rdma 用于 A3，device_urma 用于 950PR&950DT。
_VALID_MEMFABRIC_TRANSFER_PROTOCOLS = ("sdma", "device_rdma", "device_urma")
# 默认协议与 memfabric_hybrid 库默认值保持一致，启动脚本按机器类型覆盖。
_DEFAULT_MEMFABRIC_TRANSFER_PROTOCOL = "sdma"


class MemfabricBackend:
    """Normalize the MemFabric API used by PD connectors."""

    def __init__(self, engine: Any, advertised_rpc_port: int):
        # 真实的 memfabric_hybrid.TransferEngine，由 _build_engine 构造。
        self._engine = engine
        # 本进程对外通告的 RPC 端口，用于生成 unique_id。
        self._advertised_rpc_port = advertised_rpc_port

    def get_rpc_port(self) -> int:
        # 返回构造时记录的通告端口；调用方用它拼 host:port。
        return self._advertised_rpc_port

    def register_memory(self, ptr: int, size: int) -> int:
        # 调用 native 注册接口；把任意非 0 返回统一归一化为 -1。
        return 0 if self._engine.register_memory(ptr, size) == 0 else -1

    def batch_transfer_sync_write(
        self,
        session_id: str,
        local_buffers: list[int],
        peer_buffers: list[int],
        length_list: list[int],
    ) -> int:
        # 同步批量写：local_buffers 是本地源地址，peer_buffers 是对端目的地址。
        status = self._engine.batch_transfer_sync_write(session_id, local_buffers, peer_buffers, length_list)
        # native 返回非 0：记录会话与返回码，并归一化为 -1。
        if status:
            logger.error("MemFabric WRITE failed (ret=%s) for session %s", status, session_id)
            return -1
        # 成功统一返回 0。
        return 0

    def batch_transfer_sync_read(
        self,
        session_id: str,
        local_buffers: list[int],
        peer_buffers: list[int],
        length_list: list[int],
    ) -> int:
        # 同步批量读：local_buffers 是本地目的地址，peer_buffers 是远端源地址。
        ret = self._engine.batch_transfer_sync_read(
            session_id,
            local_buffers,
            peer_buffers,
            length_list,
        )
        # native 返回非 0：记录失败并归一化为 -1。
        if ret != 0:
            logger.error(
                "MemFabric batch_transfer_sync_read failed (ret=%s) for session %s",
                ret,
                session_id,
            )
            return -1
        # 成功统一返回 0。
        return 0


class GlobalMemfabricTE:
    """Lazily create one role-bound MemFabric engine per process."""

    def __init__(self):
        # 真正的 MemFabric 后端包装；None 表示尚未初始化。
        self._engine: MemfabricBackend | None = None
        # configure 绑定的角色：Prefill 或 Decode。
        self._role: str | None = None
        # 由哪个角色充当配置中心，默认 Prefill。
        self._store_server_role = MEMFABRIC_ROLE_PREFILL
        # 绑定的 NPU 设备号。
        self._device_id: int | None = None
        # 绑定的传输协议名（sdma/device_rdma/device_urma）。
        self._transfer_protocol: str | None = None
        # 首次建引擎时使用的 hostname；后续必须一致。
        self._hostname: str | None = None
        # 对端定位本进程的标识：hostname:rpc_port。
        self._unique_id: str | None = None
        # 是否已完成 buffer 注册；MemFabric 只支持注册一次。
        self._is_buffer_registered = False
        # 引擎懒建锁与 buffer 注册锁。
        self._engine_lock = threading.Lock()
        self._register_buffer_lock = threading.Lock()

    @property
    def unique_id(self) -> str:
        # 未初始化时没有 unique_id，直接报错，避免调用方拿到 None。
        if self._unique_id is None:
            raise RuntimeError("MemFabric transfer engine has not been initialized")
        # 返回 hostname:rpc_port。
        return self._unique_id

    def configure(
        self,
        *,
        role: str,
        device_id: int,
        transfer_protocol: str | None = None,
        store_server_role: str = MEMFABRIC_ROLE_PREFILL,
    ) -> None:
        """Bind this process singleton to one MemFabric role, device and protocol.

        ``transfer_protocol`` comes from
        ``kv_connector_extra_config["memfabric_transfer_protocol"]`` and selects
        the data path: ``sdma``/``device_rdma`` for A3 nodes, ``device_urma``
        for 950PR&950DT Products. It defaults to ``sdma``, the memfabric_hybrid library
        default, so launch scripts pick the value per machine type instead of
        this module branching on hardware.
        """
        # 【阅读提示】配置期校验与幂等：role / store_server_role / device_id / protocol
        # 全部校验通过后写入单例。再次调用必须参数完全一致，否则报错，
        # 因为一个进程只对应一个 MemFabric 角色与设备。
        # 校验角色必须是 Prefill/Decode 之一。
        if role not in _VALID_MEMFABRIC_ROLES:
            raise ValueError(f"Invalid MemFabric role {role!r}; expected one of {_VALID_MEMFABRIC_ROLES}")
        # 校验配置中心角色同样合法。
        if store_server_role not in _VALID_MEMFABRIC_ROLES:
            raise ValueError(f"Invalid MemFabric store_server_role {store_server_role!r}")
        # 设备号必须非负。
        if device_id < 0:
            raise ValueError(f"MemFabric device_id must be non-negative, got {device_id}")
        # 协议名统一转小写去空格；未显式指定时用默认 sdma。
        protocol = (transfer_protocol or _DEFAULT_MEMFABRIC_TRANSFER_PROTOCOL).strip().lower()
        # 协议必须在白名单内。
        if protocol not in _VALID_MEMFABRIC_TRANSFER_PROTOCOLS:
            raise ValueError(
                f"Invalid MemFabric transfer_protocol={transfer_protocol!r}; "
                f"expected one of {_VALID_MEMFABRIC_TRANSFER_PROTOCOLS}"
            )

        # 加锁保护单例配置状态。
        with self._engine_lock:
            # 是否已经配置过：以 _role 是否为空判断。
            configured = self._role is not None
            # 已配置时，四个参数必须与首次完全一致，否则拒绝重配置。
            if configured and (role, device_id, protocol, store_server_role) != (
                self._role,
                self._device_id,
                self._transfer_protocol,
                self._store_server_role,
            ):
                raise RuntimeError(
                    "MemFabric transfer engine is already configured for "
                    f"role={self._role}, device_id={self._device_id}, "
                    f"transfer_protocol={self._transfer_protocol}, store_server_role={self._store_server_role}; cannot "
                    f"reconfigure it for role={role}, device_id={device_id}, "
                    f"transfer_protocol={protocol}, store_server_role={store_server_role}"
                )
            # 首次配置（或完全相同的重复配置）写入单例字段。
            self._role = role
            self._store_server_role = store_server_role
            self._device_id = device_id
            self._transfer_protocol = protocol

    def get_transfer_engine(self, hostname: str) -> MemfabricBackend:
        # 【阅读提示】懒建引擎：首次调用要求 configure 已完成（role/device 非空），
        # 建好后校验 hostname 不变；后续调用直接返回同一后端。
        # 加锁保护懒建过程。
        with self._engine_lock:
            # 首次创建：必须已 configure。
            if self._engine is None:
                # 缺少 role/device 说明 configure 未调用或未完成。
                if self._role is None or self._device_id is None:
                    raise RuntimeError("MemFabric transfer engine must be configured before initialization")
                # 记录首次 hostname。
                self._hostname = hostname
                # 真正构造并初始化 native 引擎。
                self._engine = self._build_engine(hostname)
            # 已创建：hostname 必须与首次一致，否则对端无法用同一标识找到本进程。
            elif hostname != self._hostname:
                raise RuntimeError(
                    f"MemFabric transfer engine was initialized for hostname {self._hostname!r}, not {hostname!r}"
                )
            # 返回同一后端实例。
            return self._engine

    def _get_transfer_protocol(self):
        """Map the configured protocol name to its ``TransDataOpType`` value.

        Unknown names fail fast here as well: a wrong protocol otherwise only
        surfaces later as an obscure engine initialization failure.
        """
        # 延迟导入：只有真正使用 MemFabric 时才要求安装 memfabric_hybrid。
        from memfabric_hybrid import TransDataOpType  # type: ignore

        # 协议名到 native 枚举的映射表。
        protocol_map = {
            "sdma": TransDataOpType.SDMA,
            "device_rdma": TransDataOpType.DEVICE_RDMA,
            "device_urma": TransDataOpType.DEVICE_URMA,
        }
        # 未显式配置时用默认协议。
        protocol = self._transfer_protocol or _DEFAULT_MEMFABRIC_TRANSFER_PROTOCOL
        # 再次校验，防止 configure 被绕过或字段被意外修改。
        if protocol not in protocol_map:
            raise ValueError(
                f"Invalid MemFabric transfer_protocol={protocol!r}; expected one of {sorted(protocol_map)}"
            )
        # 返回 native 枚举值。
        return protocol_map[protocol]

    def _build_engine(self, hostname: str) -> MemfabricBackend:
        # 延迟导入 memfabric_hybrid 的构造与配置函数。
        try:
            from memfabric_hybrid import (  # type: ignore
                TransferEngine,
                set_conf_store_tls,
                set_log_level,
            )
        except ImportError as exc:
            # 包装成可操作的安装提示，保留原始异常链。
            raise ImportError(
                "Please install memfabric_hybrid (memfabric-hybrid) to use MemFabric KV transfer."
            ) from exc

        # Match the MemFabric initialization sequence used by its examples.
        # 日志级别 2 与 MemFabric 示例保持一致。
        set_log_level(2)
        # 关闭配置中心 TLS（当前部署不启用）。
        set_conf_store_tls(False, "")
        # 构造 native TransferEngine（尚未 initialize）。
        raw_engine = TransferEngine()
        # MemFabric 用 tcp://hostname 作为 store_url。
        store_url = f"tcp://{hostname}"

        # 把协议名映射成 native TransDataOpType。
        data_op_type = self._get_transfer_protocol()
        # 打印初始化参数，便于排查 hostname/role/device/protocol 配置问题。
        logger.info(
            "MemFabric TransferEngine initialize: store_url=%s, unique_id=%s, role=%s, device_id=%s, data_op_type=%s",
            store_url,
            hostname,
            self._role,
            self._device_id,
            getattr(data_op_type, "name", data_op_type),
        )
        # 调用 native initialize：store_url + 本机标识 + 角色 + 设备 + 配置中心角色 + 协议。
        ret = raw_engine.initialize(
            store_url,
            hostname,
            self._role,
            self._device_id,
            store_server_role=self._store_server_role,
            data_op_type=data_op_type,
        )
        # 初始化失败：提示 hostname 必须是 peer 可达的数值 IPv4。
        if ret != 0:
            raise RuntimeError(
                "MemFabric TransferEngine initialization failed with "
                f"ret_value={ret}; hostname={hostname!r} must be a numeric IPv4 "
                "address reachable by the peer"
            )
        # 取 native 通告的 RPC 端口。
        advertised_rpc_port = raw_engine.get_rpc_port()
        # 生成对端定位本进程的 unique_id。
        self._unique_id = f"{hostname}:{advertised_rpc_port}"
        # 包装成统一的 MemfabricBackend。
        return MemfabricBackend(raw_engine, advertised_rpc_port)

    def register_buffer(self, ptrs: list[int], sizes: list[int]) -> None:
        # 【阅读提示】与 Mooncake 不同，这里只有“注册一次”语义：没有 unregister/reregister。
        # 指针与长度数量必须严格配对，注册成功后置位 _is_buffer_registered 防重复。
        # 指针数与长度数必须一致，否则 zip 会静默截断。
        if len(ptrs) != len(sizes):
            raise ValueError(f"MemFabric registration pointer/size counts differ: {len(ptrs)} != {len(sizes)}")
        # 加锁保护注册状态。
        with self._register_buffer_lock:
            # 注册前必须已经创建引擎。
            if self._engine is None:
                raise RuntimeError("MemFabric transfer engine must be initialized")
            # 已注册过：幂等返回，避免重复注册同一段内存。
            if self._is_buffer_registered:
                return
            # 逐段注册本地内存。
            for ptr, size in zip(ptrs, sizes):
                # native 注册；非 0 视为失败。
                ret = self._engine.register_memory(ptr, size)
                # 任意一段失败都抛错，避免部分注册状态。
                if ret != 0:
                    raise RuntimeError(f"MemFabric memory registration failed with ret_value={ret}")
            # 全部成功后才置位。
            self._is_buffer_registered = True


# 模块级单例：全进程共享同一个 MemFabric 引擎与注册状态。
global_memfabric_te = GlobalMemfabricTE()
