# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Own pinned HiSparse Host storage and its device mapping.

Core registers an aligned pageable allocation through ``pin_tensor``. AIV
mapping alone does not make that storage a valid asynchronous DMA destination
on Ascend. Use pinned storage and Core's existing release ownership.
Remove the allocation adapter when Core exposes a backend Host-allocation hook.
"""

# =============================================================================
# 【源码阅读导读】HiSparse Host 池
#
# 文件职责：
#   管理 shared MemFabric Host 区域、mapped host tensor、
#   AscendHiSparseOffloadManager 与 PD 顺序校验。
#
# 在整体链路中的位置：
#   HiSparse worker 与 AscendStore 共置场景使用。
#
# 阅读顺序 / 关键类：
#   1. MemFabricSharedHostRegion；
#   2. MappedHostTensor / allocate_mapped_host；
#   3. AscendHiSparseOffloadManager；
#   4. validate_hisparse_pd_order。
#
# 关键概念：
#   - shared Host：跨 TP/进程共享；
#   - mapped tensor：注册后可直接 H2D；
#   - PD 顺序：HiSparse 必须在 MemFabric Pull 之前。
#
# 注意：
#   - Host 注册/释放必须与 worker 生命周期一致。
# =============================================================================

from __future__ import annotations

import ctypes
import math
import mmap
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import triton

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig

# 规划期开关：置 True 时 Host 池在 TP 组内共享，仅显式配置 MemFabric P/D 的路径会打开。
share_host_pool_for_planning: ContextVar[bool] = ContextVar("share_host_pool_for_planning", default=False)

# ACL 枚举与进程级锁：前两个分别是 host register 模式与 AIV 映射类型，
# 锁用于限制老版 MemFabric SDK 每进程只能有一个 Host 池。
_ACL_HOST_REGISTER_MAPPED = 0
_ACL_HAC_AIV = 3
_LEGACY_MEMFABRIC_POOL = Lock()


# shortcut: TransferEngine has process-lifetime MRs; retain shared owners until worker exit.
# 进程级持有列表：MR 生命周期与进程同长，保留 owner 防止其被提前回收。
_shared_owners: list[torch.Tensor] = []


# 校验 PD 组合顺序：MemFabric 传输要求 HiSparseConnector 存在且排在 MooncakeConnectorV2 之前，
# 顺序错误会让 Host 源区在 Pull 之前尚未绑定，属于启动期配置错误，直接抛 ValueError。
def validate_hisparse_pd_order(vllm_config) -> None:
    transfer = vllm_config.kv_transfer_config
    # 没有 KV 迁移配置时不存在 PD 组合，无需校验。
    if transfer is None:
        return
    extra = transfer.kv_connector_extra_config or {}
    # MultiConnector 用 connectors 列表描述子连接器；单连接器包装成同构列表统一处理。
    children = (
        extra.get("connectors", [])
        if transfer.kv_connector == "MultiConnector"
        else [{"kv_connector": transfer.kv_connector, "kv_connector_extra_config": extra}]
    )
    names = [child.get("kv_connector") for child in children]
    # 逐个定位使用 memfabric 后端的 MooncakeConnectorV2，并要求 HiSparse 已在其之前。
    for index, child in enumerate(children):
        if (
            names[index] == "MooncakeConnectorV2"
            and (child.get("kv_connector_extra_config") or {}).get("transfer_backend") == "memfabric"
        ):
            if "HiSparseConnector" not in names:
                raise ValueError("MemFabric requires Ascend's HiSparseConnector")
            if names.index("HiSparseConnector") > index:
                raise ValueError("Ascend HiSparseConnector must precede MooncakeConnectorV2 in MultiConnector")


# 通过 MemFabric Offload SDK 申请的一块“共享 Host 区”：
# TP0 实际分配物理池，其余 rank 只拿同一虚拟地址的元数据视图；
# 生命周期跟随进程，cleanup 不释放，映射由 TransferEngine 的 MR 持有到退出。
class MemFabricSharedHostRegion:
    """One Offload SHARED contribution, exposed through Core's region contract."""

    def __init__(self, tensor_sizes: list[int], *, group=None) -> None:
        # 延迟导入：这些模块只在真正创建共享区时才需要，避免无 Host 池场景的导入开销。
        from memfabric_hybrid import offload
        from vllm.utils.network_utils import get_open_port
        from vllm.v1.hisparse.runtime import check_hisparse_host_memory

        # 需要承载的总字节数，后续页对齐、池大小与注册都以它为准。
        self._size = sum(tensor_sizes)
        # 任一空张量都会让对齐/DMA 语义失效，直接拒绝。
        if self._size <= 0 or any(size <= 0 for size in tensor_sizes):
            raise ValueError("Shared HiSparse Host tensors must be nonempty")
        # 只有 rank0 负责申请物理池与端口，其余 rank 等待广播。
        rank = group.rank_in_group if group is not None else 0
        leader = rank == 0
        # 物理池按 1GiB 向上取整，满足 Offload 对池粒度的要求。
        pool_size = triton.cdiv(self._size, 1024**3) * 1024**3
        port = error = None
        if leader:
            try:
                # Offload commits the physical pool in initialize(), before empty().
                # 正因如此，leader 必须先做 Host 内存预检，再取端口供 MemFabric store 使用。
                check_hisparse_host_memory(pool_size)
                port = get_open_port()
            except Exception as exc:
                # 预检失败不在此处抛错，先随广播传给所有 rank，保证组内一致失败。
                error = str(exc)
        # 非 leader 的 port/error 都来自 rank0 广播，避免各自初始化出不同池。
        if group is not None:
            port, error = group.broadcast_object((port, error), src=0)
        if error is not None:
            raise RuntimeError(f"MemFabric shared Host allocation failed: {error}")
        # 组装 Offload 场景配置：SHARED 表示跨 rank 共享；alloc_size 仅 leader 非零，
        # 其余 rank 只保留预留空间；world_size/rank_id 决定 SDK 内的池布局。
        config = offload.OffloadConfig()
        config.device_id = torch.npu.current_device()
        config.reserve_size = pool_size
        config.alloc_size = pool_size if leader else 0
        config.world_size = group.world_size if group is not None else 1
        config.rank_id = rank
        config.scene = offload.Scene.SHARED
        config.store_url = f"tcp://127.0.0.1:{port}"
        # The SDK owns both the shared storage and its per-device mappings.
        # 因此这里只负责初始化并把异常转成字符串，真正的存储与映射由 SDK 管理。
        try:
            status = offload.initialize(config)
            init_error = f"status {status}" if status != 0 else None
        except Exception as exc:
            init_error = str(exc)
        # 任一 rank 初始化失败都要让整个 TP 组失败，避免半初始化后继续跑到 hang。
        if group is not None:
            failures = torch.tensor([init_error is not None], dtype=torch.int32)
            group.cpu_all_reduce_(failures)
            failed = bool(failures.item())
        else:
            failed = init_error is not None
        if failed:
            detail = f": {init_error}" if init_error is not None else " on another TP rank"
            raise RuntimeError(f"MemFabric shared HiSparse Host pool initialization failed{detail}")
        # 成功后再对齐一次，确保所有 rank 进入绑定时物理池已经提交。
        if group is not None:
            group.barrier()
        self._bind_host_pool(offload, pool_size, group, leader=leader)

    def _bind_host_pool(self, offload, pool_size: int, group, *, leader: bool) -> None:
        # 绑定结果 (宿主地址, 设备地址, 注册大小, 错误)；仅 leader 产生，再广播给全组。
        result: tuple[int | None, int | None, int, str | None] | None = None
        owner = None
        if leader:
            try:
                # leader 一次性申请整块池，并校验返回的 tensor 大小与连续性符合预期。
                owner = offload.empty([pool_size], dtype=torch.int8, pin_memory=True)
                if owner.numel() != pool_size or not owner.is_contiguous():
                    raise RuntimeError("MemFabric returned an invalid shared Host allocation")
                # MemFabric 需显式给出设备地址（DVA），否则 AIV/DMA 无法访问这块 Host 区。
                device_ptr = offload.get_dva(owner.data_ptr())
                if not device_ptr:
                    raise RuntimeError("MemFabric did not expose a device address for HiSparse Host Source")
                mapping = MappedHostTensor(owner, memfabric_device_ptr=device_ptr)
                result = (owner.data_ptr(), mapping.device_ptr, pool_size, None)
            except Exception as exc:
                result = (None, None, pool_size, str(exc))
        # 广播绑定描述给所有 rank；集合通信不能有条件跳过，否则组内会失配。
        if group is not None:
            result = group.broadcast_object(result, src=0)
        assert result is not None
        address, device_ptr, registered_size, error = result
        if error is not None:
            raise RuntimeError(f"MemFabric shared Host allocation failed: {error}")
        # 地址必须页对齐，后续注册与 DMA 都以页为粒度工作。
        if not address or address % mmap.PAGESIZE:
            raise RuntimeError("MemFabric shared Host address is null or not page aligned")
        # 注册大小与设备地址必须与初始化时声明的池一致，排除 SDK 返回错池的情况。
        if registered_size != pool_size or not device_ptr:
            raise RuntimeError("MemFabric shared Host mapping differs from the initialized pool")
        if not leader:
            # Metadata-only view: SDK import supplies device access, not a follower CPU mapping.
            # 非 leader 只构造元数据视图：复用 leader 的虚拟地址，不重复申请物理页。
            buffer = (ctypes.c_ubyte * pool_size).from_address(address)
            owner = torch.frombuffer(buffer, dtype=torch.int8)
            # Legacy VMM imports expose the common VA; mapped Host pools need a local DVA lookup.
            # 老版本导入时设备地址可能就等于宿主地址，此时无需再次查询。
            local_device_ptr = device_ptr if device_ptr == address else offload.get_dva(address)
            if not local_device_ptr:
                raise RuntimeError("MemFabric did not expose a device address for HiSparse Host Source")
            mapping = MappedHostTensor(owner, memfabric_device_ptr=local_device_ptr)
        # 两条路径都必须产出 owner 与 mapping，否则说明绑定流程有漏项。
        if owner is None:
            raise RuntimeError("MemFabric shared HiSparse Host allocation is missing")
        # registration 挂在基础 tensor 上，作为运行期持有映射的唯一锚点。
        self.base_tensor = owner
        self.base_tensor._hisparse_registration = mapping
        # 同时登记到进程级列表，防止 owner 在 worker 存活期间被 GC。
        _shared_owners.append(owner)

    def cleanup(self) -> None:
        # TransferEngine MRs retain the backing until process exit.
        # 有意空实现：映射与内存由进程级 MR 持有，worker 退出时才随之释放。
        pass


# 一次 ACL Host 映射的持有者：把宿主区间注册成设备可访问的 DVA，
# 支持 MemFabric 已有映射与原生 aclrtHostRegister 两种来源；
# 必须等所有使用该映射的 stream/graph 结束后才能 close，析构不做任何释放。
class MappedHostTensor:
    """Retain mapped CPU storage until explicit close.

    Close only after all streams and graphs using this mapping have completed
    and been destroyed. No destructor unmaps memory behind asynchronous work.
    """

    def __init__(self, tensor: torch.Tensor, *, memfabric_device_ptr: int | None = None) -> None:
        # 注册按地址区间进行，非连续视图无法安全映射，因此只接受连续 CPU tensor。
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError("HiSparse host mapping requires a contiguous CPU tensor")
        # 记录宿主基址与字节数，address_of 的偏移换算完全依赖这两个值。
        self.tensor = tensor
        self.host_address = tensor.data_ptr()
        self.nbytes = tensor.numel() * tensor.element_size()
        # 空分配注册没有意义，直接拒绝。
        if not self.nbytes:
            raise ValueError("Cannot register an empty HiSparse host allocation")
        # 目标设备、关闭标志与清理句柄：closed 用于阻止关闭后再交付地址。
        device_index = torch.npu.current_device()
        self.device = torch.device("npu", device_index)
        self.closed = False
        self._memfabric_cleanup: ExitStack | None = None
        self._lib: ctypes.CDLL | None = None
        if memfabric_device_ptr is not None:
            # MemFabric provides AIV host-memory mapping on older HDK releases such as 25.5.1.
            # Reuse the device address from the MemFabric arena's existing mapping.
            # The arena releases the mapping during cleanup.
            # 直接复用 MemFabric 的设备地址，映射释放由 arena 负责。
            self.device_ptr = memfabric_device_ptr
            return
        # Native ACL AIV host-memory mapping requires HDK 26.1 or later.
        # Check support, then register the pinned host range. close() unregisters it.
        # 原生路径要求 HDK 26.1+：先加载 ACL 库，声明接口签名后再查询能力。
        self._lib = ctypes.CDLL("libascendcl.so")
        self._lib.aclrtHostRegister.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._lib.aclrtHostRegister.restype = ctypes.c_int
        self._lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
        self._lib.aclrtHostUnregister.restype = ctypes.c_int
        self._lib.aclrtHostMemMapCapabilities.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self._lib.aclrtHostMemMapCapabilities.restype = ctypes.c_int
        # 能力为 0 表示当前 HDK/设备不支持 AIV Host 映射，HiSparse 无法工作。
        capability = ctypes.c_int()
        status = self._lib.aclrtHostMemMapCapabilities(device_index, _ACL_HAC_AIV, ctypes.byref(capability))
        if status or not capability.value:
            raise RuntimeError(
                f"HiSparse requires AIV host-memory mapping: status={status}, capability={capability.value}"
            )
        # The upstream host-pool allocator supplies an aligned subview of a
        # larger backing allocation. Register that range, not its unaligned
        # storage base; retained tensor ownership still retains the backing.
        # 因此注册的是池内已对齐子区间而非整个 backing，backing 由保留的 tensor 持有。
        mapped = ctypes.c_void_p()
        status = self._lib.aclrtHostRegister(
            self.host_address, self.nbytes, _ACL_HOST_REGISTER_MAPPED, ctypes.byref(mapped)
        )
        # 注册失败必须抛错，否则后续 DMA 会把未映射地址当成合法源。
        if status:
            raise RuntimeError(f"aclrtHostRegister for HiSparse failed: {status}")
        device_ptr = mapped.value
        if device_ptr is None:
            # 注册成功但无有效地址时先反注册，避免留下泄漏的注册记录。
            self._lib.aclrtHostUnregister(self.host_address)
            raise RuntimeError("aclrtHostRegister returned a null device pointer for HiSparse")
        # 记录注册得到的 DVA，address_of 会在它之上叠加子视图偏移。
        self.device_ptr = device_ptr

    def address_of(self, tensor: torch.Tensor) -> int:
        # 把池内任意连续子视图换算成设备地址：偏移 = 子视图基址 - 池基址。
        offset = tensor.data_ptr() - self.host_address
        size = tensor.numel() * tensor.element_size()
        # 已关闭、非 CPU、非连续都视为非法源，防止 DMA 读到失效映射。
        if self.closed or tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError("HiSparse source must be a contiguous view of a live mapped allocation")
        # 越界视图可能落在池外内存，必须拒绝而不是静默返回错误地址。
        if offset < 0 or offset + size > self.nbytes:
            raise ValueError("HiSparse source is outside its registered host allocation")
        return self.device_ptr + offset

    def close(self) -> None:
        # 幂等关闭：异常收尾路径可能重复调用，重复时直接返回。
        if self.closed:
            return
        # MemFabric 映射交给 arena 的清理栈；原生注册则需显式反注册。
        if self._memfabric_cleanup is not None:
            self._memfabric_cleanup.close()
        elif self._lib is not None:
            status = self._lib.aclrtHostUnregister(self.host_address)
            if status:
                raise RuntimeError(f"aclrtHostUnregister for HiSparse failed: {status}")
        # 置位后 address_of 一律拒绝，防止关闭后仍被异步任务访问。
        self.closed = True


# 分配页锁定且页对齐的 Host 存储并建立 AIV/DMA 映射：memfabric=True 走 SDK arena，
# 否则用 PyTorch pinned 分配后自行注册；返回的 tensor 上挂着 _hisparse_registration。
def allocate_mapped_host(shape: tuple[int, ...], dtype: torch.dtype, *, memfabric: bool = False) -> torch.Tensor:
    """Allocate page-locked, aligned storage for both DMA and AIV access."""
    # 先由形状换算字节数，再按页向上取整；注册与 DVA 计算都以页为单位。
    count = math.prod(shape)
    nbytes = count * torch.empty((), dtype=dtype).element_size()
    # 空分配没有可映射区间，直接拒绝。
    if nbytes <= 0:
        raise ValueError("HiSparse host allocation must be nonempty")
    allocated_bytes = triton.cdiv(nbytes, mmap.PAGESIZE) * mmap.PAGESIZE
    if memfabric:
        # MemFabric 分支：单 rank SHARED 场景，池大小同样按 1GiB 向上取整。
        from memfabric_hybrid import offload
        from vllm.utils.network_utils import get_open_port

        config = offload.OffloadConfig()
        config.device_id = torch.npu.current_device()
        config.reserve_size = triton.cdiv(allocated_bytes, 1024**3) * 1024**3
        config.alloc_size = config.reserve_size
        config.world_size = 1
        config.rank_id = 0
        config.scene = offload.Scene.SHARED
        config.store_url = f"tcp://127.0.0.1:{get_open_port()}"
        with ExitStack() as cleanup:
            # SDK 1.3.0 exposes only a process-wide allocator.
            # 中文：SDK 1.3.0 只提供进程级单例分配器，因此下面的分支按是否有
            # Offload 类来区分新老 SDK。
            if hasattr(offload, "Offload"):
                arena = offload.Offload()
            else:
                # 老 SDK 只有进程级单例分配器：非阻塞加锁，重复创建直接报错。
                if not _LEGACY_MEMFABRIC_POOL.acquire(blocking=False):
                    raise RuntimeError("This MemFabric SDK supports one HiSparse Host pool per process")
                cleanup.callback(_LEGACY_MEMFABRIC_POOL.release)
                arena = offload
            # 初始化返回非 0 视为失败；成功后登记 uninitialize，由 ExitStack 反向收尾。
            status = arena.initialize(config)
            if status:
                raise RuntimeError(f"Failed to initialize the MemFabric HiSparse Host pool: {status}")
            cleanup.callback(arena.uninitialize)
            # 申请整块池并校验页对齐，非对齐地址无法安全注册。
            raw = arena.empty([allocated_bytes], dtype=torch.uint8, pin_memory=True)
            if raw.data_ptr() % mmap.PAGESIZE:
                raise RuntimeError("MemFabric HiSparse Host allocation is not page aligned")
            # 取 DVA 作为 AIV 设备地址，供后续 H2D 拷贝使用。
            device_ptr = arena.get_dva(raw.data_ptr())
            if not device_ptr:
                raise RuntimeError("MemFabric did not provide a HiSparse device address")
            mapping = MappedHostTensor(raw, memfabric_device_ptr=device_ptr)
            # 把清理栈移交映射对象：生命周期跟随 Host tensor，而非当前函数栈。
            mapping._memfabric_cleanup = cleanup.pop_all()
    else:
        # Align a view of PTA's pinned allocation without creating a second pool.
        # 只分配一次 pinned 内存，再在其中切出页对齐子区间，避免额外池。
        owner = torch.empty(allocated_bytes + mmap.PAGESIZE - 1, dtype=torch.uint8, pin_memory=True)
        # 计算到下一个页边界的偏移，保证 raw 起始地址页对齐。
        offset = (-owner.data_ptr()) % mmap.PAGESIZE
        raw = owner[offset : offset + allocated_bytes]
        mapping = MappedHostTensor(raw)
    # 从注册区间按真实字节数切片并还原 dtype/shape，得到业务使用的视图。
    tensor = raw[:nbytes].view(dtype).view(shape)
    # Both aliases retain the pinned allocation. Runtime owns the registration
    # through this base tensor until its explicit, drained shutdown.
    # 把 registration 挂到返回视图上，调用方据此持有映射直到显式关闭。
    tensor._hisparse_registration = mapping
    return tensor


# 判断配置中是否启用了 HiSparseConnector 的 memfabric 后端（MultiConnector 会展开子连接器）。
def _uses_memfabric(transfer: KVTransferConfig | None) -> bool:
    # 没有迁移配置就不存在 memfabric 路径。
    if transfer is None:
        return False
    extra = transfer.kv_connector_extra_config or {}
    # MultiConnector 需展开子连接器；单连接器包装成同构列表统一遍历。
    if transfer.kv_connector == "MultiConnector":
        connectors = extra.get("connectors", [])
    else:
        connectors = [{"kv_connector": transfer.kv_connector, "kv_connector_extra_config": extra}]
    return any(
        connector.get("kv_connector") == "HiSparseConnector"
        and (connector.get("kv_connector_extra_config") or {}).get("transfer_backend") == "memfabric"
        for connector in connectors
    )


# 判断 PD 消费侧是否使用 MemFabric：必须是 MultiConnector + MooncakeConnectorV2 +
# kv_consumer/kv_both 三者同时满足，只有消费端才需要共享 Host 池。
def uses_memfabric_pd(transfer: KVTransferConfig | None) -> bool:
    # 非 MultiConnector 不可能是 PD 组合。
    if transfer is None or transfer.kv_connector != "MultiConnector":
        return False
    for child in (transfer.kv_connector_extra_config or {}).get("connectors", []):
        # 只关心消费端（拉取）的子连接器，生产端无需共享 Host 池。
        if child.get("kv_connector") != "MooncakeConnectorV2" or child.get("kv_role") not in ("kv_consumer", "kv_both"):
            continue
        extra = child.get("kv_connector_extra_config") or {}
        if extra.get("transfer_backend") == "memfabric":
            return True
    return False


# 以 ContextVar 临时打开“共享 Host 池”规划开关，只在显式配置的 MemFabric P/D 路径生效。
@contextmanager
def plan_shared_host_pool(transfer: KVTransferConfig | None) -> Iterator[None]:
    """Select a shared Host pool only for an explicitly configured MemFabric P/D path."""
    # token 用于 finally 精确还原，避免嵌套 contextmanager 污染外层状态。
    token = share_host_pool_for_planning.set(uses_memfabric_pd(transfer))
    try:
        yield
    finally:
        share_host_pool_for_planning.reset(token)


# 一次 HiSparse Source 分配的持有者：shared 时通过 TP 组共享 MemFabric Host 区，
# 非 shared 时退化为单 rank 私有池；TP0 是唯一 writer，其余 rank 只读。
class AscendHiSparseOffloadManager:
    def __init__(self, size: int, *, shared: bool) -> None:
        # 延迟导入分布式模块，避免无 TP 场景在导入期就失败。
        from vllm.distributed import get_tp_group

        # 空 Source 无法承载任何页，属于配置错误。
        if size <= 0:
            raise ValueError("HiSparse Source must be nonempty")
        # shared 才建 TP 组走共享区，否则 group=None 走私有路径。
        group = get_tp_group() if shared else None
        region = MemFabricSharedHostRegion([size], group=group)
        # shared_region 仅共享模式存在；is_host_writer 决定本 rank 是否真正写 Host。
        self.shared_region = region if group is not None else None
        self.is_host_writer = group is None or group.rank_in_group == 0
        # source 是 region 前 size 字节的视图，并与 region 共享同一份注册信息。
        self.source = region.base_tensor[:size]
        self.source._hisparse_registration = region.base_tensor._hisparse_registration
        # 反向指针：worker 从池上的 registration 反查回本 manager。
        self.source._hisparse_registration.offload_manager = self

    @classmethod
    def from_host_pool(cls, pool):
        # 从池上已注册的 tensor 反查 manager；拿不到说明池不是本类创建，直接报错。
        registration = getattr(pool.registered, "_hisparse_registration", None)
        manager = getattr(registration, "offload_manager", None)
        if not isinstance(manager, cls):
            raise RuntimeError("Ascend HiSparse worker requires a manager-owned Source")
        return manager


# 安装 Ascend Host 池适配：用 wraps 替换 Core 的 pinned 分配与 HostPool.allocate，
# 并通过私有标记保证多次调用（多 worker）只生效一次。
def install() -> None:
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.hisparse import runtime
    from vllm.v1.hisparse.backend import get_hisparse_backend

    from vllm_ascend import ascend_config
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    original_pinned = runtime.allocate_pinned_host_pool
    # 已打过补丁就直接返回，靠补丁函数上的私有标记识别。
    if getattr(original_pinned, "_ascend_pinned_private_pool", False):
        return

    @wraps(original_pinned)
    def allocate_pinned(size):
        # 【补丁函数】替换上游 allocate_pinned_host_pool：Ascend 后端改为分配
        # mapped Host 私有大页，并挂上 registration 指针；其余后端原样回落。
        backend = get_hisparse_backend()
        # 仅 Ascend 后端改用 mapped Host 分配，其他后端保持 Core 原实现。
        if isinstance(backend, AscendHiSparseBackend):
            # 兼容配置尚未就绪的早期调用：回退到进程级初始化配置。
            config = get_current_vllm_config_or_none() or ascend_config._INIT_VLLM_CONFIG
            transfer = config.kv_transfer_config if config is not None else None
            # 按 size 字节分配 int8 mapped 池；是否走 MemFabric 由传输配置决定。
            payload = allocate_mapped_host((size,), torch.int8, memfabric=_uses_memfabric(transfer))
            # registered 是同一 storage 的 int8 视图，并补挂 registration 指针。
            registration = payload._hisparse_registration
            registered = registration.tensor.view(torch.int8)
            registered._hisparse_registration = registration
            return registered[:size], registered
        return original_pinned(size)

    # 打标记防止重复包装，再替换模块级函数。
    allocate_pinned.__dict__["_ascend_pinned_private_pool"] = True
    runtime.allocate_pinned_host_pool = allocate_pinned

    original = runtime.HiSparseHostPool.allocate
    if getattr(original, "_ascend_memfabric_host_pool", False):
        return

    @wraps(original)
    def allocate(pool, size):
        # 【补丁函数】替换上游 HiSparseHostPool.allocate：共享池或 MemFabric PD
        # 场景由 AscendHiSparseOffloadManager 统一分配，并把注册视图回填到池字段。
        shared = pool.kv_cache_config.hisparse_shared_host_pool
        # 仅 Ascend 后端且需要共享池（shared 或 memfabric PD）时才接管，其余走 Core 原逻辑。
        if (
            pool.backing is not None
            or not isinstance(get_hisparse_backend(), AscendHiSparseBackend)
            or not (shared or uses_memfabric_pd(pool.vllm_config.kv_transfer_config))
        ):
            return original(pool, size)
        # 由 manager 完成分配并确定 writer 身份，再把注册视图回填到池字段。
        manager = AscendHiSparseOffloadManager(size, shared=shared)
        registration = manager.source._hisparse_registration
        registered = registration.tensor.view(torch.int8)
        registered._hisparse_registration = registration
        # registered/pinned/backing 指向同一块注册内存，避免重复持有与多重释放。
        pool.registered = registered
        pool.pinned = [registered]
        pool.shared_region = manager.shared_region
        pool.backing = registered[:size]
        return pool.backing

    # 同样打标记，保证第二次 install 不会重复替换。
    allocate.__dict__["_ascend_memfabric_host_pool"] = True
    runtime.HiSparseHostPool.allocate = allocate  # type: ignore[method-assign, assignment]
