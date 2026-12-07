# =============================================================================
# 【源码阅读导读】Yuanrong Datasystem 后端
#
# 文件职责：
#   封装 openyuanrong-datasystem：mset_d2h / mget_h2d、Remote H2D、
#   key 规范化与连接管理。
#
# 在整体链路中的位置：
#   openEuler 生态/多节点部署的池化后端；不支持 layerwise。
#
# 阅读顺序 / 关键类：
#   1. 构造与 worker_addr/配置读取；
#   2. key 规范化（ASCII/长度限制）；
#   3. mset_d2h / mget_h2d；
#   4. Remote H2D 能力开关。
#
# 关键概念：
#   - requires_exists_before_put=False：MSet 自带 NX；
#   - Remote H2D：由 Datasystem Worker 直接写设备内存；
#   - 无 layerwise_data_plane。
#
# 注意：
#   - 键过长/含特殊字符会被改写为 hash 后缀，调试时不要依赖原始 key；
#   - Remote H2D 需要 Worker 侧预留大页并开启对应 link type。
# =============================================================================

import json
import os
from dataclasses import dataclass

import torch
from vllm.config import ParallelConfig
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import logger
from vllm.utils.network_utils import split_host_port

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import Backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    BufferDescriptor,
    MemoryLocation,
    buffer_arrays,
)


# 【阅读提示】Yuanrong 配置来自 YR_CONFIG_PATH 指向的 JSON：
# 连接地址、Remote H2D 开关与链路类型、fabric 内存、超时和设备内存预注册。
@dataclass
class YuanrongConfig:
    # Datasystem worker 的 host:port；多节点部署时指向远端 worker
    worker_addr: str
    # 是否允许 worker 直接把数据写入设备内存（Remote H2D），省去 Host 中转
    enable_remote_h2d: bool
    # Remote H2D 使用的链路类型（如 HIXL）；只有 HIXL + 非 fabric 才需要预注册
    remote_h2d_transport_backend: str
    # 是否启用 fabric 内存；启用后走 fabric 直连，不再依赖设备内存预注册
    enable_fabric_mem: bool
    # 配置兼容字段：只影响是否需要 init 客户端，本后端没有 layerwise 数据面
    use_layerwise: bool = False
    # 建链超时；0 表示沿用 SDK 默认
    connect_timeout_ms: int = 9000
    # 单次请求超时；0 表示不额外限制
    request_timeout_ms: int = 0
    # get 的子超时；0 表示交给 SDK 默认值
    get_sub_timeout_ms: int = 0
    # 是否对设备内存做预注册（HIXL 非 fabric 路径下可减少首次传输开销）
    enable_dev_mem_pregister: bool = False

    # 从 JSON 文件加载；缺省字段用默认值填充，允许只写关心的几项
    @staticmethod
    def from_file(file_path: str) -> "YuanrongConfig":
        with open(file_path) as f:
            config = json.load(f)
        # 顶层必须是对象，否则后续 .get 会得到难以理解的错误
        if not isinstance(config, dict):
            raise ValueError(f"Invalid JSON content in {file_path}, expected a dictionary/object.")
        return YuanrongConfig(
            worker_addr=config.get("worker_addr", ""),
            enable_remote_h2d=bool(config.get("enable_remote_h2d", False)),
            remote_h2d_transport_backend=config.get("remote_h2d_transport_backend", "HIXL"),
            enable_fabric_mem=bool(config.get("enable_fabric_mem", False)),
            use_layerwise=bool(config.get("use_layerwise", False)),
            connect_timeout_ms=config.get("connect_timeout_ms", 9000),
            request_timeout_ms=config.get("request_timeout_ms", 0),
            get_sub_timeout_ms=config.get("get_sub_timeout_ms", 0),
            enable_dev_mem_pregister=bool(config.get("enable_dev_mem_pregister", False)),
        )

    # 固定从环境变量取配置文件路径；未设置时直接失败，不猜测默认地址
    @staticmethod
    def load_from_env() -> "YuanrongConfig":
        config_path = os.getenv("YR_CONFIG_PATH")
        if not config_path:
            raise ValueError("The environment variable 'YR_CONFIG_PATH' is not set.")
        return YuanrongConfig.from_file(config_path)


class YuanrongBackend(Backend):
    # MSetD2H filters existing keys and applies NX on publish, so no connector-side existence check needed.
    # 中文补充：服务端写入自带 NX 语义并过滤已存在 key，连接器无需先 exists 再 put
    requires_exists_before_put = False

    # 【阅读提示】初始化顺序：延迟导入 SDK -> 固定写参数（NX）-> 读配置并连 worker
    # -> 按需 init 数据面 -> 判定是否需要设备内存预注册。
    def __init__(
        self,
        parallel_config: ParallelConfig,
        lazy_init: bool = False,
        enable_data_plane: bool = True,
        extra_config: dict | None = None,
    ):
        # 本后端没有懒初始化分支：忽略 lazy 标记，仍在构造期完成初始化
        if lazy_init:
            logger.warning("YuanrongBackend does not support lazy initialization; initializing eagerly.")
        # openyuanrong-datasystem 是可选依赖，延迟导入让未启用该后端的部署仍能加载模块
        try:
            from yr.datasystem.hetero_client import HeteroClient  # type: ignore[import-not-found]
            from yr.datasystem.kv_client import ExistenceOpt, SetParam  # type: ignore[import-not-found]
            from yr.datasystem.object_client import WriteMode  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Please install openyuanrong-datasystem by following the instructions at "
                "https://atomgit.com/openeuler/yuanrong-datasystem/blob/master/docs/source_zh_cn/installation/installation_linux.md "  # noqa: E501
                "to run vLLM with AscendStoreConnector."
            ) from exc

        # 固定写参数：不进 L2 缓存、已存在即失败（NX），保证重复写不会覆盖旧对象
        self._ds_set_param = SetParam()
        self._ds_set_param.write_mode = WriteMode.NONE_L2_CACHE_EVICT
        self._ds_set_param.existence = ExistenceOpt.NX

        self.config = YuanrongConfig.load_from_env()
        # worker_addr 必须是 host:port，解析失败在启动期就暴露
        try:
            host, port = split_host_port(self.config.worker_addr)
        except Exception as exc:
            raise ValueError(
                f"Invalid worker_addr {self.config.worker_addr} in yuanrong config, expected '<host>:<port>'."
            ) from exc
        # 调度端只要元数据能力，即使配置开了 Remote H2D 也不启用数据面
        enable_remote_h2d = enable_data_plane and self.config.enable_remote_h2d
        self.store = HeteroClient(
            host,
            int(port),
            connect_timeout_ms=self.config.connect_timeout_ms,
            req_timeout_ms=self.config.request_timeout_ms,
            enable_remote_h2d=enable_remote_h2d,
        )
        # 需要数据面或 layerwise 时才真正初始化客户端
        if enable_data_plane or self.config.use_layerwise:
            self.store.init()
        # 只有 HIXL 且未启用 fabric、且显式开启预注册时，才需要预注册设备内存
        self._needs_dev_mem_pregister = (
            enable_remote_h2d
            and self.config.remote_h2d_transport_backend == "HIXL"
            and not self.config.enable_fabric_mem
            and self.config.enable_dev_mem_pregister
        )
        self._registered_buffers: tuple[list[int], list[int]] | None = None
        self._buffers_registered = False

    # 用世界组 local_rank 定位本进程 NPU；Remote H2D 必须绑定正确设备才能写入对应显存
    def set_device(self):
        local_rank = get_world_group().local_rank
        device = torch.device(f"npu:{local_rank}")
        torch.npu.set_device(device)

    # 调度客户端只做存在性查询，不建立数据面连接
    @classmethod
    def create_scheduler_client(cls, parallel_config: ParallelConfig):
        return cls(parallel_config, enable_data_plane=False)

    # 只接受设备 buffer：本后端没有 Host 池数据面
    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        if any(buffer.memory_location is MemoryLocation.HOST for buffer in buffers):
            raise ValueError("Yuanrong does not support Host pool buffers")
        self._registered_buffers = buffer_arrays(buffers)
        self._register_buffers_if_needed()

    # 预注册只需做一次：条件不满足或已完成时直接返回
    def _register_buffers_if_needed(self):
        if not self._needs_dev_mem_pregister:
            return
        if self._registered_buffers is None or self._buffers_registered:
            return
        ptrs, lengths = self._registered_buffers
        assert self.store is not None
        # 把设备地址区间登记给 worker，Remote H2D 才能直接写入这些页
        self.store.pre_register_device_memory(ptrs, lengths)
        self._buffers_registered = True

    # 批量存在性查询；异常降级为全部不存在，避免调度因池故障卡死
    def exists(self, keys: list[str]) -> list[int]:
        assert self.store is not None
        try:
            return self.store.batch_is_exist(keys)
        except Exception as exc:
            logger.error(
                "Failed to check keys. keys_count=%d, type=%s, error=%s. Check network and yuanrong service.",
                len(keys),
                type(exc).__name__,
                exc,
            )
            return [0] * len(keys)

    # 【阅读提示】mget_h2d_from_multi_buffers 由 worker 直接把数据搬到设备内存，
    # 返回的是"失败的 key 列表"；这里转换成与输入 keys 对齐的逐 key 结果码（1=失败）。
    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ) -> list[int] | None:
        # 本后端不支持 Host 池读写
        if memory_location is MemoryLocation.HOST:
            raise ValueError("Yuanrong does not support Host pool transfers")
        assert self.store is not None
        failed_keys_for_log = keys
        try:
            failed_keys = self.store.mget_h2d_from_multi_buffers(keys, addrs, sizes, self.config.get_sub_timeout_ms)
            # 有失败 key 时记录数量，详细 key 只在 debug 日志里输出
            if failed_keys:
                logger.error(
                    "Failed to get %d keys out of %d. Check key existence and memory state.",
                    len(failed_keys),
                    len(keys),
                )
                logger.debug("Failed to get key details. failed_keys=%s", failed_keys)
            # 失败集合转成逐 key 结果码，保持与普通后端 get 的返回协议一致
            failed_set = set(failed_keys)
            return [1 if k in failed_set else 0 for k in keys]
        except Exception as exc:
            # 整体异常返回 None，由上层按未命中处理
            logger.error(
                "Failed to get %d keys out of %d. type=%s, error=%s. Check network and yuanrong service.",
                len(failed_keys_for_log),
                len(keys),
                type(exc).__name__,
                exc,
            )
            logger.debug("Failed to get key details. keys=%s", failed_keys_for_log)
            return None

    # 写入走 mset_d2h_from_multi_buffers（设备 -> worker），NX 语义由服务端保证
    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ) -> bool:
        # 本后端不支持 Host 池读写
        if memory_location is MemoryLocation.HOST:
            raise ValueError("Yuanrong does not support Host pool transfers")
        assert self.store is not None
        failed_keys_for_log = keys
        try:
            self.store.mset_d2h_from_multi_buffers(keys, addrs, sizes, self._ds_set_param)
            # 调用无异常即视为整批成功；重复 key 会被服务端按 NX 过滤
            return True
        except Exception as exc:
            logger.error(
                "Failed to put %d keys out of %d. type=%s, error=%s. Check network and yuanrong service.",
                len(failed_keys_for_log),
                len(keys),
                type(exc).__name__,
                exc,
            )
            logger.debug("Failed to put key details. keys=%s", failed_keys_for_log)
            return False
