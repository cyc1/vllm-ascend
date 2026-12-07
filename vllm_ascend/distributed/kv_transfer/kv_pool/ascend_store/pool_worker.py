# =============================================================================
# 【源码阅读导读】BaseKVPoolWorker / KVPoolWorker：KV Pool 的 worker 侧
#
# 文件职责：
#   BaseKVPoolWorker 负责并行信息、key 元数据、后端实例、缓存注册、命中查询与
#   生命周期；KVPoolWorker 实现整块模式的缓存布局、收发线程、同步/异步 load 与 save。
#   layerwise 版本在 layerwise/pool_worker.py，复用同一基类。
#
# 在整体链路中的位置：
#   register_kv_caches
#     -> _set_num_blocks
#     -> _register_kv_caches：算 block_len/stride、group 元数据、地址区间，
#        token_database.set_group_buffers 绑定生成器，m_store.register_buffer 注册，
#        最后 _start_kv_transfer_threads 启动线程。
#   加载：start_load_kv 取每个 ReqMeta 的 LoadSpec，load_async 时投递到
#     KVCacheStoreRecvingThread，否则同步拼 key/addr/size 调 m_store.get。
#   保存：wait_for_save 记录 torch.npu.Event 并 add_save_batch 返回栅栏；
#     下一个 step 的 wait_for_previous_save 轮询，避免覆盖未写完的 block。
#   完成：get_finished 汇总 done_sending/done_recving 与失败请求。
#   查询：lookup_scheduler（供 LookupKeyServer 调用）/ lookup（layerwise 直查）。
#
# 阅读顺序 / 关键类：
#   1. BaseKVPoolWorker.__init__：_init_parallelism_info / _init_metadata /
#      _init_backend / _init_kv_events 的分步初始化。
#   2. register_kv_caches -> _register_kv_caches。
#   3. KVPoolWorker.start_load_kv / wait_for_save / get_finished。
#   4. lookup_scheduler -> _lookup_with_coordinator -> AscendStoreCoordinator。
#
# 关键概念：
#   - group_uses_align_state：Mamba align 组，null block 需要跳过。
#   - sharded_mamba_group_ids / put_step：Mamba 与 KV head 的分片保存规则。
#   - tp_mismatch：P/D 两侧 TP 不等，用 strided 子 key 读写。
#   - _invalid_block_ids / _failed_requests：加载失败反馈给 scheduler。
#
# 注意：
#   - 传输线程只读 token_database 的不可变布局快照；注册顺序不能随意调整。
#   - 失败请求必须记录 invalid block，否则调度可能继续使用坏数据。
# =============================================================================

from __future__ import annotations

import importlib
import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence

import torch
import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.utils import get_pp_indices
from vllm.logger import logger
from vllm.model_executor.model_loader.utils import get_model_cls
from vllm.v1.core.kv_cache_utils import BlockHash, maybe_convert_block_hash
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupRole,
    MambaSpec,
)
from vllm.v1.worker.mamba_utils import get_mamba_groups

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_placement import map_kvpp_layers_to_owners
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    backend_map,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import DEVICE_BUFFER_ALIGNMENT, BufferDescriptor
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import (
    AscendStoreCoordinator,
    ExternalCachedBlockPool,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import (
    HiSparseTransferLayout,
    build_pool_key_namespace,
    has_hisparse_cache_layout,
    plan_hisparse_store_views,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KVCacheStoreBatch,
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
    KVTransferThread,
    record_failed_blocks,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerSendingThread,
    _circular_shift,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_physical_layer_index,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    AscendStoreKVConnectorWorkerMetadata,
    ChunkedTokenDatabase,
    KeyMetadata,
    ReqMeta,
    StoreLookupResult,
    TailKeyBoundary,
    block_hash_to_bytes,
    block_hash_to_str,
    get_block_hashes,
    get_group_cache_family,
    get_sharded_mamba_group_ids,
    infer_cache_transfer_granularity,
    infer_cacheable_group_ids,
    infer_group_block_sizes,
    infer_group_cache_families,
    infer_tp_mismatch_info,
    uses_hybrid_kv_cache,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import (
    AscendStoreKVConnectorStats,
)
from vllm_ascend.distributed.utils import (
    get_decode_context_model_parallel_rank,
    get_decode_context_model_parallel_world_size,
)
from vllm_ascend.utils import vllm_version_is

# 等待上一 save batch 时，每 1s 复查发送线程是否已致命失败；done 事件本身不携带失败信息
SAVE_BATCH_FAILURE_POLL_INTERVAL_S = 1.0
# 断连前排空 in-flight put 的总时限：SDK 卡住时宁可报错，也不要带着未完成的注册去释放内存
DRAIN_QUEUED_SAVES_TIMEOUT_S = 60.0
# 每次检查 unfinished_tasks 的间隔，避免持锁忙等长时间占用 GIL
DRAIN_QUEUED_SAVES_POLL_INTERVAL_S = 1.0


# 【阅读提示】worker 基类：把配置拆成并行信息、传输配置、key/head 规则、
# metadata、backend、KV 事件六步初始化，再持有收发线程与统计对象。
# 子类只需实现线程启动、缓存布局（_build_lookup_keys 等）与加载入口。
class BaseKVPoolWorker(ABC):
    """Common cache registration, metadata, lookup, and lifecycle for pool workers."""

    # 【阅读提示】__init__ 只做配置与对象组装，不接触真实 KV 张量：
    # 并行 rank/size、compress ratio、group block size、key 的 head 规则、
    # ChunkedTokenDatabase、backend 实例与 KV 事件开关都在这几步确定；
    # 线程对象此时还是 None，等 register_kv_caches 后再启动。
    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        # 连接器额外配置；MultiConnector 下这里是子连接器自己的 dict，而非顶层那份
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.vllm_config = vllm_config
        # RecoverSSM（KDA）只把模型可复制的 state 前缀纳入池，校验记录留在本地
        self.use_recoverssm = getattr(vllm_config.cache_config, "use_kda_recoverssm", False) is True
        # KVPP 以 tp*pcp 为共享粒度；size<=1 表示功能关闭，仍按普通 TP 布局处理
        self.use_kvpp = KVPPConfig.from_vllm_config(vllm_config).size > 1
        self.kv_cache_config = kv_cache_config
        hf_text_config = getattr(model_config, "hf_text_config", None)
        hf_config = getattr(model_config, "hf_config", hf_text_config)
        # 优先用文本子配置；多模态模型可能只在 hf_config 上带 compress_ratios
        self.hf_config = hf_text_config or hf_config
        self.compress_ratios = getattr(hf_text_config, "compress_ratios", None)
        self.max_model_len = model_config.max_model_len
        # 文本配置没有时回退到整体配置；两者都没有说明不是压缩注意力模型
        if self.compress_ratios is None:
            self.compress_ratios = getattr(hf_config, "compress_ratios", None)
        # 非空即压缩注意力（如 DSA），它会改变 group 的 cache family 与 key 命名
        self.use_compress = self.compress_ratios is not None
        # DP rank 只作标识：pool key 不含 DP 维度，各 DP rank 共享同一远端池
        self.dp_rank = parallel_config.data_parallel_rank

        # 并行信息必须先算：后续 block size 放大、key 的 rank 字段与 PP 层区间都依赖它
        self._init_parallelism_info(model_config, parallel_config)
        # 传输配置决定 can_put/load_async/block 粒度和 coordinator，需早于 metadata 构建
        self._init_kv_transfer_config(vllm_config, extra_config, use_layerwise, kv_cache_config)
        # 每个 group 的 PP owner 集合；scheduler 展开 key 时要按 owner 遍历
        self._group_pp_ranks = self._collect_group_pp_ranks()
        # head/tp 分片规则：决定哪些 rank 共享同一 key、TP mismatch 时拆几个子 key
        self._init_key_head_config(model_config)
        # metadata 生成 token_database，内部持有各 group 的 key 前缀与 block 视图
        self._init_metadata(model_config, vllm_config, extra_config)
        # 后端按名字动态导入；此处只构造对象，真正的内存注册发生在 register_kv_caches
        self._init_backend(parallel_config, extra_config)
        # 只有显式开启 KV cache 事件，才向调度器发布 BlockStored
        self._init_kv_events(vllm_config)
        # 上一 step 的 save 栅栏，由 wait_for_previous_save 消费；None 表示没有未完成批次
        self._previous_save_batch: KVCacheStoreBatch | None = None
        # KVPP/layerwise 填充：物理层 -> [(group, group 内层序号)]，表示同层被哪些组复用
        self.physical_layer_to_group_layers: dict[int, list[tuple[int, int]]] = {}
        # PP 下全局层号 -> 本 stage 连续局部层号；由子类 _init_cache_layout 建立
        self._global_to_local_layer: dict[int, int] = {}
        # 线程此时不创建：必须等缓存地址注册完成，线程启动即读取 token_database 快照
        self.kv_send_thread: KVTransferThread | None = None
        self.kv_recv_thread: KVTransferThread | None = None
        # 幂等标记：register 重复调用或 shutdown 后再次启动时不能重复起线程
        self._transfer_threads_started = False
        # 统计对象与锁：worker 主线程与接收线程都会写入
        self._kv_stats = AscendStoreKVConnectorStats()
        self._kv_stats_lock = threading.Lock()

    @abstractmethod
    def _start_kv_transfer_threads(self) -> None:
        """Start the transfer threads required by this worker mode."""

    @abstractmethod
    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]) -> bool:
        """Register a callback when the transfer mode supports it."""
        return False

    @abstractmethod
    def start_load_kv(self, metadata: AscendConnectorMetadata) -> None:
        """Start loads for the current connector step."""
        return

    @abstractmethod
    def _build_lookup_keys(
        self, token_len: int, block_hashes: list[BlockHash], group_id: int
    ) -> tuple[list[str], list[int], list[int]]:
        """Build the storage keys for a group lookup."""

    def _init_parallelism_info(self, model_config, parallel_config) -> None:
        # 本进程绑定的 NPU 序号，后端线程做 set_device 时使用
        self.local_rank = envs.LOCAL_RANK

        self.use_mla = False
        # MLA 只有一份共享 latent KV，其 key 的 head 维度恒为 1
        if hasattr(model_config, "use_mla") and isinstance(model_config.use_mla, bool) and model_config.use_mla:
            self.use_mla = True
        # 存在 index_topk 说明是稀疏注意力（DSA/sparse indexer），各 entry 的 block_len 不再均匀
        self.use_sparse = hasattr(model_config.hf_text_config, "index_topk")

        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.pp_size = parallel_config.pipeline_parallel_size
        # PP 单 stage 时 rank_in_group 无意义，统一记 0，避免 key 里出现无意义的 pp_rank
        self.pp_rank = get_pp_group().rank_in_group if self.pp_size > 1 else 0

        # PCP 沿序列切分：同一逻辑 block 的不同 token 段会落在不同 PCP rank 上
        self.pcp_size = get_pcp_group().world_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        # KVPP 把 (PCP, TP) 展平成唯一的 layer-owner 编号，供层目录与 key 使用
        self.kvpp_rank = self.pcp_rank * self.tp_size + self.tp_rank
        # DCP 沿 KV 上下文切分：rank 持有同一逻辑块的不同 context shard
        self.dcp_size = get_decode_context_model_parallel_world_size()
        self.dcp_rank = get_decode_context_model_parallel_rank() if self.dcp_size > 1 else 0
        # key 里只带模型名（不含目录），保证同一模型换路径后仍能命中旧缓存
        self.model_name = model_config.model.split("/")[-1]

        # PP 层区间默认 offset=0/total=None：非 PP 时全局层号就等于本地层号
        self.pp_layer_offset = 0
        self.pp_layer_end = None
        self.total_layers = None
        if self.pp_size > 1 and self.pcp_size > 1:
            # vLLM 0.33.0 derives the PP stage without the PCP rank dimension.
            # 0.33.0 推导 PP stage 时没有叠加 PCP rank 维度，层区间会整体错位
            # Fixed upstream: https://github.com/vllm-project/vllm/pull/65539
            # TODO: Remove once vLLM 0.33.0 support is dropped and PP/PCP
            # layer-range regression tests pass with the v0.34.0 baseline.
            self.total_layers = model_config.get_total_num_hidden_layers()
            # 手工按 (pp_rank, pp_size) 重新切分，PCP rank 不参与 PP stage 编号
            start, end = get_pp_indices(self.total_layers, self.pp_rank, self.pp_size)
            self.pp_layer_offset, self.pp_layer_end = start, end
            self.num_layers = end - start
            return

        try:
            # 正常路径：vLLM 给出本 stage 的全局层区间 [start, end)
            start, end = model_config.get_layers_start_end_indices(parallel_config)
            self.total_layers = model_config.get_total_num_hidden_layers()
            self.pp_layer_offset, self.pp_layer_end = start, end
        except AttributeError:
            # Older vLLM without PP layer-index APIs: fall back to the
            # non-PP layout (offset 0, total == local).
            self.pp_layer_offset = 0
            self.total_layers = None
        except Exception as e:
            # 其他异常只告警不中断：退化寻址至少能跑单机，PP 层号错位会由后续日志暴露
            logger.warning(
                "Failed to get PP layer indices (pp_size=%d), falling back to local layer addressing: %s",
                self.pp_size,
                e,
            )
            self.pp_layer_offset = 0
            self.total_layers = None
        # 本 stage 实际持有的层数（即 KV cache 张量数），用于地址收敛与统计
        self.num_layers = model_config.get_num_layers(parallel_config)

    def _init_kv_transfer_config(self, vllm_config, extra_config, use_layerwise, kv_cache_config) -> None:
        # 保留原始 extra_config：后端 QoS、tp mismatch 等逻辑都会回读
        self._extra_config = extra_config
        # layerwise 模式复用本基类，但传输线程与缓存布局由 layerwise 子类接管
        self.use_layerwise = use_layerwise
        # kv_role 决定能否写池：producer/both 可 put，consumer 默认只能 get
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        # load_async=True 时加载投递给接收线程、step 内不阻塞；否则在 step 内同步 get
        self.load_async = extra_config.get("load_async", False)
        # 一次 save 失败后置位，阻止后续 put 继续写入不一致的前缀
        self._save_disabled = threading.Event()
        # shutdown 幂等标记：后端 close 只能执行一次
        self._closed = False
        # 加载失败要回传调度器的坏块集合；worker 主线程与接收线程都会写，统一加锁
        self._invalid_block_ids: set[int] = set()
        # 多 group 请求无法安全映射块号，只能记录整个 req_id（见 _record_failed_request）
        self._failed_requests: set[str] = set()
        self._invalid_block_ids_lock = threading.Lock()
        # 已结束但仍有 store job 在途的 req_id；等 job 清零后才释放保存水位
        self._retired_store_req_ids: set[str] = set()
        # Decode 也要把新算出的 KV 写回池时，即使 kv_role=consumer 也必须 put
        self.save_decode_cache = extra_config.get("save_decode_cache", False)
        self.can_put = self.kv_role in ("kv_producer", "kv_both") or self.save_decode_cache
        # 后端名先小写：backend_map 的 key 和“严格返回码”分支都用它比较
        self.backend = extra_config.get("backend", "mooncake")
        self.backend_name = self.backend.lower()
        kv_cache_groups = kv_cache_config.kv_cache_groups if kv_cache_config is not None else None
        # 只有混合 cache（多 group 且 spec 不同）才需要 coordinator 做跨组命中仲裁
        self.use_hybrid = self._compute_use_hybrid(vllm_config, kv_cache_groups)
        # 记录本 step 已保存过的 attention 层，避免 layerwise 重复 put
        self._attention_saved_layers: set[int] = set()
        # Mamba 状态与 KV 的寻址/分片规则不同，需要单独标记
        self.use_mamba = self._uses_mamba_kv_cache(self.use_hybrid, kv_cache_config)
        speculative_config = getattr(vllm_config, "speculative_config", None)
        self.use_eagle = False
        # 只有 0.34.0 的 spec 配置提供显式 use_eagle 查询；其他版本按默认 False
        if vllm_version_is("0.34.0"):
            use_eagle_fn = getattr(speculative_config, "use_eagle", None)
            self.use_eagle = use_eagle_fn() is True if callable(use_eagle_fn) else False
        # EAGLE 草稿层会多算 lookahead hash，命中边界要相应回退；旧版本无该字段
        self.num_hash_lookahead_tokens = 0 if vllm_version_is("0.34.0") else vllm_config.num_hash_lookahead_tokens
        # 调度器视角的原始 block size（未按 DCP 放大），用于换算 token 位置
        self.original_block_size = infer_group_block_sizes(vllm_config.cache_config.block_size, kv_cache_groups)
        # 只有可缓存组才产生前缀 key；HiSparse indexer 等私有组不参与命中
        self.cacheable_group_ids = infer_cacheable_group_ids(kv_cache_groups)
        # 传输/对齐用 block size：DCP 开启时 token-sharded 组会按 context 分片数放大
        self.grouped_block_size = infer_group_block_sizes(
            vllm_config.cache_config.block_size, kv_cache_groups, dcp_size=self.dcp_size
        )
        self.hash_block_size = kv_cache_config.hash_block_size
        # hash 粒度必须整除每个组的 block size，否则 hash 下标无法与块一一对应
        for group_id in self.cacheable_group_ids:
            group_block_size = self.grouped_block_size[group_id]
            assert group_block_size % self.hash_block_size == 0, "block_size must be divisible by hash_block_size"
        # 单 group 时直接用 0 号粒度，仅作兼容默认值
        self.block_size = self.grouped_block_size[0]
        # 所有可缓存组 block size 的最小公倍数：跨组对齐与整页边界
        self.lcm_block_size = math.lcm(*(self.grouped_block_size[i] for i in self.cacheable_group_ids))
        # Match the scheduler's whole-page protocol for layerwise and HiSparse.
        # layerwise/HiSparse 有自己的整页协议，只有纯整块模式才允许 hash 级部分命中
        self.enable_partial_hash_hits = (
            not use_layerwise
            and not has_hisparse_cache_layout(kv_cache_config)
            and kv_cache_config.cache_hit_alignment_tokens < self.lcm_block_size
        )
        # group 数决定 metadata/key 前缀数量，必须与 kv_cache_config 完全一致
        self.num_kv_cache_groups = len(self.grouped_block_size)
        # cache family 区分 full attention / mamba / 压缩等不同 key 命名空间
        self.kv_cache_group_families = infer_group_cache_families(kv_cache_groups, self.compress_ratios, self.hf_config)
        # align 模式的 Mamba 组用 block 0 表示“空块”，生成 key 时必须跳过
        self.group_uses_align_state = self._infer_group_uses_align_state()
        # 非 TP 复制的 Mamba 组要求所有 TP×PCP rank 各自保存自己的分片
        self.sharded_mamba_group_ids = get_sharded_mamba_group_ids(kv_cache_config)
        # 传输粒度（多组时取 lcm）：一次 get/put 覆盖的最小公共 token 数
        self.cache_transfer_granularity = infer_cache_transfer_granularity(
            self.grouped_block_size, self.lcm_block_size, self.cacheable_group_ids
        )

        # 打印关键布局参数：出问题时能一眼看出 group 数/block 粒度是否符合预期
        logger.info(
            "use_hybrid: %s, use_mamba: %s, num_kv_cache_groups: %s, hash_block_size: %s, lcm_block_size: %s",
            self.use_hybrid,
            self.use_mamba,
            self.num_kv_cache_groups,
            self.hash_block_size,
            self.lcm_block_size,
        )

    def _collect_group_pp_ranks(self) -> tuple[tuple[int, ...], ...] | None:
        """Collect the PP ranks that own each projected global cache group."""
        # 非 PP 或 layerwise 不需要跨 stage owner 表：key 里的 pp_rank 直接用本地值
        if self.kv_cache_config is None or self.pp_size <= 1 or self.use_layerwise:
            return None
        # 每个 stage 只上报“本 stage 的哪些 group 非空”，用一个 bool 元组即可
        local_groups = tuple(bool(group.layer_names) for group in self.kv_cache_config.kv_cache_groups)
        gathered: list[tuple[bool, ...]] = [()] * self.pp_size
        # 用 PP 组的 CPU 通信域做控制面对象收集，避免占用 NPU 通信带宽
        torch.distributed.all_gather_object(gathered, local_groups, group=get_pp_group().cpu_group)
        # 转置成 per-group 的 owner 列表，顺序即 rank 升序，展开 key 时需保持一致
        owners = tuple(
            tuple(rank for rank, rank_groups in enumerate(gathered) if rank_groups[group_id])
            for group_id in range(len(local_groups))
        )
        # 任何组在所有 stage 都没有层，说明配置非法，继续下去会静默漏加载
        assert all(owners), "Each global cache group must have at least one PP owner"
        return owners

    def _compute_use_hybrid(self, vllm_config, kv_cache_groups) -> bool:
        # 判定标准交给公共函数，保证与调度器和其他连接器看到同样的 group 结构
        return uses_hybrid_kv_cache(vllm_config.scheduler_config, kv_cache_groups)

    def _init_key_head_config(self, model_config) -> None:
        # 当前处理到的层，layerwise 加载时逐层推进
        self.current_layer = 0

        # MLA 只有一份共享 latent，等价于 1 个 KV head
        if self.use_mla:
            self.num_kv_head = 1
        else:
            self.num_kv_head = model_config.get_total_num_kv_heads()

        if self.num_kv_head < self.tp_size:
            # KV head 少于 TP 时，put_step 个 TP rank 复制同一份 head 数据
            # 它们共享同一个 head_or_tp_rank，因此共享 key 与 block
            self.put_step = self.tp_size // self.num_kv_head
            self.head_or_tp_rank = self.tp_rank // self.put_step
        else:
            # 每个 TP rank 独占不同 head 分片，key 直接用自己的 rank
            self.head_or_tp_rank = self.tp_rank
            self.put_step = 1
        if self.use_kvpp:
            # Every owner saves all blocks of its layer shard, including its MTP replica.
            # KVPP owner 持有整层（含 MTP 副本），不再按 head 分片
            self.head_or_tp_rank = self.kvpp_rank
            self.put_step = 1
        # my_key_index：把 PCP/DCP/head 三维压成“每层所有分片”中的本 rank 序号
        self.my_key_index = (
            self.pcp_rank * self.dcp_size * (self.tp_size // self.put_step)
            + self.dcp_rank * (self.tp_size // self.put_step)
            + self.head_or_tp_rank
        )
        # 每层需要的不同 key 变体数：PCP 段 × DCP shard × TP head 分组
        self.num_ranks_per_layer = self.pcp_size * self.dcp_size * (self.tp_size // self.put_step)

        extra_cfg = self._extra_config
        # 用本地 TP 与对端 TP（来自 prefill_tp_size/decode_tp_size）推导是否 mismatch
        tp_mismatch_info = infer_tp_mismatch_info(
            self.kv_role,
            extra_cfg,
            self.tp_size,
            self.num_kv_head,
            self.use_mla,
        )
        self.peer_tp_size = tp_mismatch_info.peer_tp_size
        self.effective_tp_size = tp_mismatch_info.effective_tp_size
        self.tp_mismatch = tp_mismatch_info.enabled
        if self.tp_mismatch:
            # 稀疏布局下各 entry 的 block_len 不一致，strided 子 key 无法统一切片
            if self.use_sparse:
                raise ValueError(
                    f"TP mismatch (local_tp={self.tp_size}, peer_tp={self.peer_tp_size}) "
                    "is not supported with sparse KV layouts (use_sparse=True). "
                    "Strided I/O requires uniform block_len across all cache entries."
                )
            # 非 layerwise 混合布局（如 DSV4）同理：strided 路径只支持单个 dense KV 组
            if self.use_hybrid and not self.use_layerwise:
                raise NotImplementedError(
                    f"TP mismatch (local_tp={self.tp_size}, peer_tp={self.peer_tp_size}) "
                    "is not yet supported with hybrid KV cache layouts (e.g. DSV4). "
                    "The strided I/O path assumes a single dense KV group."
                )
            # 本 rank 的 head 数与“对端每个 rank 的 head 分片数”不同，据此拆子 key
            self.local_heads_per_rank = tp_mismatch_info.local_heads_per_rank
            self.effective_heads_per_rank = tp_mismatch_info.effective_heads_per_rank
            self.num_sub_keys = tp_mismatch_info.num_sub_keys
            logger.info(
                "TP mismatch detected: local_tp=%d, peer_tp=%d, effective_tp=%d, "
                "local_heads_per_rank=%d, effective_heads_per_rank=%d, num_sub_keys=%d",
                self.tp_size,
                self.peer_tp_size,
                self.effective_tp_size,
                self.local_heads_per_rank,
                self.effective_heads_per_rank,
                self.num_sub_keys,
            )
        else:
            # 非 mismatch 时也保留同样字段，调用方无需分支即可取到等价信息
            self.local_heads_per_rank = tp_mismatch_info.local_heads_per_rank
            self.effective_heads_per_rank = tp_mismatch_info.effective_heads_per_rank
            self.num_sub_keys = tp_mismatch_info.num_sub_keys

    def _hisparse_pcp_group_sharding(self) -> tuple[tuple[int, int], ...]:
        # 仅 HiSparse 且 PCP>1 时才需要把组的 PCP 分片信息写进 key 命名空间
        if self.pcp_size == 1 or not has_hisparse_cache_layout(self.kv_cache_config):
            return ()
        assert self.kv_cache_config is not None
        groups = []
        for group_id in self.cacheable_group_ids:
            group = self.kv_cache_config.kv_cache_groups[group_id]
            # HiSparse 组必须整体驻留 host（mirror）或是 indexer 组，否则分片 key 语义不成立
            if not group.host_resident and group.role != KVCacheGroupRole.HISPARSE_INDEXER:
                raise ValueError(f"Invalid HiSparse PCP group {group_id}: role={group.role}")
            # 记录 (group_id, 该组的 TP 分片数)，namespace 据此生成 PCP 分片后缀
            groups.append((group_id, self.get_group_tp_size(group_id)))
        return tuple(groups)

    def _init_metadata(self, model_config, vllm_config, extra_config) -> None:
        partitions = None
        # 只有 Decode 侧（consumer）且需要写池时，才重建 Prefill 的 PP 层分区
        if self.kv_role == "kv_consumer" and self.can_put:
            num_hidden_layers = model_config.hf_text_config.num_hidden_layers
            partition_list_str = extra_config.get("prefill_pp_layer_partition", None)
            prefill_pp_size = int(extra_config.get("prefill_pp_size", 1))

            if partition_list_str is not None:
                try:
                    # 显式配置优先：逗号分隔的各 stage 层数，必须与 PP 数和总层数一致
                    partitions = [int(layer) for layer in partition_list_str.split(",")]
                except ValueError as err:
                    raise ValueError("Invalid partition string: {}".format(partition_list_str)) from err
                if len(partitions) != prefill_pp_size:
                    raise ValueError(f"{len(partitions)=} does not match {prefill_pp_size=}.")
                if sum(partitions) != num_hidden_layers:
                    raise ValueError(f"{sum(partitions)=} does not match {num_hidden_layers=}.")
            else:
                # 未配置时均分
                layers_per_partition = num_hidden_layers // prefill_pp_size
                partitions = [layers_per_partition for _ in range(prefill_pp_size)]

                # 余数从最后一个 stage 往前补 1，保证总和精确等于总层数
                if remaining_layers := num_hidden_layers % prefill_pp_size:
                    for i in range(2, remaining_layers + 2):
                        partitions[-i] += 1

        # namespace 汇总模型名、DCP、传输粒度与 HiSparse 分片，是 key 前缀的公共部分
        pool_key_namespace = build_pool_key_namespace(
            vllm_config,
            self.kv_cache_config,
            self.dcp_size,
            self.cache_transfer_granularity,
            group_sharding=self._hisparse_pcp_group_sharding(),
        )
        self.metadata: list[KeyMetadata] = []
        # 逐 group 生成 KeyMetadata：不同 group 的 rank/group 字段与 cache family 均不同
        for group_id in range(self.num_kv_cache_groups):
            # the mamba kv_heads is not same with the full attention, can't share the cache data
            # align 态 Mamba 的 KV head 与 full attention 不同，不能共享 cache 数据
            group_tp_rank = self.tp_rank if self.group_uses_align_state[group_id] else self.head_or_tp_rank
            if group_id in self.sharded_mamba_group_ids:
                # Layerwise keys carry PCP coordinates in their own suffix.
                # sharded Mamba：layerwise 的 key 自带 PCP 坐标，整块模式则把 PCP 展平进 rank
                group_tp_rank = self.tp_rank if self.use_layerwise else self.tp_rank * self.pcp_size + self.pcp_rank
            self.metadata.append(
                KeyMetadata(
                    pool_key_namespace,
                    group_tp_rank,
                    self.dcp_rank,
                    self.pp_rank,
                    group_id,
                )
            )

        # token_database 持有 metadata 与 block 视图，是收发线程唯一的布局来源
        self.token_database = ChunkedTokenDatabase(
            self.metadata, self.grouped_block_size, partitions, hash_block_size=self.hash_block_size
        )
        # coordinator 仅在混合 cache 时存在，负责跨组命中仲裁与 mask 生成
        self.cache_coordinator = self._build_cache_coordinator()
        # 反向注入：token_database 的 mask/可达性查询都委托给 coordinator
        self.token_database.cache_coordinator = self.cache_coordinator

    def _init_backend(self, parallel_config, extra_config) -> None:
        # 后端表项给出模块路径与类名，避免在这里硬编码各厂商实现
        backend = backend_map.get(self.backend.lower())
        assert backend is not None
        backend_path = backend.get("path")
        backend_name = backend.get("name")
        assert backend_path is not None and backend_name is not None
        # 按需 import：不同后端依赖的 SDK 不同，未使用的后端不应被加载
        backend_module = importlib.import_module(backend_path)
        real_backend = getattr(backend_module, backend_name)

        backend_kwargs = {}
        # lazy_init is requested for compressed models and for sparse-indexer
        # models that run the packed C8 cache path. The v0.26 trigger was
        # fabric memory with c8_enable_reshape_optim; on main the packed path
        # is the dtype-derived native default (sparse + fp8/int8), so the gate
        # tracks that condition instead of the removed knob. Each backend owns
        # the hardware/protocol checks that decide whether it can honor the
        # request (Mooncake honors it under fabric memory, Memcache under
        # device_sdma).
        cache_dtype = self.vllm_config.cache_config.cache_dtype
        # 稀疏 + fp8/int8 走打包 C8 路径，需要在首次使用时才建立资源
        packed_c8_path = self.use_sparse and cache_dtype in ("fp8", "int8")
        # Qwen3.8-Flash-Next also needs deferred setup without compress_ratios,
        # including cache dtypes outside the packed C8 path.
        architectures = getattr(self.hf_config, "architectures", None) or []
        # 压缩模型、打包 C8、特定 Qwen 结构都需要延迟初始化
        backend_kwargs["lazy_init"] = (
            self.use_compress or packed_c8_path or "Qwen4ExpForConditionalGeneration" in architectures
        )
        # The connector's extra_config (with MultiConnector the child's own
        # config, not the top-level one) carries the QoS the backends inject.
        # 透传 QoS 等参数；MultiConnector 时这里是子连接器配置
        backend_kwargs["extra_config"] = extra_config
        # 实例化后端；真实内存注册在 register_kv_caches 里由 BufferDescriptor 完成
        self.m_store = real_backend(  # type: ignore[misc]
            parallel_config,
            **backend_kwargs,
        )

    def _init_kv_events(self, vllm_config) -> None:
        kv_event_config = vllm_config.kv_events_config
        self.enable_kv_events = False
        # 只有显式开启 KV cache 事件才收集 BlockStored；该路径有额外事件构造开销
        if kv_event_config and kv_event_config.enable_kv_cache_events:
            self.enable_kv_events = True

    def _stop_transfer_threads(self) -> None:
        threads = [thread for thread in (self.kv_send_thread, self.kv_recv_thread) if thread is not None]
        # 先给所有线程置停止位，再统一 join，避免一个线程阻塞时另一个收不到停止信号
        for thread in threads:
            thread.stop()
        for thread in threads:
            if thread.is_alive():
                thread.join()

    def shutdown(self) -> None:
        # 幂等：重复 shutdown 直接返回；后端 close 与线程停止只能发生一次
        if self._closed:
            return
        self._stop_transfer_threads()
        self.m_store.close()
        self._closed = True

    def _build_cache_coordinator(self) -> AscendStoreCoordinator | None:
        # 非混合 cache 没有跨组语义，返回 None 走逐组简单路径
        if self.kv_cache_config is None or not self.use_hybrid:
            return None
        retention_interval = self.kv_cache_config.prefix_cache_retention_interval
        # 保留区间/block 粒度必须与调度器一致，否则 mask 与 key 对不上
        return AscendStoreCoordinator(
            self.kv_cache_config.kv_cache_groups,
            scheduler_block_size=self.cache_transfer_granularity,
            hash_block_size=self.hash_block_size,
            group_block_sizes=self.grouped_block_size,
            group_cache_families=self.kv_cache_group_families,
            use_eagle=self.use_eagle,
            retention_interval=retention_interval,
            enable_partial_hash_hits=self.enable_partial_hash_hits,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
        )

    def _infer_group_uses_align_state(self) -> list[bool]:
        # 无 config（单测/部分初始化）时按非 align 处理，避免误跳块
        if self.kv_cache_config is None:
            return [False]

        group_uses_align_state: list[bool] = []
        for group in self.kv_cache_config.kv_cache_groups:
            kv_cache_spec = get_group_layout(group)
            # 组内混合 spec 时逐层展开，否则该组只有一个 spec
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                specs = [kv_cache_spec.kv_cache_specs[layer_name] for layer_name in group.layer_names]
            else:
                specs = [kv_cache_spec]
            # 组内只要有一个 layer 是 align 模式 Mamba，整组都按“空块需跳过”处理
            group_uses_align_state.append(
                any(
                    isinstance(spec, MambaSpec) and getattr(spec, "mamba_cache_mode", None) == "align" for spec in specs
                )
            )
        return group_uses_align_state

    @staticmethod
    def _uses_mamba_kv_cache(use_hybrid: bool, kv_cache_config: KVCacheConfig | None):
        # 非混合 cache 不可能有 Mamba 组，直接短路
        if not use_hybrid or kv_cache_config is None:
            return False
        for group in kv_cache_config.kv_cache_groups:
            kv_cache_spec = get_group_layout(group)
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                # 混合 spec 组里任一 layer 是 Mamba 即认为含 Mamba
                if any(isinstance(spec, MambaSpec) for spec in kv_cache_spec.kv_cache_specs.values()):
                    return True
            elif isinstance(kv_cache_spec, MambaSpec):
                return True
        return False

    @staticmethod
    def _as_cache_tuple(cache_or_caches) -> tuple[torch.Tensor, ...]:
        # 单 tensor 与 tuple 统一成 tuple，后续按 entry 逐个算地址
        if isinstance(cache_or_caches, torch.Tensor):
            cache_or_caches = (cache_or_caches,)
        # NoPE MLA exposes an empty RoPE view whose data_ptr() is zero.
        # 丢弃 numel==0 的视图：其 data_ptr 为 0，注册会得到非法地址
        return tuple(cache for cache in cache_or_caches if cache.numel())

    def _get_cache_block_metadata(
        self, cache: torch.Tensor, *, num_blocks: int | None = None
    ) -> tuple[int, int, int, int]:
        tensor_num_blocks = cache.shape[0]
        if num_blocks is None:
            num_blocks = self.num_blocks
        # 张量第 0 维可能含 Host mirror 的额外块；num_blocks 是调度器可见块数
        assert tensor_num_blocks % num_blocks == 0, (
            "The external block size must be an integer multiple of the kernel block size."
        )
        # 一个调度器 block 对应 scale 个物理(kernel) block
        block_size_scale = tensor_num_blocks // num_blocks
        # block_len：一个调度器 block 的有效字节数（不含块间空洞）
        block_len = cache[0].numel() * cache.element_size() * block_size_scale
        # block_stride：跨一个 block 的地址步长，kernel 的块间 padding 已包含
        block_stride = cache.stride(0) * cache.element_size() * block_size_scale
        # Registration covers the physical span, including gaps between kernel
        # blocks inside one scheduler block and non-contiguous inner views.
        # region_len：首元素到末元素的物理跨度，覆盖块内空洞与非连续内层视图
        region_len = (
            (1 + sum((size - 1) * stride for size, stride in zip(cache.shape, cache.stride()))) * cache.element_size()
            if cache.numel()
            else 0
        )
        return block_len, block_stride, region_len, block_size_scale

    def _get_cache_transfer_segments(
        self, cache: torch.Tensor, *, num_blocks: int | None = None
    ) -> list[tuple[int, int, int]]:
        """Describe full-block pool transfers without crossing kernel-page gaps.

        Both bulk and layerwise transfers must preserve physical-block gaps.
        Partial layerwise transfers also retain each segment's token interval.
        """
        block_len, block_stride, _, scale = self._get_cache_block_metadata(cache, num_blocks=num_blocks)
        # 先把 block 粒度换算成单个物理 page 的字节数与步长
        physical_bytes = block_len // scale
        physical_stride = block_stride // scale
        # 无 scale 或物理 page 连续时，一个描述符即可覆盖整个 block
        if scale == 1 or physical_stride == physical_bytes:
            return [(cache.data_ptr(), block_len, block_stride)]
        # 否则要求块内连续，才能按物理 page 逐段描述（段内连续、段间有 stride）
        if not cache[0].is_contiguous():
            raise ValueError("Segmented KV pool transfer requires contiguous data inside each physical block.")
        # 每段 base 前进一个物理 stride，段长=单 page 字节；所有 block 共用同一 block_stride
        return [(cache.data_ptr() + index * physical_stride, physical_bytes, block_stride) for index in range(scale)]

    def _get_combined_cache_transfer_segments(
        self, caches: tuple[torch.Tensor, ...], group_id: int, *, num_blocks: int | None = None
    ) -> list[tuple[int, int, int]] | None:
        """Coalesce adjacent MLA components for complete bulk pages only.

        The packed object becomes physical-page major. All readers and writers
        must use this layout and a fresh namespace when upgrading an old pool.
        Layerwise/partial transfers retain component-major segment metadata.
        """
        # 只有整块、非 layerwise、恰好两个分量（如 MLA latent+rope）才考虑合并
        if self.use_layerwise or len(caches) != 2:
            return None
        extra_config = getattr(self, "_extra_config", None)
        # 部分块（discard_partial_chunks=False）仍需按分量描述，避免跨段读取越界
        if not isinstance(extra_config, dict) or extra_config.get("discard_partial_chunks", True) is not True:
            return None
        # Decode 保存/TP mismatch 的读取粒度不同，合并会破坏逐分量寻址
        if extra_config.get("save_decode_cache", False) or getattr(self, "tp_mismatch", False):
            return None
        # DCP/KVPP 会改变 entry 的 stride 与 owner，合并条件不再成立
        if getattr(self, "dcp_size", 1) != 1 or getattr(self, "use_kvpp", False):
            return None
        block_sizes = getattr(self, "grouped_block_size", ())
        granularity = getattr(self, "cache_transfer_granularity", 0)
        # 只有传输粒度是组 block size 的整数倍时，才可能按整页合并
        if group_id >= len(block_sizes) or not granularity or granularity % block_sizes[group_id]:
            return None
        align_state = getattr(self, "group_uses_align_state", ())
        # align 态 Mamba 组的 block 0 是空块，不存在“两分量连续”的布局
        if group_id < len(align_state) and align_state[group_id]:
            return None
        first, second = caches
        # 两分量必须同形/同 dtype/同设备且来自同一 storage，才可能物理相邻
        if (
            first.ndim != 4
            or second.ndim != 4
            or first.shape[:-1] != second.shape[:-1]
            or first.dtype != second.dtype
            or first.device != second.device
            or self._get_storage_key(first) != self._get_storage_key(second)
            or not first[0].is_contiguous()
            or not second[0].is_contiguous()
        ):
            return None
        first_len, block_stride, _, scale = self._get_cache_block_metadata(first, num_blocks=num_blocks)
        second_len, second_stride, _, second_scale = self._get_cache_block_metadata(second, num_blocks=num_blocks)
        # 两个分量的 scale 与 block_stride 必须一致，否则无法用同一 page stride 描述
        if scale <= 1 or scale != second_scale or block_stride != second_stride:
            return None
        first_bytes = first_len // scale
        page_bytes = (first_len + second_len) // scale
        page_stride = block_stride // scale
        # 第二分量必须紧贴第一分量，且单个 page 空间能容纳两分量
        if second.data_ptr() != first.data_ptr() + first_bytes or page_stride < page_bytes:
            return None
        # 完全连续的 page：一个描述符覆盖两分量，跨 block 仍用 block_stride
        if page_stride == page_bytes:
            return [(first.data_ptr(), first_len + second_len, block_stride)]
        # 有块内 padding 时逐 page 描述：page 内两分量连续、page 间按 page_stride 跳
        return [(first.data_ptr() + index * page_stride, page_bytes, block_stride) for index in range(scale)]

    @staticmethod
    def _get_storage_key(cache: torch.Tensor) -> int:
        try:
            # 用底层 storage 指针判定“是否同一块分配”，同 allocation 的子视图会得到同值
            return cache.untyped_storage().data_ptr()
        except AttributeError:
            # 旧版 torch 没有 untyped_storage，回退到 typed storage
            return cache.storage().data_ptr()

    def _extract_physical_layer_index(self, layer_name: str) -> int:
        base_layers = getattr(
            self.hf_config,
            "num_hidden_layers",
            self.num_layers,
        )
        # 基础层数取 hf_config.num_hidden_layers；MTP/草稿层号在其后顺延
        return get_physical_layer_index(layer_name, base_layers)

    def _global_group_alloc_size(self, group_id: int) -> int:
        gbl = self.group_block_len.get(group_id) or []
        # 未收集到该组布局时退回单层 page 大小，至少保证地址计算不崩
        if not gbl:
            return self.page_size_bytes
        # Backward compatibility: when total_layers is not set (unit tests,
        # partial init), fall back to the LOCAL sum (pre-PP behavior).
        total_layers = getattr(self, "total_layers", None)
        # total_layers 缺失（单测/部分初始化）时沿用旧的“本地层求和”行为
        if not total_layers or not isinstance(total_layers, int):
            return sum(gbl)
        n_local = int(self.group_num_layers.get(group_id, 0))
        # 本 stage 没有该组任何层：没有本地区间可分配
        if n_local <= 0:
            return sum(gbl)
        shard_bytes = sum(gbl)
        # DCP shard-major layout: ranks sharing head_or_tp_rank (put_step>1,
        # e.g. MLA) hold different context shards of the same logical block
        # and share ONE region, so the region must cover all shards. The
        # per-shard stride covers the stage-local group payload, aligned
        # up to the GVA hugepage size. Hybrid DSA groups have non-uniform
        # per-layer bytes, and an unaligned stride yields GVA addresses that
        # SDMA rejects. With put_step == 1 every rank owns a distinct region
        # key and no shard separation is needed.
        if self.put_step > 1 and self.dcp_size > 1:
            # 共享 head_or_tp_rank 的 rank 各持同一逻辑块的不同 DCP 分片，共用一段 region
            gva_align = 2 * 1024 * 1024
            # 每分片 stride 上取整到 2MB：GVA 大页对齐，否则 SDMA 会拒绝该地址
            shard_stride = (shard_bytes + gva_align - 1) // gva_align * gva_align
            # region 必须覆盖全部 DCP 分片
            return shard_stride * self.dcp_size
        # put_step==1 时每个 rank 有独立 region key，无需按分片放大
        return shard_bytes

    def _infer_cache_group_metadata(self, group_id: int, layer_names: list[str]):
        # 每个 entry 的 base 地址/块长/块步长，以及它在“块内第几段/共几段”的位置
        group_addrs: list[int] = []
        group_block_lens: list[int] = []
        group_block_strides: list[int] = []
        group_cache_entry_segments: list[tuple[int, int]] = []
        # 同一物理层可能被多个名字引用（MTP/共享层），先按物理层聚合
        layer_names_by_physical: dict[int, list[str]] = {}
        # Host mirror 时张量块数与调度器块数不同，取 host 侧块数做 scale 换算
        num_blocks = self._get_host_num_blocks(layer_names[0]) if layer_names else None
        for layer_name in layer_names:
            phys = self._extract_physical_layer_index(layer_name)
            # 全局层号先映射到本 stage 的局部连续层号，组内偏移才与本地张量一致
            phys = self._global_to_local_layer.get(phys, phys)
            layer_names_by_physical.setdefault(phys, []).append(layer_name)

        # 每个物理层的 entry 区间起点；layerwise 用它切出单层的地址表
        layer_cache_entry_offsets = [0]
        for phys in sorted(layer_names_by_physical):
            # KVPP 需要反向索引：该物理层出现在哪些 (group, group 内层号) 中
            if getattr(self, "use_kvpp", False):
                self.physical_layer_to_group_layers.setdefault(phys, []).append(
                    (group_id, len(layer_cache_entry_offsets) - 1)
                )
            # 同层多分量按固定顺序展开，保证不同 rank 算出的 entry 顺序一致
            for layer_name in sorted(layer_names_by_physical[phys]):
                cache_or_caches = self.kv_caches[layer_name]
                caches = self._as_cache_tuple(cache_or_caches)
                # 能合并的 MLA 分量只产生一个描述符，否则逐分量、逐 segment 展开
                combined = self._get_combined_cache_transfer_segments(caches, group_id, num_blocks=num_blocks)
                cache_segments = (
                    [combined]
                    if combined is not None
                    else [self._get_cache_transfer_segments(cache, num_blocks=num_blocks) for cache in caches]
                )
                for segments in cache_segments:
                    for segment_index, (base_addr, block_len, block_stride) in enumerate(segments):
                        # 记录段位置：prepare_value 据此把 token 区间裁剪到单个物理 page 内
                        group_cache_entry_segments.append((segment_index, len(segments)))
                        group_addrs.append(base_addr)
                        group_block_lens.append(block_len)
                        group_block_strides.append(block_stride)
                if combined is not None:
                    logger.info(
                        "KVPool coalesced bulk cache layer=%s group=%d descriptors=%d->%d",
                        layer_name,
                        group_id,
                        2 * (caches[0].shape[0] // (num_blocks or self.num_blocks)),
                        len(combined),
                    )
            layer_cache_entry_offsets.append(len(group_addrs))
        self.group_kv_caches_base_addr[group_id] = group_addrs
        self.group_block_len[group_id] = group_block_lens
        self.group_block_stride[group_id] = group_block_strides
        self.group_layer_cache_entry_offsets[group_id] = layer_cache_entry_offsets
        self.group_cache_entry_segments[group_id] = group_cache_entry_segments
        # 组内物理层数（不是 entry 数），供 DCP 区间大小与 layerwise 切片使用
        self.group_num_layers[group_id] = len(layer_names_by_physical)

    def _align_kv_ptrs(self, registered_regions: dict[int, tuple[int, int]]):
        """
        In hybrid scenario, where a KVCacheTensor is shared by multiple layers,
        but sometimes, layers cannot be evenly distributed among multiple groups,
        the layers sharing the KVCacheTensor may not completely occupy all the space of the KVCacheTensor.
        This results in the calculated start address not being the previously aligned address.
        Therefore, we down-align the start address to meet the 2MB alignment requirement.
        """
        # 只有混合布局会出现多个层共享同一 allocation、且未占满的情况
        if not self.use_hybrid:
            return
        alignment = DEVICE_BUFFER_ALIGNMENT
        for storage_key in registered_regions:
            # Host 区间绝不能向下取整：Host 分配前的字节不属于本池，会注册越界内存
            if self._transfer_layout is not None and storage_key in self._transfer_layout.host_storage_base_ptrs:
                continue
            start, end = registered_regions[storage_key]
            # 向下对齐起点以覆盖共享 allocation 的前缀空洞，满足 2MB 注册要求
            new_start = start // alignment * alignment
            # Because the addresses of raw tensors are aligned to 2MB,
            # all shared sub-tensors, when aligned downwards, should theoretically not exceed the address bounds.
            # 原始张量按 2MB 对齐，子张量下取整后不应越过 allocation 起点
            assert new_start >= storage_key, "invalid kv cache tensor, raw tensor ptr must be align to 2MB"
            registered_regions[storage_key] = (new_start, end)

    def _recoverssm_store_caches(self, kv_caches):
        """Export the model's copyable state prefix, leaving verification records local."""
        if self.kv_cache_config is None:
            raise ValueError("RecoverSSM pooling requires KV cache specs")
        # 结果从原 dict 复制：只替换 Mamba 层，其他层保持原视图
        result = dict(kv_caches)
        copy_funcs = None
        for group in self.kv_cache_config.kv_cache_groups:
            specs = get_group_layout(group)
            for name in group.layer_names:
                spec = specs.kv_cache_specs[name] if isinstance(specs, UniformTypeKVCacheSpecs) else specs
                # 只处理 Mamba 层；full attention 的 KV 不需要 state 拷贝语义
                if not isinstance(spec, MambaSpec):
                    continue
                # 投机状态块无法可靠复制，开启 RecoverSSM 时必须为 0
                if spec.num_speculative_blocks != 0:
                    raise ValueError("RecoverSSM pooling requires zero speculative state blocks")
                if copy_funcs is None:
                    # copy funcs 只需构建一次：需要模型类与 Mamba 组信息
                    mamba_groups = get_mamba_groups(self.kv_cache_config)
                    model_cls = get_model_cls(self.vllm_config.model_config)
                    copy_funcs = model_cls.get_mamba_state_copy_funcs({s.mamba_type for s in mamba_groups})
                caches = self._as_cache_tuple(kv_caches[name])
                # 每个 mamba_type 对应一组状态拷贝函数，数量决定要暴露几个持久张量
                num_states = len(copy_funcs[spec.mamba_type])
                if len(caches) < num_states:
                    raise ValueError(
                        f"RecoverSSM pooling layer {name!r} requires at least {num_states} persistent state tensors, "
                        f"got {len(caches)}"
                    )
                # 只保留前 num_states 个持久状态，校验记录留在本地不写入池
                result[name] = caches[:num_states]
        return result

    _transfer_layout: HiSparseTransferLayout | None = None

    def _get_host_num_blocks(self, name: str) -> int | None:
        # 非 HiSparse 时返回 None，表示张量块数即调度器块数
        layout = self._transfer_layout
        return layout.get_host_num_blocks(name) if layout is not None else None

    # 【阅读提示】注册入口：先处理 Recoverssm / HiSparse 的视图替换，
    # 再确定 num_blocks，最后交给 _register_kv_caches 完成地址计算与线程启动。
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        # RecoverSSM 先把 kv_caches 换成“只含可复制 state 前缀”的视图
        if self.use_recoverssm:
            kv_caches = self._recoverssm_store_caches(kv_caches)
        excluded_layer_names = None
        # 每次注册都重置：上一次的 HiSparse 布局不能泄漏到新的张量集合
        self._transfer_layout = None
        if has_hisparse_cache_layout(self.kv_cache_config):
            assert self.kv_cache_config is not None
            # HiSparse：把 host mirror/indexer 视图替换进 kv_caches，并返回不参与注册的层
            self._transfer_layout, kv_caches, excluded_layer_names = plan_hisparse_store_views(
                self.kv_cache_config,
                kv_caches,
                self.vllm_config.compilation_config.static_forward_context,
                self._as_cache_tuple,
                self._get_storage_key,
            )
        # 块数必须在地址计算前确定（它决定 scale 与每块字节数）
        self._set_num_blocks(kv_caches)
        # 地址表、group 元数据与线程启动都在这里完成
        self._register_kv_caches(kv_caches, excluded_layer_names=excluded_layer_names)

    def _set_num_blocks(self, kv_caches: dict[str, torch.Tensor]) -> None:
        # 有 kv_cache_config 时以其块数为准（各 rank 共享同一块号空间）
        if self.kv_cache_config is not None:
            self.num_blocks = self.kv_cache_config.num_blocks
        else:
            # 否则从首层张量推断（单测或旧调用路径）
            first_cache = self._as_cache_tuple(next(iter(kv_caches.values())))[0]
            self.num_blocks = first_cache.shape[0]

    # 【阅读提示】注册核心：
    #   1) 为首层张量算 block_len/block_stride；
    #   2) KVPP 时只保留本 owner 负责的层；
    #   3) 逐层收集 base_addr 与区间，按 storage 合并成 registered_regions；
    #   4) 逐 group 推断 num_layers / layer 偏移 / 地址表；
    #   5) token_database.set_group_buffers 发布快照；
    #   6) m_store.register_buffer 注册后端可访问区间，最后启动收发线程。
    def _register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
        auxiliary_caches: dict[str, torch.Tensor] | None = None,
        excluded_layer_names: set[str] | None = None,
    ) -> None:
        first_name, first_kv_cache_tuple = next(iter(kv_caches.items()))
        first_kv_cache_tuple = self._as_cache_tuple(first_kv_cache_tuple)
        first_kv_cache = first_kv_cache_tuple[0]
        logger.info("num_blocks: %s", self.num_blocks)
        # 首层决定“一个调度器 block 有几个分量、每个分量多少字节”
        self.block_len = []
        self.block_stride = []
        # Host mirror 下首层张量块数可能大于调度器块数，用 host 块数做 scale 换算
        num_blocks = self._get_host_num_blocks(first_name)
        for cache in first_kv_cache_tuple:
            block_len, block_stride, _, _ = self._get_cache_block_metadata(cache, num_blocks=num_blocks)
            logger.info("block_shape: %s", cache.shape[1:])
            # 每个分量的 block_len/stride 是后续所有地址计算的基准
            self.block_len.append(block_len)
            self.block_stride.append(block_stride)

        # 分组容器在注册前清空，保证重复注册不会累积陈旧地址
        self.group_kv_caches_base_addr: dict[int, list[int]] = {}
        self.group_block_len: dict[int, list[int]] = {}
        self.group_block_stride: dict[int, list[int]] = {}
        self.group_layer_cache_entry_offsets: dict[int, list[int]] = {}
        self.group_cache_entry_segments: dict[int, list[tuple[int, int]]] = {}
        self.kv_caches = kv_caches
        if self.use_kvpp:
            # KVPP：每个 owner 保存自己层分片的全部块（含 MTP 副本），其余层跳过
            self.physical_layer_to_group_layers.clear()
            owners = map_kvpp_layers_to_owners(self.vllm_config, kv_caches.keys())
            kv_caches = {
                name: caches for name, caches in kv_caches.items() if owners.get(name) in (None, self.kvpp_rank)
            }
            # 过滤后 self.kv_caches 只留本 owner 的层，后续组元数据都基于它
            self.kv_caches = kv_caches
        # cache family 影响 key 前缀；按 group 展开成后端友好的 dict
        self.group_kv_cache_families: dict[int, str] = {
            group_id: get_group_cache_family(self.kv_cache_group_families, group_id)
            for group_id in range(self.num_kv_cache_groups)
        }
        self.group_num_layers: dict[int, int] = {}

        logger.info(
            "Registering KV_Caches. use_mla: %s, use_sparse: %s, shape %s",
            self.use_mla,
            self.use_sparse,
            first_kv_cache.shape,
        )

        self.kv_caches_base_addr = []

        # 注册区间按底层 storage 合并：同一 allocation 的多个子视图只登记一次
        registered_regions: dict[int, tuple[int, int]] = {}
        # 同时遍历 kv 与 auxiliary（HiSparse host mirror），保证后端能访问全部内存
        registration_caches = {**kv_caches, **auxiliary_caches} if auxiliary_caches else kv_caches
        for layer_name, cache_or_caches in registration_caches.items():
            num_blocks = self._get_host_num_blocks(layer_name)
            for cache in self._as_cache_tuple(cache_or_caches):
                base_addr = cache.data_ptr()
                # region 取“首元素到末元素”的物理跨度，块内空洞也要注册
                _, _, region_len, _ = self._get_cache_block_metadata(cache, num_blocks=num_blocks)
                if not isinstance(region_len, int):
                    region_len = 0
                self.kv_caches_base_addr.append(base_addr)
                storage_key = self._get_storage_key(cache)
                start = base_addr
                end = base_addr + region_len
                # 同一 storage 多次出现时取并集，避免重叠区间被后端拒绝
                if storage_key in registered_regions:
                    old_start, old_end = registered_regions[storage_key]
                    registered_regions[storage_key] = (min(old_start, start), max(old_end, end))
                else:
                    registered_regions[storage_key] = (start, end)

        # 混合布局下子张量起点可能未对齐，统一向下对齐到注册粒度
        self._align_kv_ptrs(registered_regions)

        if self.kv_cache_config is not None and self.use_hybrid:
            # 多 group 时按配置的组划分层；排除 HiSparse 不参与注册的层
            for group_id, group_spec in enumerate(self.kv_cache_config.kv_cache_groups):
                layer_names = [name for name in group_spec.layer_names if name not in (excluded_layer_names or ())]
                # KVPP 只保留本 owner 实际持有的层，组内偏移才与本地地址表一致
                if self.use_kvpp:
                    layer_names = [name for name in layer_names if name in kv_caches]
                self._infer_cache_group_metadata(group_id, layer_names)
        else:
            # 单 group（含非混合）时所有层同属 0 号组
            self._infer_cache_group_metadata(0, list(kv_caches.keys()))

        # group_num_layers is computed from the actual kv_caches dict which
        # includes ALL attention layers (main + MTP). For single-group models,
        # sum(group_num_layers.values()) equals the physical layer count
        # (including MTP). For multi-group models, it counts (group, layer)
        # pairs which is NOT the physical layer count — keep the original
        # num_layers (physical layers) in that case.
        original_num_layers = self.num_layers
        new_num_layers = sum(self.group_num_layers.values())
        # 单 group 下 kv_caches 含 MTP/草稿层，num_layers 需按真实物理层数修正
        # 多 group 时 group_num_layers 是 (group, layer) 对数，不能当层数使用
        if not self.use_kvpp and self.num_kv_cache_groups == 1 and new_num_layers != original_num_layers:
            self.num_layers = new_num_layers
            logger.info(
                "KVPoolWorker: updated num_layers %d -> %d (includes MTP/spec-decode draft layers).",
                original_num_layers,
                self.num_layers,
            )

        # 一个调度器 block 的全部字节数 = 首层各分量 block_len 之和
        self.page_size_bytes = sum(self.block_len)
        # 发布不可变布局快照；此后收发线程只读，不再修改这些 dict
        self.token_database.set_group_buffers(
            self.group_kv_caches_base_addr,
            self.group_block_len,
            self.group_block_stride,
            cache_role="kv",
            group_cache_families=self.group_kv_cache_families,
            group_num_layers=self.group_num_layers,
            group_layer_cache_entry_offsets=self.group_layer_cache_entry_offsets,
            group_cache_entry_segments=self.group_cache_entry_segments,
        )

        if self.tp_mismatch:
            # TP mismatch：预计算 strided 读写所需的 token 与 head 分片字节数
            first_cache = self._as_cache_tuple(next(iter(kv_caches.values())))[0]
            self.elem_size = first_cache.element_size()
            self.head_dim = first_cache.shape[-1]
            # block_len[0] = block_size * num_kv_head_per_local_rank * head_dim * elem_size
            # 除以 block size 得到每 token 字节数（本 rank 的全部 head）
            self.per_token_bytes = self.group_block_len[0][0] // self.block_size
            # 每个子 key 覆盖连续的一段 head，长度由对端有效 head 数决定
            self.sub_size_bytes = self.effective_heads_per_rank * self.head_dim * self.elem_size
            logger.info(
                "TP mismatch strided I/O: per_token_bytes=%d, sub_size_bytes=%d",
                self.per_token_bytes,
                self.sub_size_bytes,
            )

        # Host/device memory location and alignment are registration metadata shared by all backends.
        # HiSparse 用布局给出的 host/device 描述符；普通情况按 storage 区间注册 device buffer
        buffers = (
            self._transfer_layout.buffer_descriptors(registered_regions)
            if self._transfer_layout is not None
            else [BufferDescriptor(address=start, size_bytes=end - start) for start, end in registered_regions.values()]
        )
        self.m_store.register_buffer(buffers)
        # 注册完成后才能启动线程：线程启动即读 token_database 布局
        self._start_kv_transfer_threads()

    def _record_kv_connector_operation(self, operation: str, duration_seconds: float, num_keys: int) -> None:
        # 统计写入加锁：接收线程也会回调这里
        with self._kv_stats_lock:
            self._kv_stats.record_operation(operation, duration_seconds, num_keys)

    def get_stats(self) -> AscendStoreKVConnectorStats | None:
        with self._kv_stats_lock:
            # 空统计返回 None，避免调度器侧产生无意义的聚合项
            if self._kv_stats.is_empty():
                return None
            # 取出即置换新对象：聚合期间的新统计不会被一并清空
            stats = self._kv_stats
            self._kv_stats = AscendStoreKVConnectorStats()
            return stats

    def _record_invalid_blocks_ids(self, block_ids: Iterable[int]) -> None:
        new_block_ids = tuple(block_ids)
        # 空输入直接返回，避免无谓加锁
        if not new_block_ids:
            return
        with self._invalid_block_ids_lock:
            # 集合去重：同一坏块可能被多个 key/请求重复上报
            self._invalid_block_ids.update(new_block_ids)

    def _record_failed_request(self, request: ReqMeta) -> None:
        # 失败请求一律禁止后续保存，避免把坏前缀写进池
        request.can_save = False
        if self.num_kv_cache_groups > 1:
            # 多 group 的块号属于不同编号空间，回传块号会误伤其他组，改回传 req_id
            with self._invalid_block_ids_lock:
                self._failed_requests.add(request.req_id)
        else:
            # 单 group 可以精确到块：调度器只需丢弃这些块（0 号块是空块，不登记）
            self._record_invalid_blocks_ids([block_id for block_id in request.block_ids if block_id > 0])
        # 置位全局 save 开关，后续 step 不再提交保存（失败状态不可逆）
        self._save_disabled.set()

    def get_failed_requests(self) -> set[str]:
        # 先取 worker 自身记录的多组失败请求（取走即清空）
        with self._invalid_block_ids_lock:
            failed = self._failed_requests.copy()
            self._failed_requests.clear()
        if self.kv_send_thread is not None:
            # 发送线程的失败与 worker 记录互不重叠，直接并入
            failed.update(self.kv_send_thread.get_and_clear_failed_requests())
        if self.kv_recv_thread is not None and (not self.load_async or self.use_layerwise):
            # 异步整块模式的接收失败由 get_and_clear_receive_results 上报，这里不重复取
            failed.update(self.kv_recv_thread.get_and_clear_failed_requests())
        return failed

    def get_block_ids_with_load_errors(self) -> set[int]:
        with self._invalid_block_ids_lock:
            # 取走即清空：调度器每次只消费一次坏块列表
            invalid_blocks = self._invalid_block_ids.copy()
            self._invalid_block_ids.clear()
        return invalid_blocks

    def wait_for_previous_save(self) -> None:
        save_batch = self._previous_save_batch
        # 没有上一批（上一步没有可保存请求）时无需等待
        if save_batch is None:
            return

        assert self.kv_send_thread is not None
        send_thread = self.kv_send_thread
        wait_start = time.perf_counter()
        while True:
            # 每轮先查线程致命错误，避免 done 事件永远不置位时死等
            send_thread.raise_if_failed()
            # 批次完成即退出；超时后继续轮询失败状态
            if save_batch.done.wait(timeout=SAVE_BATCH_FAILURE_POLL_INTERVAL_S):
                break
        elapsed = time.perf_counter() - wait_start
        logger.debug(
            "Previous KV save batch completed after waiting %.3f ms tp_rank=%d",
            elapsed * 1000,
            self.tp_rank,
        )
        # 清空引用：调度器可回收这批 block，下一步会写入新的批次
        self._previous_save_batch = None

    # 【阅读提示】完成轮询：
    #   发送侧：清理 preempted/已结束请求的存储登记，取出已完成发送集合；
    #   接收侧：异步整块模式下取 (done_recving, failed)，同步/layerwise 只丢弃抢占；
    #   取消的加载也要补一个终止 ack，并标记失败，防止 HiSparse 发布半页。
    def get_finished(self, finished_req_ids: set[str], meta: AscendConnectorMetadata) -> tuple[set[str], set[str]]:
        if self.kv_send_thread is not None:
            send_thread = self.kv_send_thread
            # 被抢占请求的块会被立刻复用，必须先撤销其保存登记
            for req_id in meta.preempted_req_ids:
                # 整块/layerwise 发送线程都维护“已完成登记”，抢占后一并删除
                if isinstance(send_thread, (KVCacheStoreSendingThread, KVCacheStoreLayerSendingThread)):
                    send_thread.delete_finished_stored_request(req_id)
                # 只有整块线程维护保存水位，抢占后要复位以便重算
                if isinstance(send_thread, KVCacheStoreSendingThread):
                    send_thread.reset_saved_request(req_id)
                    self._retired_store_req_ids.discard(req_id)
            if isinstance(send_thread, KVCacheStoreSendingThread):
                for req_id in finished_req_ids:
                    # 仍有在途 store job：记入 retired，等 job 清零再真正清理
                    if send_thread.is_stored_request(req_id):
                        self._retired_store_req_ids.add(req_id)
                    else:
                        # 没有在途 job 的请求立即复位，避免水位表无限增长
                        send_thread.reset_saved_request(req_id)
                        self._retired_store_req_ids.discard(req_id)
                for req_id in self._retired_store_req_ids.copy():
                    # 复查 retired：job 全部完成后才释放保存水位
                    if not send_thread.is_stored_request(req_id):
                        send_thread.reset_saved_request(req_id)
                        self._retired_store_req_ids.discard(req_id)
            # 从完成集合中剔除被抢占的 req_id，防止重复上报给调度器
            self.kv_send_thread.discard_finished_requests(meta.preempted_req_ids)
            # Bulk save pins are released by per-event worker acknowledgements.
            # The scheduler does not defer request-level cleanup for these saves.
            # 整块保存的完成通过 worker meta 的事件 ack 上报，因此这里不返回 done_sending
            self.kv_send_thread.get_and_clear_finished_requests()
            done_sending: set[str] = set()
        else:
            done_sending = set()

        done_recving: set[str] = set()
        failed: set[str] = set()
        if self.kv_recv_thread is not None:
            if self.load_async and not self.use_layerwise:
                assert isinstance(self.kv_recv_thread, KVCacheStoreRecvingThread)
                # 异步整块：一次取出“已完成且成功/失败”的差集，并同步移除抢占项
                done_recving, failed = self.kv_recv_thread.get_and_clear_receive_results(
                    meta.loading_req_ids, meta.preempted_req_ids
                )
            else:
                # layerwise/同步模式没有接收队列结果，只需丢弃被抢占请求
                self.kv_recv_thread.discard_finished_requests(meta.preempted_req_ids)

        # A cancelled load that never reached the worker needs a terminal
        # acknowledgement, with failure set so HiSparse cannot publish its pages.
        # 取消的加载可能从未到达 worker：补一个终止 ack，防止调度器一直等
        done_recving.update(meta.cancelled_load_req_ids)
        # 同时标记失败，HiSparse 才不会把只写了一部分的页当作可发布
        failed.update(meta.cancelled_load_req_ids)
        if failed:
            with self._invalid_block_ids_lock:
                # 失败请求并入 worker 级集合，下一次 get_failed_requests 统一上报
                self._failed_requests.update(failed)

        logger.debug(
            "Number of completed KV cache send requests: %d, receive requests: %d, tp_rank:%d",
            len(done_sending),
            len(done_recving),
            self.tp_rank,
        )
        return done_sending, done_recving

    def ensure_store_initialized(self) -> None:
        ensure_initialized = getattr(self.m_store, "ensure_initialized", None)
        # 惰性后端（Mooncake/Memcache）只在真正使用前建连，未提供该接口的后端跳过
        if ensure_initialized is not None:
            ensure_initialized()

    def reset_store(self) -> None:
        """Drain queued puts, then wipe the backend.

        Join first so a put already on the send thread cannot land after
        ``remove_all`` and repopulate the pool with the previous weights.
        """
        if self.kv_send_thread is not None:
            # 先 join 发送队列：已在途的 put 必须在 remove_all 之前落地
            self.kv_send_thread.request_queue.join()
        # 否则旧权重的 put 会在清池后重新写回，造成跨权重污染
        self.m_store.remove_all()

    # 【阅读提示】同步查询入口（layerwise 直查用）：逐 group 拼 key 后 exists，
    # 取“连续命中”或“Mamba 不连续命中”的最后一个对齐位置；多组取最小值。
    # 有 coordinator 且非 layerwise 时优先走 _lookup_with_coordinator。
    def lookup(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        kv_cache_group_ids: list[int] | None = None,
        use_layerwise: bool = False,
    ) -> int:
        """
        Checks the existence of KV cache of the tokens from the cache engine.
        :param tokens: the input tokens, with shape [seq_len]
        :return: An int indicating how many prefix tokens are cached.
        """
        try:
            hits = []
            # 默认只查 0 号组；调用方按需传入实际组列表
            kv_cache_group_ids = kv_cache_group_ids or [0]
            # layerwise 查询有自己的层内语义，不走 coordinator 的跨组仲裁
            coordinator_hit = (
                None
                if use_layerwise
                else self._lookup_with_coordinator(
                    token_len,
                    block_hashes,
                    kv_cache_group_ids,
                    include_all_ranks=False,
                )
            )
            # coordinator 命中直接返回长度：其内部已做跨组交集
            if coordinator_hit is not None:
                return coordinator_hit.hit_length
            for group_id in kv_cache_group_ids:
                keys, starts, ends = self._build_lookup_keys(token_len, block_hashes, group_id)

                # 无 key（token 不足一个 block 或组不可缓存）视为 0 命中
                if not keys:
                    hits.append(0)
                    continue

                res = self.m_store.exists(keys)  # type: ignore[assignment]

                if use_layerwise:
                    # layerwise 的 key 按层展开，需逐块确认所有层都存在
                    res = self.check_all_layers_exists(
                        res,
                        getattr(self, "layerwise_key_layers", 0) or self.num_layers,
                    )
                if group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]:
                    # align 组允许中间出现未缓存的空块：从后往前找第一个对齐的已存边界
                    hit_end = 0
                    for index in range(len(ends) - 1, -1, -1):
                        if (
                            res[index] == 1  # type: ignore[index]
                            and ends[index] % self.cache_transfer_granularity == 0
                        ):
                            hit_end = ends[index]
                            break
                else:
                    # 普通组要求连续命中：遇到首个缺失块就停在它之前的对齐边界
                    hit_end = ends[-1]
                    for index, value in enumerate(res):  # type: ignore[arg-type]
                        if value != 1:
                            hit_end = 0
                            for hit_index in range(index, 0, -1):
                                if starts[hit_index] % self.cache_transfer_granularity == 0:
                                    hit_end = starts[hit_index]
                                    break
                            break
                hits.append(hit_end)
        except Exception as e:
            logger.error(
                "Remote connection failed in get_common_prefix_length. type=%s, error=%s. "
                "Check network and remote store.",
                type(e).__name__,
                e,
            )
            return 0
        # 任一组命中更短，整体只能取最小值（所有组都必须能覆盖该前缀）
        return min(hits) if hits else 0

    def _get_group_num_kv_heads(self, group_id: int) -> int:
        # MLA/稀疏/align 态都只有一个逻辑 head 分片
        if self.use_mla or self.use_sparse:
            return 1
        if group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]:
            return 1
        return self.num_kv_head

    def get_group_tp_size(self, kv_cache_group_id: int):
        # KVPP 下每个 (pcp,tp) rank 都是独立 owner，key 不共享
        if self.use_kvpp:
            return self.tp_size * self.pcp_size
        # TP mismatch 时按对端有效 TP 展开 key，而非本地 TP
        if self.tp_mismatch:
            return self.effective_tp_size
        # sharded Mamba 的 state 不做 TP 复制，每个 TP×PCP rank 各存一份
        if kv_cache_group_id in self.sharded_mamba_group_ids:
            return self.tp_size * self.pcp_size
        # align 态 Mamba 所有 TP rank 都要保存同一份状态
        if self.group_uses_align_state[kv_cache_group_id]:
            return self.tp_size
        # 其余情况 head 数不足 TP 时，多出的 rank 复制同一份 head，共享 key
        return min(self.tp_size, self._get_group_num_kv_heads(kv_cache_group_id))

    @property
    def group_tp_replication_factors(self) -> tuple[int, ...]:
        """Per-group count of aggregated workers that do not report one block.

        The output aggregator counts every PP, TP and PCP worker. A logical
        block is complete when ``reports * factor >= num_workers``. PP stages
        store different layers of the same block, so they stay in the report
        count. ``put_step`` replicas and PCP ranks own different blocks, so
        they multiply the factor. DCP, align-state, KVPP and sharded Mamba
        keep the TP ranks that must all finish on the same blocks.
        """
        # 每个 group 一个系数：多少聚合 worker 共享同一份 block 报告
        num_groups = max(1, self.num_kv_cache_groups)
        return tuple(self._group_tp_replication_factor(group_id) for group_id in range(num_groups))

    def _group_tp_replication_factor(self, group_id: int) -> int:
        pcp_size = max(1, self.pcp_size)
        # KVPP/sharded Mamba 每个 worker 报告不同块，系数 1 即可
        if self.use_kvpp or group_id in self.sharded_mamba_group_ids:
            return 1
        align_state = group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]
        # DCP/align 态下 TP rank 共享同一批块，只有 PCP rank 各自独立
        if self.dcp_size > 1 or align_state:
            return pcp_size
        # put_step 个 head 复制组 × PCP 分片：一个 block 的报告数要乘上这个系数
        return max(1, self.put_step) * pcp_size

    @staticmethod
    def _replace_key_field(key: str, field: str, value: int) -> str:
        marker = f"@{field}:"
        start = key.find(marker)
        # key 里没有该字段（或格式不同）时原样返回，调用方可安全传入
        if start < 0:
            return key
        value_start = start + len(marker)
        value_end = key.find("@", value_start)
        # 值延伸到下一个 @ 为止；末尾字段没有下一个 @ 时取到字符串结尾
        if value_end < 0:
            value_end = len(key)
        return f"{key[:value_start]}{value}{key[value_end:]}"

    def _expand_lookup_keys_by_rank(self, keys: list[str], group_id: int) -> list[str]:
        # PCP replicas share keys; expand only the physical KV partitions.
        # PCP 副本共享 key：只展开物理 KV 分片（PP/DCP/head），不展开 PCP
        expanded: list[str] = []
        num_head_or_tp_ranks = self.get_group_tp_size(group_id)
        # Keep each rank shard's block/layer keys contiguous to match
        # lookup_scheduler()'s [rank_shard][block] result slicing.
        # rank 外层、block 内层：lookup_scheduler 按 [rank_shard][block] 切片结果
        pp_ranks = self._group_pp_ranks[group_id] if self._group_pp_ranks is not None else range(self.pp_size)
        for pp_rank in pp_ranks:
            # 按 PP owner 展开：只有持有该组的 stage 才会写这些 key
            for dcp_rank in range(self.dcp_size):
                for head_or_tp_rank in range(num_head_or_tp_ranks):
                    for key in keys:
                        # 逐 DCP/head 变体替换 key 字段，得到该块在所有分片上的完整 key 集
                        rank_key = self._replace_key_field(key, "dcp", dcp_rank)
                        rank_key = self._replace_key_field(rank_key, "head_or_tp_rank", head_or_tp_rank)
                        expanded.append(self._replace_key_field(rank_key, "pp_rank", pp_rank))
        return expanded

    def _expand_lookup_key_variants(self, key: str, group_id: int, include_all_ranks: bool) -> list[str]:
        # 非 scheduler 场景（本地 worker）只需查自己的 key
        if not include_all_ranks:
            return [key]
        return self._expand_lookup_keys_by_rank([key], group_id)

    def _iter_present_lookup_candidates(self, keys: list[str], variant_counts: list[int]) -> Iterator[int]:
        """Yield a candidate's index when all of its rank keys exist."""
        if not keys:
            return
        # 一次性批量 exists，避免逐候选往返
        values = self.m_store.exists(keys)
        # 返回数量不符说明后端响应不完整，继续下去会把缺块误判为命中
        if values is None or len(values) != len(keys):
            raise ValueError("Incomplete Store existence response")
        offset = 0
        for index, count in enumerate(variant_counts):
            end = offset + count
            # 一个候选的所有 rank key 都存在才算命中，部分存在等于不可用
            if count and all(value == 1 for value in values[offset:end]):
                yield index
            # 按 variant_counts 滑窗前进，与 keys 的构造顺序保持一致
            offset = end

    def _tail_key_boundaries(
        self,
        coordinator: AscendStoreCoordinator,
        hashes: Sequence[BlockHash],
        hit: int,
        pool: ExternalCachedBlockPool,
    ) -> tuple[TailKeyBoundary, ...]:
        """Find the stored key for each group's last recoverable physical page."""
        boundaries = []
        # 命中长度可能落在页中间；从命中处最后一个完整 hash 开始向后找页内已存 key
        hit_index = hit // self.hash_block_size - 1
        for group in coordinator.cacheable_group_ids:
            # 每个组的有效块大小不同，页边界需要按组计算
            page = coordinator.group_effective_block_sizes[group]
            # A later key in this page can contain all Attention bytes
            # needed at hit. Mamba managers require an exact state key.
            # 页末端换算成 hash 下标，并截断到实际已有的 hash 数
            page_end = min(((hit - 1) // page + 1) * page // self.hash_block_size, len(hashes))
            for index in range(hit_index, page_end):
                # 页内任一已存 key 都能定位该页的值；找到即记录其命名边界
                if pool.contains(group, hashes[index]):
                    boundaries.append(TailKeyBoundary(group, (index + 1) * self.hash_block_size))
                    break
            else:
                # 一个都找不到说明池状态与命中不一致，必须报错暴露
                raise ValueError(f"No recoverable tail value for group {group} at {hit}")
        return tuple(boundaries)

    def _lookup_with_coordinator(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        kv_cache_group_ids: list[int],
        include_all_ranks: bool,
        hbm_hit_tokens: int = 0,
    ) -> StoreLookupResult | None:
        # 无 coordinator（非混合）或只查部分组时退回逐组查询
        if self.cache_coordinator is None:
            return None
        if sorted(kv_cache_group_ids) != list(range(self.num_kv_cache_groups)):
            return None
        coordinator = self.cache_coordinator
        if coordinator.enable_partial_hash_hits:
            # Query hash keys, then let Core's cache managers arbitrate a joint
            # recoverable boundary. IO later restores the containing pages.
            # 部分命中模式：先查 hash 级 key，再交给 manager 仲裁联合可恢复边界
            keys, candidates, variant_counts = [], [], []
            # 只查完整 hash 对应的 token 范围，尾部不足一个 hash 不参与
            hashes = block_hashes[: token_len // self.hash_block_size]
            for group in coordinator.cacheable_group_ids:
                prefix = self.token_database._get_key_prefix(group)
                for value in hashes:
                    # 每个组有独立 key 前缀；候选按 (组, hash 字节) 记录，避免跨组混淆
                    variants = self._expand_lookup_key_variants(
                        prefix + block_hash_to_str(value),
                        group,
                        include_all_ranks,
                    )
                    keys.extend(variants)
                    candidates.append((group, block_hash_to_bytes(value)))
                    variant_counts.append(len(variants))
            if not keys:
                return StoreLookupResult(0)
            # present 是“该 hash 在远端存在”的集合，供 pool 与 manager 共用
            present = {candidates[index] for index in self._iter_present_lookup_candidates(keys, variant_counts)}
            pool = ExternalCachedBlockPool(self.hash_block_size, present)
            # manager 用 HBM 已算前缀 + present 集合求联合可达的命中长度
            hit = coordinator.find_partial_hit_tokens(hashes, token_len, pool, hbm_hit_tokens=hbm_hit_tokens)
            # 命中不超过 HBM 已算前缀时，无需回传 tail key
            if hit <= hbm_hit_tokens:
                return StoreLookupResult(hit)
            # 否则定位每组最后可恢复页的 key，供加载按页恢复
            return StoreLookupResult(hit, self._tail_key_boundaries(coordinator, hashes, hit, pool))

        def query_group_hits(
            group_id: int,
            _group_block_hashes: Sequence[BlockHash | str],
            lookup_mask: Sequence[bool] | None,
        ) -> list[BlockHash | str]:
            group_block_size = coordinator.group_effective_block_sizes[group_id]
            # 从 HBM 命中处按组 block 粒度向下对齐，之前的块无需重复查询
            lookup_start = hbm_hit_tokens // group_block_size * group_block_size

            keys: list[str] = []
            chunk_hashes: list[BlockHash | str] = []
            variant_counts: list[int] = []
            for _, _, key_string, chunk_hash in self.token_database.process_token_key_strings(
                token_len,
                block_hashes,
                mask_num=lookup_start,
                kv_cache_group_id=group_id,
                chunk_mask=lookup_mask,
            ):
                # 逐块展开 rank 变体；scheduler 侧需要确认每个分片都已写入
                variants = self._expand_lookup_key_variants(key_string, group_id, include_all_ranks)
                keys.extend(variants)
                chunk_hashes.append(chunk_hash)
                variant_counts.append(len(variants))

            # 只返回“所有 rank 变体都存在”的块 hash，交给 coordinator 做可达性合并
            present = [chunk_hashes[index] for index in self._iter_present_lookup_candidates(keys, variant_counts)]

            logger.debug(
                "KV pool coordinator lookup group=%d token_len=%d keys=%d exists_chunks=%d sample_keys=%s",
                group_id,
                token_len,
                len(keys),
                len(present),
                keys[:3],
            )
            return present

        # 交给 coordinator 用 manager 规则求各组可达的公共前缀（含 HBM 前缀叠加）
        hit = coordinator.find_reachable_hit_tokens(
            block_hashes,
            token_len,
            query_group_hits,
            log_context="KV pool coordinator lookup",
            hbm_hit_tokens=hbm_hit_tokens,
        )
        return StoreLookupResult(hit)

    # 【阅读提示】scheduler 查询入口（由 LookupKeyServer 调用）：
    # 有 coordinator 时先走可达性合并（含 HBM 已算前缀），否则逐 group
    # 按 rank 展开 key 做 exists，再取所有 group 命中的最大公共位置。
    # 返回值带上 tail_key_boundaries，供后续加载定位组内最后可恢复页。
    def lookup_scheduler(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        kv_cache_group_ids: list[int] | None = None,
        use_layerwise: bool = False,
        hbm_hit_tokens: int = 0,
    ) -> StoreLookupResult:
        """
        Checks the existence of KV cache of the tokens from the cache engine.
        :param tokens: the input tokens, with shape [seq_len]
        :return: Recoverable prefix length and per-group tail-key boundaries.
        """
        try:
            hits: list[list[int]] = []
            # max_hit_position 是所有组共同的上界，逐组收缩
            max_hit_position = self.max_model_len
            kv_cache_group_ids = kv_cache_group_ids or [0]
            # 有 coordinator 时优先联合查询，结果自带 tail 边界
            coordinator_hit = (
                None
                if use_layerwise
                else self._lookup_with_coordinator(
                    token_len,
                    block_hashes,
                    kv_cache_group_ids,
                    include_all_ranks=True,
                    hbm_hit_tokens=hbm_hit_tokens,
                )
            )
            if coordinator_hit is not None:
                return coordinator_hit
            for group_id in kv_cache_group_ids:
                keys, starts, ends = self._build_lookup_keys(token_len, block_hashes, group_id)

                # key 为空说明不足一个块，直接 0 命中
                if not keys:
                    return StoreLookupResult(0)

                # scheduler 侧必须展开全部 rank：本地没有 KV 张量，无法只查自己
                multi_tp_keys = self._expand_lookup_keys_by_rank(keys, group_id)
                num_ranks = len(multi_tp_keys) // len(keys)
                res = self.m_store.exists(multi_tp_keys)  # type: ignore[assignment]
                num_block = len(keys)
                if use_layerwise:
                    # layerwise 时 key 按层展开，先按块折叠成“全员存在”
                    res = self.check_all_layers_exists(
                        res,
                        getattr(self, "layerwise_key_layers", 0) or self.num_layers,
                    )
                    # 折叠后每块的 key 数下降，块数需要重新计算
                    num_block = len(keys) // (getattr(self, "layerwise_key_layers", 0) or self.num_layers)
                # 切分成 per-rank 的行，后续按列（块）判断所有 rank 是否齐全
                multi_tp_values = [
                    res[i * num_block : (i + 1) * num_block]  # type: ignore[index]
                    for i in range(num_ranks)
                ]
                logger.debug(
                    "KV pool lookup request token_len=%d group=%d keys=%d multi_tp_keys=%d "
                    "exists_count=%d/%d exists_sample=%s sample_keys=%s",
                    token_len,
                    group_id,
                    len(keys),
                    len(multi_tp_keys),
                    sum(1 for value in res if value == 1),  # type: ignore[union-attr]
                    len(res),
                    list(res[: min(12, len(res))]),  # type: ignore[index]
                    multi_tp_keys[:3],
                )
                if group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]:
                    # align 组允许空块空洞，取所有对齐命中位置里的最后一个
                    group_hits = self.find_all_discontinuous_hit_positions(
                        multi_tp_values, ends, num_block, max_hit_position, self.cache_transfer_granularity
                    )
                else:
                    # 普通组要求连续，遇到首个缺失块即停止
                    group_hits = self.find_all_continuous_hit_positions(
                        multi_tp_values, ends, num_block, max_hit_position, self.cache_transfer_granularity
                    )
                # 组内无任何可命中位置，整体直接失败（不能跨组补齐）
                if not group_hits:
                    return StoreLookupResult(0)
                # 用当前组的上界收缩全局上界，后续组只需算到该位置
                max_hit_position = min(max_hit_position, group_hits[-1])
                hits.append(group_hits)
                logger.debug(
                    "KV pool scheduler lookup group=%d keys=%d hit=%d token_len=%d",
                    group_id,
                    len(keys),
                    max_hit_position,
                    token_len,
                )
        except Exception as e:
            logger.error(
                "Remote connection failed in lookup. type=%s, error=%s. Check network and remote store.",
                type(e).__name__,
                e,
            )
            return StoreLookupResult(0)
        # 最终取各组命中位置的交集最大值：必须每组都能覆盖该前缀
        final_hits = self._max_intersection_hit_position(hits)
        logger.debug(
            "KV pool scheduler lookup final token_len=%d groups=%s hit=%d",
            token_len,
            kv_cache_group_ids,
            final_hits,
        )
        return StoreLookupResult(final_hits)

    @staticmethod
    def _max_intersection_hit_position(hits: list[list[int]]) -> int:
        """
        For all attention groups, treat the position of the maximum common hit as the final hit position
        """
        # 没有任何组的结果时命中 0
        if not hits:
            return 0
        # 交集：只有所有组都出现过的位置才可加载
        common_elements = set(hits[0]).intersection(*hits[1:])
        # 交集为空说明没有所有组都可达的前缀
        if not common_elements:
            return 0
        return max(common_elements)

    def check_all_layers_exists(self, res: list[int], num_layers: int) -> list[int]:
        total_chunks = len(res) // num_layers
        result = []

        for chunk_idx in range(total_chunks):
            # 每 num_layers 个 key 属于同一块，全部存在才算该块可加载
            start = chunk_idx * num_layers
            end = start + num_layers
            chunk = res[start:end]
            result.append(1 if all(x == 1 for x in chunk) else 0)

        return result

    @staticmethod
    def find_all_discontinuous_hit_positions(
        arr, ends, num_blocks: int, max_hit_position: int, cache_transfer_granularity: int
    ) -> list[int]:
        """
        For mamba attn, there will be some uncached null blocks, we just collect all hit positions,
        and use the last position as final hit position
        """
        hits: list[int] = []
        for i in range(num_blocks):
            # 超过其他组已确定的上界后无需继续（不可能成为最终命中）
            if ends[i] > max_hit_position:
                break
            # 所有 rank 都存在的块才贡献一个候选位置
            if all(row[i] == 1 for row in arr):
                # 对齐检查：非粒度整数倍的位置不能作为加载边界
                if ends[i] % cache_transfer_granularity == 0:
                    hits.append(ends[i])
        return hits

    @staticmethod
    def find_all_continuous_hit_positions(
        arr, ends, num_blocks: int, max_hit_position: int, cache_transfer_granularity: int
    ) -> list[int]:
        hits: list[int] = []
        for i in range(num_blocks):
            if ends[i] > max_hit_position:
                break
            if all(row[i] == 1 for row in arr):
                if ends[i] % cache_transfer_granularity == 0:
                    hits.append(ends[i])
            else:
                # 首个缺失块即终止：后续块无法保证前缀连续
                break
        return hits

    def get_kv_events(self) -> list[BlockStored]:
        # 只有开启事件且有发送线程时才收集；取走即清空由线程负责
        if self.enable_kv_events and self.kv_send_thread is not None:
            # collect store kv events form sending thread
            events = self.kv_send_thread.get_kv_events()
            return events
        return []

    def build_connector_worker_meta(self) -> AscendStoreKVConnectorWorkerMetadata | None:
        # 只有整块发送线程会产生“完成事件”元数据；空则返回 None 不占带宽
        if isinstance(self.kv_send_thread, KVCacheStoreSendingThread):
            if ce := self.kv_send_thread.get_completed_events():
                return AscendStoreKVConnectorWorkerMetadata(ce)
        return None


# 【阅读提示】整块模式 worker：初始化物理层到 group 层的映射，
# 按 can_put / load_async 启动发送与接收线程，start_load_kv 同步或异步加载，
# wait_for_save 用 npu Event 保证写完再让发送线程读取。
class KVPoolWorker(BaseKVPoolWorker):
    """Blockwise worker: cache layout, transfer threads, and TP shard I/O."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig | None = None,
    ) -> None:
        super().__init__(vllm_config, use_layerwise, kv_cache_config)
        # 基类完成配置/metadata/后端后，子类再建立物理层到 group 层的映射
        self._init_cache_layout()

    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]) -> bool:
        # 整块模式没有 HiSparse 外部 slot 释放回调，返回 False 表示不支持
        return False

    def _init_cache_layout(self) -> None:
        # 无 config（单测）时没有层信息，保持基类默认映射
        if self.kv_cache_config is None:
            return
        # 收集所有组的物理层号并排序去重：PP 下全局层号可能不连续
        physical_layers = {
            self._extract_physical_layer_index(layer_name)
            for group in self.kv_cache_config.kv_cache_groups
            for layer_name in group.layer_names
        }
        # 建“全局层号 -> 本 stage 连续局部下标”的映射，本地张量表按局部下标索引
        self._global_to_local_layer = {
            global_layer: local_layer for local_layer, global_layer in enumerate(sorted(physical_layers))
        }
        # 本地层数取两者较大值，兼容含 MTP 草稿层、model_config 未计入的情况
        self.num_layers = max(self.num_layers, len(physical_layers))
        if self.num_kv_cache_groups > 1:
            for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups):
                # HiSparse indexer 等私有组不参与 KV 前缀，跳过
                if group_id not in self.cacheable_group_ids:
                    continue
                # 组内层号按局部层号排序，得到该层在组内的固定顺序
                local_layers = sorted(
                    {
                        self._global_to_local_layer[self._extract_physical_layer_index(name)]
                        for name in group.layer_names
                    }
                )
                for layer_index, local_layer in enumerate(local_layers):
                    # 记录物理层在哪些 (group, group 内层号) 中出现，供 KVPP/混合布局反查
                    self.physical_layer_to_group_layers.setdefault(local_layer, []).append((group_id, layer_index))

    # 【阅读提示】启动线程：can_put 时创建 KVCacheStoreSendingThread，
    # load_async 时创建 KVCacheStoreRecvingThread；启动后等待 ready_event，
    # 任一线程初始化失败都会先停掉另一个再抛出。
    def _start_kv_transfer_threads(self) -> None:
        # 幂等：注册重复调用时不能重复起线程
        if self._transfer_threads_started:
            return
        # HiSparse host mirror 组的数据在 host 内存，线程需要知道用哪套地址
        host_memory_group_ids: frozenset[int] = (
            self._transfer_layout.host_memory_group_ids if self._transfer_layout is not None else frozenset()
        )

        if self.can_put:
            # 只有能写池的角色才需要发送线程
            self.kv_send_thread = KVCacheStoreSendingThread(
                self.m_store,
                self.token_database,
                self.grouped_block_size,
                self.tp_rank,
                # KVPP owners hold different layers, not PCP replicas.
                # KVPP owner 持有不同层而非 PCP 副本，因此关闭 PCP 分片（rank=0,size=1）
                0 if self.use_kvpp else self.pcp_rank,
                1 if self.use_kvpp else self.pcp_size,
                self.dcp_size,
                # put_step 告诉线程哪些 TP rank 共享同一 head/key
                self.put_step,
                self.kv_role,
                group_uses_align_state=self.group_uses_align_state,
                enable_kv_event=self.enable_kv_events,
                # TP mismatch 时把 worker 传给线程，由它回调 strided 地址构造
                worker=self if self.tp_mismatch else None,
                # sharded Mamba 组需要按 TP×PCP 全量保存
                sharded_mamba_group_ids=self.sharded_mamba_group_ids,
                host_memory_group_ids=host_memory_group_ids,
            )
        if self.load_async:
            # 只有异步加载才需要接收线程；同步路径在 step 内直接 get
            self.kv_recv_thread = KVCacheStoreRecvingThread(
                self.m_store,
                self.token_database,
                self.grouped_block_size,
                # HiSparse 的 key 以 kvpp_rank 标识 owner，接收线程的 rank 必须一致
                self.kvpp_rank if has_hisparse_cache_layout(self.kv_cache_config) else self.tp_rank,
                self.dcp_size,
                # 接收线程直接更新 worker 的坏块集合，避免再加一层转发
                invalid_block_ids=self._invalid_block_ids,
                invalid_block_ids_lock=self._invalid_block_ids_lock,
                worker=self if self.tp_mismatch else None,
                record_operation=self._record_kv_connector_operation,
                host_memory_group_ids=host_memory_group_ids,
            )
        try:
            for thread in (self.kv_send_thread, self.kv_recv_thread):
                if thread is not None:
                    # 逐个启动并等 ready：线程初始化失败必须在这里暴露，不能带病运行
                    thread.start()
                    thread.ready_event.wait()
                    thread.raise_if_failed()
        except BaseException:
            # 任一线程启动失败：先停掉已启动的线程再抛出，避免泄漏线程持有后端注册
            self._stop_transfer_threads()
            raise
        self._transfer_threads_started = True

    # 【阅读提示】加载入口：逐请求检查 LoadSpec.can_load，
    #   load_async：投递 ReqMeta 给接收线程后立即返回；
    #   tp_mismatch：走 _load_kv_tp_mismatch 的 strided 读取；
    #   普通路径：逐 group 生成 key/addr/size，按 tp_rank 旋转后 m_store.get，
    #     失败则记录 invalid block 或 failed request。
    def start_load_kv(self, metadata: AscendConnectorMetadata):
        # 重置 layerwise 层游标；整块模式不使用该字段
        self.current_layer = 0
        logger.debug("KV pool worker start_load_kv requests=%d", len(metadata.requests))
        # 没有请求的 step 直接返回
        if len(metadata.requests) == 0:
            return
        for request in metadata.requests:
            load_spec = request.load_spec
            # 调度器判定不可加载（如命中的块正在被写/已失效）时跳过
            if load_spec is None or not load_spec.can_load:  # load =0
                logger.debug(
                    "KV pool worker skip get req=%s reason=%s",
                    request.req_id,
                    "no_load_spec" if load_spec is None else f"can_load={load_spec.can_load}",
                )
                continue
            # 把“空块需跳过”的组标记传给接收线程/键生成逻辑
            request.skip_null_blocks_by_group = self.group_uses_align_state
            # 未指定组时默认 0 号组
            requested_group_ids = request.kv_cache_group_ids or [0]
            token_len = request.token_len_chunk
            if (load_spec.kvpool_cached_tokens % self.cache_transfer_granularity != 0) and (
                load_spec.kvpool_cached_tokens == token_len - 1
            ):
                # 命中长度非粒度整数倍且正好差 1 个 token 时补 1，避免尾部块被截断
                token_len = load_spec.kvpool_cached_tokens + 1
            else:
                # 其余情况按命中长度原样加载（不越过已确认的前缀）
                token_len = load_spec.kvpool_cached_tokens
            # 写回 load_spec：接收线程异步执行时从这里取最终长度
            load_spec.token_len = token_len
            logger.debug(
                "KV pool worker prepare get req=%s token_len_chunk=%d get_token_len=%d "
                "vllm_cached=%d kvpool_cached=%d groups=%s load_async=%s",
                request.req_id,
                request.token_len_chunk,
                token_len,
                load_spec.vllm_cached_tokens,
                load_spec.kvpool_cached_tokens,
                requested_group_ids,
                self.load_async,
            )
            if self.load_async:
                # 异步模式投递后立即返回，加载与后续计算在接收线程并行
                self.kv_recv_thread.add_request(  # type: ignore[union-attr]
                    request,
                )
                continue

            if self.tp_mismatch:
                # TP mismatch is restricted to non-hybrid, single-group KV.
                # TP mismatch 只支持单个 dense KV 组，直接走 strided 读取
                group_block_size = self.grouped_block_size[0]
                # 已算前缀对齐到组 block 起点，重复部分不再从池里读
                mask_num = load_spec.vllm_cached_tokens // group_block_size * group_block_size
                loaded = self._load_kv_tp_mismatch(
                    request.block_hashes,
                    request.block_ids_by_group[0],
                    token_len,
                    mask_num,
                )
                # 返回 False 表示整条请求不可用（如 memcache 严格模式），登记失败
                if loaded is False:
                    self._record_failed_request(request)
                continue

            # 只保留本地真正注册过的组（KVPP/hybrid 下其他组可能不在本 rank）
            load_group_ids = self.token_database.project_group_ids(requested_group_ids)
            addr_list = []
            size_list = []
            key_list = []
            block_id_list: list[int] = []
            # 可达性掩码：保存端未写入的块即使存在也不应加载
            load_masks = self.token_database.load_mask(request.block_hashes, token_len)
            # 部分命中时按 tail 边界加载“包含该 hash 的整页”
            tail_boundaries = dict(load_spec.tail_key_boundaries)
            for group_id in load_group_ids:
                # 组号超出本地块表说明该组在本 rank 无分片，跳过
                if group_id >= len(request.block_ids_by_group):
                    continue
                block_ids = request.block_ids_by_group[group_id]
                group_block_size = self.grouped_block_size[group_id]
                # 池命中已覆盖的块从组 block 起点开始，避免重复读
                mask_num = load_spec.vllm_cached_tokens // group_block_size * group_block_size
                # align 组用 block 0 表示空块，生成地址时必须跳过
                skip_null = group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]

                def chunk_filter(start: int, group_id=group_id, load_masks=load_masks) -> bool:
                    # chunk_filter 与掩码一致：不可达块不产生 key
                    return self.token_database.mask_allows_chunk(load_masks, group_id, start)

                for (
                    start,
                    end,
                    key,
                    _block_hash,
                    block_id,
                ) in self.token_database.process_token_key_strings_with_block_ids(
                    token_len,
                    request.block_hashes,
                    block_ids,
                    mask_num,
                    kv_cache_group_id=group_id,
                    skip_null_blocks=skip_null,
                    chunk_filter=chunk_filter,
                    tail_key_boundary=tail_boundaries.get(group_id),
                ):
                    # prepare_value 返回的是 entry 列表：一层可能有多分量/多 segment
                    addr, size, block_id = self.token_database.prepare_value(
                        start,
                        end,
                        block_ids,
                        kv_cache_group_id=group_id,
                        block_id=block_id,
                    )
                    # 四个列表保持同序，失败时才能把返回码映射回块号
                    key_list.append(key)
                    addr_list.append(addr)
                    size_list.append(size)
                    block_id_list.append(block_id)
            # 没有任何 key 说明没有可加载块，跳过后端调用
            if not key_list:
                continue
            # 按 TP rank 轮转起点，错开各 rank 的首个 key，减少后端热点竞争
            key_list_c = _circular_shift(key_list, self.tp_rank % len(key_list))
            # 旋转必须四个列表同步，否则 key 与地址会错位
            addr_list_c = _circular_shift(addr_list, self.tp_rank % len(addr_list))
            size_list_c = _circular_shift(size_list, self.tp_rank % len(size_list))
            block_id_list_c = _circular_shift(block_id_list, self.tp_rank % len(block_id_list))
            logger.debug(
                "KV pool worker calls backend get request=%s token_len=%d groups=%s keys=%d sample_keys=%s",
                request.req_id,
                token_len,
                load_group_ids,
                len(key_list_c),
                key_list_c[:3],
            )
            load_get_start = time.perf_counter()
            # producer 同步加载前要等零化 kernel 完成，否则 GET 会被后续写覆盖
            self._wait_for_block_zeroing_before_get()
            # 后端 get 返回逐 key 的返回码（0 成功）
            ret = self.m_store.get(key_list_c, addr_list_c, size_list_c)
            # 记录耗时与 key 数，便于定位后端慢请求
            self._record_kv_connector_operation(
                "load_get",
                time.perf_counter() - load_get_start,
                len(key_list_c),
            )
            # memcache / 部分命中要求整批成功：缺一个 key 就意味着页不完整
            if (self.backend_name == "memcache" or self.enable_partial_hash_hits) and (
                ret is None or len(ret) != len(key_list_c) or any(r != 0 for r in ret)
            ):
                self._record_failed_request(request)
                continue
            if ret is not None and any(r != 0 for r in ret):
                # 其他后端允许部分失败：把失败返回码映射回具体块号
                missing_block_ids = record_failed_blocks(
                    block_id_list_c,
                    ret,
                )
                # 单组请求的块号就是调度器块号，可以直接回传失效
                if len(request.block_ids_by_group) == 1:
                    self._record_invalid_blocks_ids(missing_block_ids)
                elif missing_block_ids:
                    # 混合请求的块号来自不同组的编号空间，回传会误伤，只记录错误
                    logger.error(
                        "KV load failed for hybrid request %s. "
                        "Skip invalid-block fallback to avoid scheduler crash. "
                        "failed_blocks=%s",
                        request.req_id,
                        missing_block_ids,
                    )
            elif ret is None:
                # ret 为 None 表示后端整体失败：所有 key 都视为缺失
                missing_block_ids = record_failed_blocks(
                    block_id_list_c,
                    [1] * len(block_id_list_c),
                )
                if len(request.block_ids_by_group) == 1:
                    self._record_invalid_blocks_ids(missing_block_ids)
                elif missing_block_ids:
                    logger.error(
                        "KV load failed for hybrid request %s. "
                        "Skip invalid-block fallback to avoid scheduler crash. "
                        "failed_blocks=%s",
                        request.req_id,
                        missing_block_ids,
                    )
            logger.debug(
                "KV pool worker backend get returned request=%s token_len=%d groups=%s keys=%d",
                request.req_id,
                token_len,
                load_group_ids,
                len(key_list_c),
            )

    # 【阅读提示】保存入口：先记录一个 npu Event，确保之前的 kernel 写完成；
    # 把 can_save 的请求批量入队并拿到 KVCacheStoreBatch 栅栏，
    # 保存为 _previous_save_batch，由下一 step 的 wait_for_previous_save 等待。
    # HiSparse host mirror 组需要额外等队列排空。
    def wait_for_save(self, connector_metadata: AscendConnectorMetadata) -> None:
        # 保存必须有发送线程（只有 can_put 才会创建）
        assert self.kv_send_thread is not None
        send_thread = self.kv_send_thread
        # 整块保存只接受整块发送线程，layerwise 线程的协议不同
        if not isinstance(send_thread, KVCacheStoreSendingThread):
            raise TypeError(
                f"Non-layerwise KV save requires KVCacheStoreSendingThread, but got {type(send_thread).__name__}"
            )
        # 只保存调度器允许保存的请求（加载失败/取消的 can_save=False）
        requests = [request for request in connector_metadata.requests if request.can_save]
        if requests:
            # 在入队前记录 event：发送线程据此等待本 step 所有写 KV 的 kernel 完成
            current_event = torch.npu.Event()
            current_event.record()
            for request in requests:
                # 把空块跳过策略与 event 附带在请求上，线程端不再回查 worker 状态
                request.skip_null_blocks_by_group = self.group_uses_align_state
                request.current_event = current_event
            # 入队请求 + 栅栏；返回的 batch.done 在本批全部处理完后置位
            self._previous_save_batch = send_thread.add_save_batch(requests)
            if send_thread.host_memory_group_ids:
                # HiSparse host mirror 的页不被 device block 引用保护，必须等本批排空
                # Device block references do not reserve HiSparse's host mirror pages.
                send_thread.request_queue.join()
        # 本 step 内先暴露线程致命错误，避免错误被拖到下一步
        send_thread.raise_if_failed()

    def drain_queued_saves(self, timeout: float = DRAIN_QUEUED_SAVES_TIMEOUT_S) -> None:
        """Wait until queued puts on this rank have left execute().

        Called once before peer disconnect. ``DRAIN_QUEUED_SAVES_POLL_INTERVAL_S``
        only rechecks the thread; ``timeout`` is the total deadline. A failed
        send thread that already acknowledged its queue is logged so sleep can
        still release memory. A dead thread that left items unacknowledged
        raises. A live thread still blocked in the SDK send at the deadline
        also raises, so disconnect is skipped and registrations stay intact.
        """
        send_thread = self.kv_send_thread
        # 非整块线程没有该队列，直接返回
        if not isinstance(send_thread, KVCacheStoreSendingThread):
            return
        queue = send_thread.request_queue
        deadline = time.monotonic() + timeout
        # 持条件变量等待，避免轮询错过 task_done 唤醒
        with queue.all_tasks_done:
            while queue.unfinished_tasks:
                # 每轮先检查线程是否已致命失败
                send_thread.raise_if_failed()
                # 线程已死但仍有未确认任务：数据已丢，退出循环后统一报错
                if not send_thread.is_alive():
                    break
                remaining = deadline - time.monotonic()
                # 超过总时限：SDK 发送卡住，保留注册并报错
                if remaining <= 0:
                    break
                # 最多等一个检查间隔，醒来重新评估线程状态与剩余时间
                queue.all_tasks_done.wait(timeout=min(DRAIN_QUEUED_SAVES_POLL_INTERVAL_S, remaining))
        if queue.unfinished_tasks:
            if send_thread.is_alive():
                # 线程存活但队列未清空：不能断开（注册还在被使用）
                raise RuntimeError(
                    f"{send_thread.name} still blocked with {queue.unfinished_tasks} unfinished saves "
                    f"after {timeout:g}s; leaving memory registrations intact"
                )
            # 线程已退出仍有未完成任务：任务永远不会完成，必须报错
            raise RuntimeError(f"{send_thread.name} exited with {queue.unfinished_tasks} unfinished saves")
        if send_thread._fatal_error is not None:
            # 全部确认但线程曾失败：只记录错误，仍允许后续释放内存
            logger.error(
                "KV send thread %s failed before disconnect: %s",
                send_thread.name,
                send_thread._fatal_error,
            )

    def _make_sub_key_str(self, base_key: str, effective_rank: int) -> str:
        """Rewrite ``@head_or_tp_rank:<local>`` in serialized ``base_key`` to ``<effective_rank>``.

        Under TP mismatch, both sides address the pool at the effective_tp_size
        namespace rather than the local TP rank.
        """
        # mismatch 双方都按 effective_tp 命名空间寻址，本地 rank 需换算
        return self._replace_key_field(base_key, "head_or_tp_rank", effective_rank)

    def _build_strided_addrs(self, block_id: int, token_count: int, sub_idx: int) -> tuple[list[int], list[int]]:
        """Build per-token (addr, size) pairs into local KV cache memory for one
        sub-key inside one block.

        KV cache layout: [num_block, block_size, num_kv_head_per_local_rank, head_dim].
        Heads of consecutive tokens are interleaved with token position, so a
        sub-slice of heads requires one transfer per token. Block stepping uses
        ``block_stride`` because the kernel may pad between blocks.
        """
        # 子 key 的 head 切片在整个 head 维中的字节偏移
        head_offset_bytes = sub_idx * self.sub_size_bytes
        addrs: list[int] = []
        sizes: list[int] = []
        # tp_mismatch is restricted to a single dense KV group -> group 0.
        # mismatch 只允许单个 dense KV 组，直接取 0 号组的地址表
        group_addrs = self.group_kv_caches_base_addr[0]
        group_block_len = self.group_block_len[0]
        group_block_stride = self.group_block_stride[0]
        # 一个逻辑块在本 rank 的所有 entry（层/分量）都有独立基址与 stride
        for base_addr, entry_block_len, entry_block_stride in zip(
            group_addrs, group_block_len, group_block_stride, strict=True
        ):
            # 每 token 字节数由该 entry 的块字节数除以 block size 得到
            entry_per_token_bytes = entry_block_len // self.block_size
            # 块基址按 block_stride 跳：kernel 可能在块间留 padding
            block_base = base_addr + block_id * entry_block_stride
            for t in range(token_count):
                # head 切片随 token 位置交错，无法一次连续读，只能逐 token 追加地址
                addrs.append(block_base + t * entry_per_token_bytes + head_offset_bytes)
                # 每次只搬一个 head 切片，长度为 sub_size_bytes
                sizes.append(self.sub_size_bytes)
        return addrs, sizes

    def _build_tp_mismatch_keys_and_addrs(
        self,
        block_hashes: list,
        block_ids: list[int],
        token_len: int,
        mask_num: int = 0,
        shard_rank: int | None = None,
        shard_size: int | None = None,
        save_start_token: int = 0,
    ) -> tuple[list[str], list[list[int]], list[list[int]], list[int]]:
        """Walk chunks x sub-keys; emit (keys, addrs, sizes, block_ids) for backend put/get.

        Each key represents one (chunk, sub_idx) pair. Its addrs/sizes cover all
        layer-entries x all tokens in the chunk, addressed at the head-slice
        owned by sub_idx within this rank's local cache.
        """
        all_keys: list[str] = []
        all_addrs: list[list[int]] = []
        all_sizes: list[list[int]] = []
        all_block_ids: list[int] = []
        # shard_rank/shard_size 用于 PCP：每个 PCP rank 只处理自己那份块
        for start, end, base_key, _block_hash, block_id in self.token_database.process_token_key_strings_with_block_ids(
            token_len,
            block_hashes,
            block_ids,
            mask_num=mask_num,
            shard_rank=shard_rank,
            shard_size=shard_size,
        ):
            # 已保存到 save_start_token 的块无需重复构造 key
            if end <= save_start_token:
                continue
            token_count = end - start
            for sub_idx in range(self.num_sub_keys):
                # effective_rank 是“对端有效 TP”下的全局 head 分片编号
                effective_rank = self.tp_rank * self.num_sub_keys + sub_idx
                # 子 key 的地址覆盖该 chunk 内所有 entry × 所有 token
                addrs, sizes = self._build_strided_addrs(block_id, token_count, sub_idx)
                all_keys.append(self._make_sub_key_str(base_key, effective_rank))
                all_addrs.append(addrs)
                all_sizes.append(sizes)
                # 同一块会出现在多个子 key 中，失败映射需要重复记录
                all_block_ids.append(block_id)
        return all_keys, all_addrs, all_sizes, all_block_ids

    def _wait_for_block_zeroing_before_get(self) -> None:
        # A native GET can race with block zeroing on the prefill compute stream.
        # The async receiver runs on a different thread with a different current stream.
        # 异步接收在独立线程/流上，流序不保证，因此只有同步 get 路径需要显式等待
        if not self.load_async and self.kv_role in ("kv_producer", "kv_both"):
            torch.npu.current_stream().synchronize()

    def _load_kv_tp_mismatch(
        self,
        block_hashes: list,
        block_ids: list[int],
        token_len: int,
        mask_num: int,
    ) -> bool | None:
        # 构造 key 与 per-key 地址列表；无 key 表示无需加载
        keys, addrs, sizes, key_block_ids = self._build_tp_mismatch_keys_and_addrs(
            block_hashes, block_ids, token_len, mask_num
        )
        if not keys:
            return None
        # 按 TP rank 轮转，错开各 rank 的首个 key
        offset = self.tp_rank % len(keys)
        keys_c = keys[offset:] + keys[:offset]
        addrs_c = addrs[offset:] + addrs[:offset]
        sizes_c = sizes[offset:] + sizes[:offset]
        block_ids_c = key_block_ids[offset:] + key_block_ids[:offset]
        logger.debug(
            "KV pool worker tp_mismatch get keys=%d sample_keys=%s",
            len(keys_c),
            keys_c[:3],
        )
        load_get_start = time.perf_counter()
        # producer 同步路径先等零化完成，避免读到被覆盖的数据
        self._wait_for_block_zeroing_before_get()
        ret = self.m_store.get(keys_c, addrs_c, sizes_c)
        self._record_kv_connector_operation(
            "load_get",
            time.perf_counter() - load_get_start,
            len(keys_c),
        )
        # memcache 严格模式：任一 key 失败即整条请求不可用
        if self.backend_name == "memcache" and (ret is None or len(ret) != len(keys_c) or any(r != 0 for r in ret)):
            return False
        if ret is not None and any(r != 0 for r in ret):
            # 其余后端把失败返回码映射回块号，交给调度器重试
            missing_block_ids = record_failed_blocks(block_ids_c, ret)
            with self._invalid_block_ids_lock:
                self._invalid_block_ids.update(missing_block_ids)
        elif ret is None:
            # ret 为 None：后端整体失败，全部块记为缺失
            missing_block_ids = record_failed_blocks(block_ids_c, [1] * len(block_ids_c))
            with self._invalid_block_ids_lock:
                self._invalid_block_ids.update(missing_block_ids)
        logger.debug(
            "KV pool worker tp_mismatch get returned keys=%d",
            len(keys_c),
        )
        return None

    def _store_kv_tp_mismatch(self, req_meta: ReqMeta) -> bool:
        send_thread = self.kv_send_thread
        # 没有发送线程无法保存；返回 False 让调用方标记失败
        if send_thread is None:
            logger.error("Cannot save TP-mismatch KV without a sending thread")
            return False
        assert isinstance(send_thread, KVCacheStoreSendingThread)
        req_id = req_meta.req_id
        # 请求可能已被抢占/清理，store job 失效时不再写入
        if not send_thread.is_live_store_job(req_meta):
            return False
        token_len = req_meta.token_len_chunk
        block_ids = req_meta.block_ids_by_group[0]
        # 保存水位：只补写上次失败后尚未落地的 token 段
        save_start_token = send_thread.get_saved_offset(req_id)
        keys, addrs, sizes, _ = self._build_tp_mismatch_keys_and_addrs(
            req_meta.block_hashes,
            block_ids,
            token_len,
            mask_num=0,
            # PCP 分片：每个 PCP rank 只保存属于自己的块
            shard_rank=self.pcp_rank,
            shard_size=self.pcp_size,
            save_start_token=save_start_token,
        )
        # 没有任何待写 key，视为成功（全部已存在或已被水位覆盖）
        if not keys:
            return True
        logical_key_count = len(keys)
        partitions = getattr(self.token_database, "partitions", None)
        if self.kv_role == "kv_consumer" and partitions is not None and len(partitions) > 1:
            # TP-mismatch keys still represent logical Decode blocks here.
            # Expand them before lookup so a partial Prefill-PP write retries
            # only the missing physical partition rather than treating rank 0
            # as proof that the whole block exists.
            # Prefill-PP 适配器把逻辑 Decode 块展开成逐 PP 分区的物理 key
            keys, addrs, sizes = send_thread._decode_adaptor_prefill_pp(
                keys,
                addrs,
                sizes,
            )
        # 展开后必须整除，否则无法把失败/成功映射回逻辑块
        if not keys or len(keys) % logical_key_count != 0:
            logger.error("Prefill-PP adaptor expanded %s TP keys to an invalid count %s", logical_key_count, len(keys))
            return False
        # 一个逻辑块展开后的物理 key 数（含子 head 分片）
        physical_keys_per_logical_key = len(keys) // logical_key_count
        physical_keys_per_block = self.num_sub_keys * physical_keys_per_logical_key
        # 查询已存在的 key，存在的不再重复写
        exists_states = send_thread.lookup(keys)
        # 返回数量不符说明后端响应异常，直接失败避免误判全缺失
        if len(exists_states) != len(keys):
            logger.error(
                "Invalid TP-mismatch lookup result count for request %s: expected=%d actual=%d",
                req_id,
                len(keys),
                len(exists_states),
            )
            return False
        missing_indices = [i for i, exists in enumerate(exists_states) if not exists]
        # 全部已存在：无需 put，直接成功
        if not missing_indices:
            return True
        missing_keys = [keys[i] for i in missing_indices]
        missing_addrs = [addrs[i] for i in missing_indices]
        missing_sizes = [sizes[i] for i in missing_indices]
        if req_meta.current_event is not None:
            # event 同步：确保本 step 写 KV 的 kernel 已完成，put 读到的才是最终数据
            req_meta.current_event.synchronize()
        logger.debug(
            "KV pool worker tp_mismatch put req=%s keys=%d sample_keys=%s",
            req_id,
            len(missing_keys),
            missing_keys[:3],
        )
        put_result = self.m_store.put(missing_keys, missing_addrs, missing_sizes)
        if isinstance(put_result, list):
            # put 返回 list 时逐 key 判断；数量不符视为整体失败
            if len(put_result) != len(missing_keys):
                logger.error(
                    "KV store backend returned %s results for %s TP-mismatch keys", len(put_result), len(missing_keys)
                )
                return False
            put_failed = not all(put_result)
        else:
            # 返回 bool 时整体成功/失败
            put_failed = put_result is False

        if self.enable_kv_events:
            successful_missing_indices = (
                {physical_idx for physical_idx, succeeded in zip(missing_indices, put_result, strict=True) if succeeded}
                if isinstance(put_result, list)
                else (set() if put_failed else set(missing_indices))
            )
            # 只有整块所有物理 key 都就绪时才发布 BlockStored 事件
            completed_block_indices = {
                block_idx
                for block_idx in {index // physical_keys_per_block for index in missing_indices}
                if all(
                    exists_states[index] or index in successful_missing_indices
                    for index in range(
                        block_idx * physical_keys_per_block,
                        min((block_idx + 1) * physical_keys_per_block, len(keys)),
                    )
                )
            }
            stored_events: list[BlockStored] = []
            group_hashes = get_block_hashes(
                req_meta.block_hashes,
                self.block_size,
                self.token_database.hash_block_size,
            )
            # Match the block selection and ordering used to build PUT keys.
            # PCP ranks own disjoint blocks, including when retrying a suffix.
            # 复用同一 chunk 迭代器，保证事件块选择与 key 完全对应
            store_chunks = self.token_database.process_token_key_strings_with_block_ids(
                token_len,
                req_meta.block_hashes,
                block_ids,
                mask_num=0,
                shard_rank=self.pcp_rank,
                shard_size=self.pcp_size,
            )
            for relative_idx, (start, end, _base_key, _hash, _block_id) in enumerate(
                chunk for chunk in store_chunks if chunk[1] > save_start_token
            ):
                # 只对本次确实完整的块发事件，失败块留给下次重试
                if relative_idx not in completed_block_indices:
                    continue
                block_idx = start // self.block_size
                # 块号超出 hash 列表说明尾部不完整，无法构造事件
                if block_idx >= len(group_hashes):
                    continue
                block_hash = maybe_convert_block_hash(group_hashes[block_idx])
                # 父 hash 用于前端链式匹配；0 号块没有父
                parent_hash = maybe_convert_block_hash(group_hashes[block_idx - 1]) if block_idx > 0 else None
                token_ids = send_thread.get_event_token_ids(req_meta, start, end)
                stored_events.append(
                    BlockStored(
                        block_hashes=[block_hash],
                        parent_block_hash=parent_hash,
                        token_ids=token_ids,
                        block_size=self.block_size,
                        lora_id=None,
                        medium="cpu",
                        lora_name=None,
                        group_idx=0,
                    )
                )
            if stored_events:
                # 事件写到发送线程，由 get_kv_events 统一取走
                send_thread.update_kv_event(stored_events)
        if put_failed:
            # 部分失败时标注 partial；只要有一个 key 失败就返回 False 让请求重试
            qualifier = "partially " if isinstance(put_result, list) else ""
            logger.error("KV store backend %sfailed to put TP-mismatch request %s", qualifier, req_id)
            return False
        return True

    def _build_lookup_keys(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        group_id: int,
    ) -> tuple[list[str], list[int], list[int]]:
        keys: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        # 逐 chunk 生成 key 与 token 区间；starts/ends 用于把命中位置换算成 token 数
        for start, end, key_string, _ in self.token_database.process_token_key_strings(
            token_len, block_hashes, kv_cache_group_id=group_id
        ):
            keys.append(key_string)
            starts.append(start)
            ends.append(end)
        return keys, starts, ends
