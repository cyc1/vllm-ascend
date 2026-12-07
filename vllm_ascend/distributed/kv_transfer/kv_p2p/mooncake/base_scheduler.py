# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Common scheduler-side logic for Mooncake KV transfer connectors."""

# =============================================================================
# 【源码阅读导读】Mooncake V2 调度器公共基类
#
# 文件职责：
#   提供 Pull/Push 共用的 scheduler 能力：
#   - MooncakeMetadataThread：聚合 worker handshake 元数据并提供 ROUTER 查询；
#   - MooncakeBaseConnectorScheduler：端口计算、角色校验、block 裁剪、
#     do_remote_prefill 的 token 计数等。
#
# 在整体链路中的位置：
#   worker 注册 KV 后，scheduler 通过 set_xfer_handshake_metadata 启动 metadata 线程；
#   D 侧 worker 在 start_load_kv 时通过 GET_META 拉取合并后的地址表。
#
# 阅读顺序 / 关键类：
#   1. MooncakeMetadataThread._merge_metadata_by_pp_rank：PP/PCP/TP 合并与校验；
#   2. MooncakeBaseConnectorScheduler.__init__：角色、端口、并行度；
#   3. _get_transfer_block_ids：只传 prompt 对应的 block；
#   4. _truncate_request_for_prefill：有状态模型保留最后一个 token；
#   5. get_num_new_matched_tokens：D 侧计算可复用 token 数。
#
# 关键概念：
#   - side_channel_port：scheduler 控制面端口，位于 worker handshake 端口段之后；
#   - transfer block ids：按 group block size / DCP / Mamba 裁剪后的 block 列表；
#   - need_truncate：压缩缓存 / Mamba / SlidingWindow 需要 D 重算最后一个 token。
#
# 注意：
#   - 端口公式必须与 base_worker 保持一致，否则 P/D 握手失败；
#   - metadata 合并会拒绝不完整的 PP/PCP/TP rank 或字段不一致。
# =============================================================================

# 标准库：线程基类与类型标注；Mapping 承载按 rank 键控的 worker 元数据表
import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

# 第三方/上游：msgspec 负责元数据的 msgpack 线格式；vLLM 提供连接器基类与 ZMQ 端口工具
import msgspec
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip, make_zmq_path
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.outputs import KVConnectorOutput
from zmq.constants import SocketOption, SocketType
from zmq.error import Again

# 本仓库：Ascend 配置、KV cache spec 兼容层、Mooncake 元数据结构与共享 ZMQ 上下文
from vllm_ascend.ascend_config import (
    get_ascend_config,
    init_ascend_config,
)
from vllm_ascend.core.kv_cache_compat import (
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_interface import is_circular_kv_cache_spec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakePCPTransferMetadata,
    MooncakePPTransferMetadata,
    MooncakeTPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import zmq_ctx
from vllm_ascend.distributed.kv_transfer.utils.utils import truncate_block_hashes_fallback
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


# 控制面指令字面量：用 bytes 直接比较首帧，省去对 GET_META 再做 msgpack 解码
GET_META_MSG = b"get_meta_msg"
# ROUTER 单次 send/recv 的等待上限（毫秒）；超时抛 Again 后回到循环检查 stop_event，保证线程可退出
_METADATA_TIMEOUT_MS = 1000


class MooncakeMetadataThread(threading.Thread):
    """Common scheduler metadata aggregation and ROUTER query service."""

    def __init__(
        self,
        host: str,
        port: int,
        engine_id: str,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
        tp_size: int,
        pp_size: int,
        pcp_size: int,
        dcp_size: int,
        use_kv_pp: bool,
        ready_event: threading.Event,
    ) -> None:
        # daemon=True：scheduler 进程退出时不被该线程阻塞；线程名便于在 py-spy/日志中定位
        super().__init__(daemon=True, name=type(self).__name__)
        # 复用同一个 Encoder：元数据只编码一次，之后每次 GET_META 直接回同一份字节
        encoder = msgspec.msgpack.Encoder()
        self.host = host
        self.port = port
        self.tp_size = tp_size
        self.pp_size = pp_size
        self.pcp_size = pcp_size
        self.dcp_size = dcp_size
        self.engine_id = engine_id
        self.use_kv_pp = use_kv_pp
        # KVPP 会把不同层分给不同 rank；DCP 又按 token 切同一层，两者叠加时层归属无法表达
        if self.use_kv_pp and self.dcp_size != 1:
            raise ValueError(f"Mooncake KVPP cannot be combined with DCP, got dcp_size={self.dcp_size}")
        # 构造期即完成合并与校验：配置错误在 scheduler 启动阶段暴露，而不是等 D 侧 GET_META 才发现
        metadata_by_pp_rank = self._merge_metadata_by_pp_rank(metadata)
        # 预编码为 bytes：该对象会被多个 D 侧并发拉取，避免每次请求重复序列化
        self.encoded_metadata = encoder.encode(
            MooncakeTransferMetadataGroups(
                engine_id=engine_id,
                scheduler_host=host,
                scheduler_port=port,
                pp_size=pp_size,
                pcp_size=pcp_size,
                dcp_size=dcp_size,
                tp_size=tp_size,
                use_kv_pp=self.use_kv_pp,
                metadata_by_pp_rank=metadata_by_pp_rank,
            )
        )
        logger.info(
            "Initialized Mooncake scheduler handshake metadata: engine_id=%s, "
            "worker_count=%d, pp_ranks=%s, tp_size=%d, pp_size=%d, "
            "pcp_size=%d, dcp_size=%d, use_kv_pp=%s",
            engine_id,
            len(metadata),
            sorted(metadata_by_pp_rank),
            tp_size,
            pp_size,
            pcp_size,
            dcp_size,
            self.use_kv_pp,
        )
        # ready_event 由调用方传入：ROUTER 真正 bind 成功后置位，上层据此确认端口可连
        self.ready_event = ready_event
        self.stop_event = threading.Event()
        # 线程内异常暂存在这里，供主线程在 join 后读取（线程本身不向外抛）
        self.error: Exception | None = None
        # 提前拼好 endpoint；若 port=0，run() 会用内核分配的端口覆盖
        self.address = make_zmq_path("tcp", host, port)

    # 【阅读提示】把每个 worker 的 MooncakeTransferMetadata 合并成 PP 级地址表。
    # 关键校验：PP/PCP/TP rank 必须完整；同一层的 group/stride/shape 必须一致；
    # KVPP 开启时允许不同 rank owner 不同层，因此按 layer_name 对齐而不是按位置。
    def _merge_metadata_by_pp_rank(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> dict[int, MooncakePPTransferMetadata]:
        """Merge worker metadata into one PP-wide layer table.

        LayerSplit may assign different layers to any PCP/TP worker. Per-layer
        fields are therefore aligned by layer name instead of requiring every
        worker to expose the same layer list. Worker-private address tables are
        padded to the PP-union layer order, while ``layer_indices`` records the
        entries physically owned by each PCP/TP worker.
        """
        # pp_rank -> pcp_rank -> tp_rank -> worker handshake metadata.
        workers_by_pp_rank: dict[int, dict[int, dict[int, MooncakeTransferMetadata]]] = {}
        # 逐项归一化 key：历史握手路径用过 1/2/3 元组三种键，这里统一展开为 (pp, pcp, tp)
        for metadata_key, rank_metadata in metadata.items():
            if isinstance(metadata_key, int):
                # 旧式键只有 tp_rank：等价于单 PP、单 PCP
                pp_rank, pcp_rank, tp_rank = 0, 0, metadata_key
            elif len(metadata_key) == 2:
                # (pp_rank, tp_rank)：未启用 PCP
                pp_rank, tp_rank = metadata_key
                pcp_rank = 0
            elif len(metadata_key) == 3:
                # (pp_rank, pcp_rank, tp_rank)：完整三维寻址
                pp_rank, pcp_rank, tp_rank = metadata_key
            else:
                raise ValueError(
                    "Mooncake handshake metadata key must be tp_rank, "
                    f"(pp_rank, tp_rank), or (pp_rank, pcp_rank, tp_rank), got {metadata_key!r}"
                )

            # 类型必须是单 worker 元数据；PCP/PP 聚合对象不应出现在这一层
            if not isinstance(rank_metadata, MooncakeTransferMetadata):
                raise ValueError(
                    "Mooncake scheduler expects MooncakeTransferMetadata, "
                    f"got {type(rank_metadata).__name__} for key {metadata_key!r}"
                )
            # 拒绝其他 engine 混入：地址表只能描述本 engine 内的 worker
            if rank_metadata.engine_id != self.engine_id:
                raise ValueError(
                    "Mooncake worker metadata engine ID mismatch: expected "
                    f"{self.engine_id!r}, got {rank_metadata.engine_id!r}"
                )

            # setdefault 逐层建表，避免每层都写 if-not-exists
            workers_by_tp_rank = workers_by_pp_rank.setdefault(pp_rank, {}).setdefault(pcp_rank, {})
            # 同一 (pp,pcp,tp) 只允许注册一次，否则地址表来源不确定
            if tp_rank in workers_by_tp_rank:
                raise ValueError(
                    f"Duplicate Mooncake metadata for PP rank {pp_rank}, PCP rank {pcp_rank}, TP rank {tp_rank}"
                )
            workers_by_tp_rank[tp_rank] = rank_metadata

        # PP 维必须完整覆盖 [0, pp_size)：D 侧按自己的 pp_rank 直查，缺一个就无法建连
        expected_pp_ranks = set(range(self.pp_size))
        if set(workers_by_pp_rank) != expected_pp_ranks:
            raise ValueError(
                "Mooncake worker metadata has incomplete PP ranks: expected "
                f"{sorted(expected_pp_ranks)}, got {sorted(workers_by_pp_rank)}"
            )

        # PCP/TP 维同样要求是完整集合，既不能缺也不能出现越界 rank
        expected_pcp_ranks = set(range(self.pcp_size))
        expected_tp_ranks = set(range(self.tp_size))
        merged: dict[int, MooncakePPTransferMetadata] = {}
        for pp_rank, workers_by_pcp_rank in sorted(workers_by_pp_rank.items()):
            # 先校验本 PP 下的 PCP 覆盖，再继续做字段一致性比对
            if set(workers_by_pcp_rank) != expected_pcp_ranks:
                raise ValueError(
                    "Mooncake worker metadata has incomplete PCP ranks for "
                    f"PP rank {pp_rank}: expected {sorted(expected_pcp_ranks)}, "
                    f"got {sorted(workers_by_pcp_rank)}"
                )
            for pcp_rank, workers_by_tp_rank in workers_by_pcp_rank.items():
                # 每个 PCP 副本内部也必须覆盖全部 TP rank
                if set(workers_by_tp_rank) != expected_tp_ranks:
                    raise ValueError(
                        "Mooncake worker metadata has incomplete TP ranks for "
                        f"PP rank {pp_rank}, PCP rank {pcp_rank}: "
                        f"expected {sorted(expected_tp_ranks)}, got {sorted(workers_by_tp_rank)}"
                    )

            # 取最小 PCP/TP rank 作为“基准 worker”，PP 共享字段以它为准
            reference_pcp_rank = min(workers_by_pcp_rank)
            reference_tp_rank = min(workers_by_pcp_rank[reference_pcp_rank])
            reference = workers_by_pcp_rank[reference_pcp_rank][reference_tp_rank]
            # 这些是 PP 内所有 PCP/TP 必须一致的全局量：不一致则无法共用同一套地址换算
            for pcp_rank, workers_by_tp_rank in workers_by_pcp_rank.items():
                for tp_rank, worker_metadata in workers_by_tp_rank.items():
                    mismatched_fields = [
                        field_name
                        for field_name in (
                            "block_size",
                            "num_blocks",
                            "cp_kv_cache_interleave_size",
                            "hisparse_host_layers",
                            "hisparse_shared_host",
                        )
                        if getattr(worker_metadata, field_name) != getattr(reference, field_name)
                    ]
                    if mismatched_fields:
                        raise ValueError(
                            "Mooncake worker metadata differs across PCP/TP ranks for "
                            f"PP rank {pp_rank}: PCP/TP {reference_pcp_rank}/{reference_tp_rank} and "
                            f"{pcp_rank}/{tp_rank} mismatch in {mismatched_fields}"
                        )

            # layer_name -> (first owning worker metadata, its local layer index).
            # The source supplies PP-shared fields after all duplicate owners
            # have been checked against the corresponding structural signature.
            # 记录“首次出现该层”的 worker 及其层内下标；后续遇到同名层只做签名比对
            layer_source_by_name: dict[str, tuple[MooncakeTransferMetadata, int]] = {}
            # layer_name -> (group index, block size, strides, lengths, shapes,
            #                block-size scales, indexer replication size).
            # 该签名是判定“同名 layer 在不同 rank 上等价”的唯一依据
            layer_signature_by_name: dict[str, tuple[object, ...]] = {}
            # 第一个 worker 的层集合，作为 KVPP 关闭时其他 worker 的期望集合
            reference_layer_names: set[str] | None = None
            # 按 PCP/TP 排序遍历，保证“首次出现者”的选择是确定性的（不随 dict 插入序漂移）
            for pcp_rank, workers_by_tp_rank in sorted(workers_by_pcp_rank.items()):
                for tp_rank, worker_metadata in sorted(workers_by_tp_rank.items()):
                    worker_layer_names = set(worker_metadata.layer_names)
                    # layer_names 不允许重复：重复会让层名->index 映射有歧义
                    if len(worker_layer_names) != len(worker_metadata.layer_names):
                        raise ValueError(
                            f"Mooncake worker metadata for PP rank {pp_rank}, PCP rank {pcp_rank}, "
                            f"TP rank {tp_rank} contains duplicate layers"
                        )
                    if reference_layer_names is None:
                        reference_layer_names = worker_layer_names
                    elif not self.use_kv_pp:
                        # KVPP 关闭时所有 worker 必须暴露同一组层；唯一例外是 hisparse
                        # 共享 host 缓冲：host 层只由 TP0 持有，其余 TP 需剔除这些层
                        expected = reference_layer_names
                        # hisparse_shared_host 且非 TP0：从期望集合中减去 host 层
                        if reference.hisparse_shared_host and tp_rank != 0:
                            expected = expected.difference(reference.hisparse_host_layers)
                        if worker_layer_names != expected:
                            raise ValueError(
                                "Mooncake workers expose different KV-cache layers while KVPP is disabled: "
                                f"PP rank {pp_rank}, PCP/TP rank {pcp_rank}/{tp_rank}"
                            )
                    # 逐层构造结构签名：同名层在各 rank 上的寻址参数必须逐项相等
                    for local_layer_index, layer_name in enumerate(worker_metadata.layer_names):
                        layer_signature = (
                            worker_metadata.group_indices[local_layer_index],
                            worker_metadata.dcp_sharded[local_layer_index],
                            worker_metadata.layer_block_sizes[local_layer_index],
                            worker_metadata.block_strides[local_layer_index],
                            worker_metadata.block_lens[local_layer_index],
                            worker_metadata.block_shapes[local_layer_index],
                            worker_metadata.block_size_scales[local_layer_index],
                            worker_metadata.indexer_replication_sizes[local_layer_index],
                        )
                        previous_signature = layer_signature_by_name.get(layer_name)
                        # 已有人认领该层但签名不同：说明两端对同一层的地址布局理解不一致
                        if previous_signature is not None and previous_signature != layer_signature:
                            layer_field_names = (
                                "group_indices",
                                "dcp_sharded",
                                "layer_block_sizes",
                                "block_strides",
                                "block_lens",
                                "block_shapes",
                                "block_size_scales",
                                "indexer_replication_sizes",
                            )
                            # 用 zip 反查具体哪几个字段不一致，错误信息直接可定位
                            mismatched_layer_fields = [
                                field_name
                                for field_name, previous_value, value in zip(
                                    layer_field_names, previous_signature, layer_signature
                                )
                                if previous_value != value
                            ]
                            raise ValueError(
                                "Mooncake worker metadata differs across PCP/TP ranks for "
                                f"PP rank {pp_rank}, layer {layer_name!r}: mismatch in {mismatched_layer_fields}"
                            )
                        # 首次出现：登记来源 worker，后续 PP-union 表就从它取该层的字段
                        if previous_signature is None:
                            layer_source_by_name[layer_name] = (worker_metadata, local_layer_index)
                            layer_signature_by_name[layer_name] = layer_signature
            # 按层名排序成 PP-union 顺序：所有 D 侧看到相同的 index->layer 映射
            layer_names = sorted(layer_source_by_name)
            # 下面一组 per-layer 列表都按 layer_names 顺序逐个追加，保持下标对齐
            layer_block_sizes: list[int] = []
            group_indices: list[int] = []
            dcp_sharded: list[bool] = []
            block_strides: list[list[int]] = []
            block_lens: list[list[int]] = []
            block_shapes: list[list[tuple[int, ...]]] = []
            block_size_scales: list[list[int]] = []
            indexer_replication_sizes: list[int] = []
            # 按 PP-union 顺序从“层来源 worker”中抽取该层的 PP 级字段
            for layer_name in layer_names:
                worker_metadata, local_layer_index = layer_source_by_name[layer_name]
                layer_block_sizes.append(worker_metadata.layer_block_sizes[local_layer_index])
                group_indices.append(worker_metadata.group_indices[local_layer_index])
                dcp_sharded.append(worker_metadata.dcp_sharded[local_layer_index])
                block_strides.append(worker_metadata.block_strides[local_layer_index])
                block_lens.append(worker_metadata.block_lens[local_layer_index])
                block_shapes.append(worker_metadata.block_shapes[local_layer_index])
                block_size_scales.append(worker_metadata.block_size_scales[local_layer_index])
                indexer_replication_sizes.append(worker_metadata.indexer_replication_sizes[local_layer_index])

            # 反向索引：层名 -> PP-union 下标，用来把每个 worker 的层对齐到统一顺序
            layer_index_by_name = {layer_name: layer_index for layer_index, layer_name in enumerate(layer_names)}
            metadata_by_pcp_rank: dict[int, MooncakePCPTransferMetadata] = {}
            for pcp_rank, workers_by_tp_rank in sorted(workers_by_pcp_rank.items()):
                metadata_by_tp_rank: dict[int, MooncakeTPTransferMetadata] = {}
                for tp_rank, worker_metadata in sorted(workers_by_tp_rank.items()):
                    # layer_indices 只记录该 worker 真正拥有的层在 PP-union 中的下标
                    layer_indices = sorted(
                        layer_index_by_name[layer_name] for layer_name in worker_metadata.layer_names
                    )
                    # PP-union layer index -> this worker's per-cache-tensor
                    # addresses; unowned entries remain empty.
                    # 按 PP-union 长度预填充空列表，D 侧可放心用同一 index 访问任意 worker
                    aligned_base_addrs: list[list[int]] = [[] for _ in layer_names]
                    # 把 worker 本地层序的地址搬到 PP-union 位置；未拥有的层保持空
                    for local_layer_index, layer_name in enumerate(worker_metadata.layer_names):
                        layer_index = layer_index_by_name[layer_name]
                        aligned_base_addrs[layer_index] = worker_metadata.kv_caches_base_addr[local_layer_index]
                    # TP 私有元数据：连接参数逐 worker 不同，不能从 reference 复制
                    metadata_by_tp_rank[tp_rank] = MooncakeTPTransferMetadata(
                        te_rpc_port=worker_metadata.te_rpc_port,
                        layer_indices=layer_indices,
                        kv_caches_base_addr=aligned_base_addrs,
                        local_ip=worker_metadata.local_ip,
                        handshake_port=worker_metadata.handshake_port,
                    )
                metadata_by_pcp_rank[pcp_rank] = MooncakePCPTransferMetadata(metadata_by_tp_rank=metadata_by_tp_rank)

            # PP 级对象：共享字段取自 reference，per-layer 列表取自聚合结果
            merged[pp_rank] = MooncakePPTransferMetadata(
                hisparse_host_layers=reference.hisparse_host_layers,
                block_size=reference.block_size,
                cp_kv_cache_interleave_size=reference.cp_kv_cache_interleave_size,
                num_blocks=reference.num_blocks,
                layer_names=layer_names,
                layer_block_sizes=layer_block_sizes,
                group_indices=group_indices,
                dcp_sharded=dcp_sharded,
                block_strides=block_strides,
                block_lens=block_lens,
                block_shapes=block_shapes,
                block_size_scales=block_size_scales,
                metadata_by_pcp_rank=metadata_by_pcp_rank,
                indexer_replication_sizes=indexer_replication_sizes,
            )
        return merged

    def shutdown(self) -> None:
        # 先置停止位让 busy loop 退出，再 join；ident 为 None 表示线程从未启动，无需 join
        self.stop_event.set()
        if self.ident is not None:
            self.join()

    def run(self) -> None:
        try:
            # zmq_ctx 在退出时销毁上下文并 linger=0，避免残留连接阻塞进程关闭
            with zmq_ctx(SocketType.ROUTER, self.address) as sock:
                # 设置收发超时：recv 超时抛 Again，send 超时抛 ZMQError，都能回到循环检查停止位
                sock.setsockopt(SocketOption.SNDTIMEO, _METADATA_TIMEOUT_MS)
                sock.setsockopt(SocketOption.RCVTIMEO, _METADATA_TIMEOUT_MS)
                # 端口可能配置为 0（内核分配）；回读真实 endpoint，供日志和上层记录
                self.address = sock.getsockopt(SocketOption.LAST_ENDPOINT).decode()
                # bind 成功后才通知调用方，确保它拿到的端口已经可连
                self.ready_event.set()
                self._run_busy_loop(sock)
        except Exception as exc:
            # 线程异常不能直接冒泡；暂存后由 join 后的调用方检查 self.error
            self.error = exc
            logger.exception("Mooncake scheduler metadata thread failed on %s", self.address)
        finally:
            # 无论成功或失败都置位，防止等待方永久阻塞
            self.ready_event.set()

    def _run_busy_loop(self, sock: Any) -> None:
        # 只解码一层 tuple；首元素是命令字面量，不需要强类型模式
        decoder: msgspec.msgpack.Decoder[tuple] = msgspec.msgpack.Decoder(type=tuple)
        while not self.stop_event.is_set():
            try:
                frames = sock.recv_multipart()
            except Again:
                # 接收超时：不是错误，回到 while 检查停止位即可
                continue
            # ROUTER 首帧是客户端 identity，回包时必须原样带回
            identity = frames[0]
            # 过滤空帧：REQ 客户端会在 identity 后插入一个空分隔帧
            payload = [frame for frame in frames[1:] if frame]
            # 只接受“一个非空 payload”的请求，多帧或空请求视为协议错误并丢弃
            if len(payload) != 1:
                logger.warning("Invalid Mooncake scheduler control frames: %s", frames)
                continue
            try:
                response = self._handle_message(decoder.decode(payload[0]))
                # 只有需要应答的请求才回包；未知消息返回 None，保持静默
                if response is not None:
                    # 回包帧格式为 (identity, 空分隔帧, 响应体)，与 REQ 客户端预期一致
                    sock.send_multipart((identity, b"", response))
            except Exception:
                # 单条消息处理失败只记日志，不能让整个 metadata 服务退出
                logger.exception("Failed to handle Mooncake scheduler control message")

    def _handle_message(self, message: tuple) -> bytes | None:
        # 当前控制面只有 GET_META 一种请求；直接回预编码字节，零拷贝语义（复用同一 bytes）
        if message and message[0] == GET_META_MSG:
            return self.encoded_metadata
        return None


class MooncakeBaseConnectorScheduler:
    """Scheduler logic shared by Mooncake transfer modes."""

    # 【阅读提示】scheduler 初始化：
    # - 必须且只能有一个 KV 角色（producer 或 consumer）；
    # - side_channel_port 位于 worker handshake 端口段之后，避免端口冲突；
    # - need_truncate 决定 P 是否要把最后一个 prompt token 留给 D 重算。
    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        assert vllm_config.kv_transfer_config is not None

        self.vllm_config = vllm_config
        self.kv_transfer_config = vllm_config.kv_transfer_config
        # 必须恰好一个角色：既产又消或都不选都会让 P/D 语义自相矛盾，启动即失败
        if self.kv_transfer_config.is_kv_consumer == self.kv_transfer_config.is_kv_producer:
            raise ValueError(
                f"Mooncake scheduler requires exactly one KV transfer role, got {self.kv_transfer_config.kv_role!r}"
            )
        self.kv_cache_config = kv_cache_config
        self.engine_id = engine_id
        # 调度粒度的 block size（token 数），不是单个 kernel block 的字节数
        self.block_size = vllm_config.cache_config.block_size
        # 投机解码 token 数：0 表示未启用，用于判断 Mamba/尾部 block 是否要保留
        self.num_speculative_tokens = (
            vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config is not None else 0
        )

        # 初始化/读取 Ascend 专属配置，供后续 group layout 与传输参数使用
        init_ascend_config(vllm_config)
        self.ascend_config = get_ascend_config()

        # 本机可达 IP：既作控制面 host，也随 handshake metadata 通告给对端
        self.local_ip = get_ip()
        self.side_channel_host = self.local_ip
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        # 单个 DP 副本内 worker 数 = tp * pp * pcp；乘上 dp_size 得到所有 DP 的端口跨度
        self.max_device_id = (
            self.tp_size
            * vllm_config.parallel_config.data_parallel_size
            * self.pcp_size
            * vllm_config.parallel_config.pipeline_parallel_size
        )

        # Worker handshake ports occupy
        # [kv_port, kv_port + dp_size * pp_size * pcp_size * tp_size).
        # Keep one scheduler control port per DP rank immediately after that
        # range so it cannot collide with a worker handshake socket.
        # Dense engines reset their compute DP rank to zero; the serving
        # index still identifies each independent replica.
        # 公式：kv_port + 全 DP 的 worker 端口跨度 + data_parallel_index
        # 用 data_parallel_index（服务实例下标）而非 compute DP rank，因为 dense engine 会把后者重置为 0
        self.side_channel_port = (
            self.kv_transfer_config.kv_port + self.max_device_id + vllm_config.parallel_config.data_parallel_index
        )

        self.kv_cache_groups = kv_cache_config.kv_cache_groups
        # 每个 group 的调度 block size 可能不同（如 Mamba/SWA 与普通 attention 混布）
        self.group_block_size = [get_group_layout(group).block_size for group in self.kv_cache_groups]
        # 每个 group 内去重后的 spec 列表，用于按类型判断 circular/Mamba/DCP
        self.group_unique_specs = [self._get_group_unique_specs(group) for group in self.kv_cache_groups]
        # 只计算一次：该判断只依赖模型/缓存配置，与请求无关
        self.need_truncate = self._needs_prefill_token_truncation()
        # 保证 Mamba 分配日志只打一条，避免每个请求都刷屏
        self._logged_mamba_allocation = False

        logger.info("Initializing Mooncake Scheduler %s", engine_id)

    def _log_mamba_request_allocation(self, request_id: str, blocks: "KVCacheBlocks") -> None:
        # 只采样第一个真实请求：避免稳态阶段每个请求都构造 block id 列表并写日志
        if self._logged_mamba_allocation:
            return
        # 遍历所有 group，只对 Mamba group 打印，因为它的 block 语义与 attention 不同
        for group_id, group_specs in enumerate(self.group_unique_specs):
            for spec in group_specs:
                if not isinstance(spec, MambaSpec):
                    continue
                # 跳过空占位 block（is_null），它们不代表真实分配的页
                block_ids = [block.block_id for block in blocks.blocks[group_id] if not block.is_null]
                # page_size_bytes 是每层一个 state page 的容量；allocated 是页数乘容量
                logger.info(
                    "Mamba request allocation: engine=%s request=%s group=%s "
                    "num_speculative_blocks=%s allocated_blocks=%s block_ids=%s "
                    "page_bytes_per_layer=%s content_bytes_per_layer=%s allocated_bytes_per_layer=%s",
                    self.engine_id,
                    request_id,
                    group_id,
                    spec.num_speculative_blocks,
                    len(block_ids),
                    block_ids,
                    spec.page_size_bytes,
                    spec.state_content_size_bytes,
                    len(block_ids) * spec.page_size_bytes,
                )
        # Observe one real request before transfer-block trimming, outside steady-state loads.
        # 采样完成后置位，后续请求不再进入日志分支
        self._logged_mamba_allocation = True

    def _needs_prefill_token_truncation(self) -> bool:
        """Return whether Prefill must leave the last prompt token to Decode."""
        hf_config = getattr(self.vllm_config.model_config, "hf_config", None)
        # 带 compress_ratios 的压缩注意力模型：末 token 的压缩缓存依赖 D 侧补算
        compress_ratios = getattr(hf_config, "compress_ratios", None)
        uses_compressed_cache = isinstance(compress_ratios, (list, tuple, dict))
        # 有 Mamba/SSM 状态组：状态页内容依赖最后一个 token 的输入，不能由 P 独自完成
        has_state_group = any(
            isinstance(spec, MambaSpec) for group_specs in self.group_unique_specs for spec in group_specs
        )
        # SlidingWindow 的判定接口随 vLLM 版本变化：旧版看 spec 类型，新版看 reach 字段
        if vllm_version_is("0.34.0"):
            has_sliding_window_group = any(
                isinstance(spec, SlidingWindowSpec) for group_specs in self.group_unique_specs for spec in group_specs
            )
        else:
            has_sliding_window_group = any(group.sliding_window_reach > 0 for group in self.kv_cache_groups)
        # D replays the final prompt token. P must retain SWA pages for that
        # same position rather than retire them for the next token's window.
        # 三者任一成立：P 侧必须保留最后一个 token 对应的缓存页，交给 D 重算
        return uses_compressed_cache or has_state_group or has_sliding_window_group

    @staticmethod
    def _get_group_unique_specs(group: Any) -> list[Any]:
        # 非 Uniform 包装：整组只有一种 layout，直接返回单元素列表
        if not isinstance(get_group_layout(group), UniformTypeKVCacheSpecs):
            return [get_group_layout(group)]

        # Uniform 组内不同层可能共用同一 spec 对象；按对象去重，减少后续分支判断次数
        specs = []
        for layer_name in group.layer_names:
            layer_spec = get_group_layout(group).kv_cache_specs[layer_name]
            # 用 in 比较对象身份/相等，避免同一 spec 重复进入列表
            if layer_spec not in specs:
                specs.append(layer_spec)
        return specs

    # 【阅读提示】只传输 prompt 对应的 block：
    # - 普通 attention group 按 block_size 截断；
    # - circular cache 保留单个 ring block；
    # - Mamba group 去掉 speculative tail block；
    # - DCP 分片时按 cp_size 折算 prompt block 数。
    def _get_transfer_block_ids(self, block_ids: BlockIds, prompt_len: int) -> BlockIds:
        """Return prompt blocks while retaining evicted-block padding.

        Attention groups are clipped by their block size. Circular groups keep
        their single state page. Mamba groups are not prompt-block aligned, so
        only their speculative tail blocks are removed.
        """
        # 空前缀/空分配直接返回，避免下面 zip 得到空 tuple 后误判 group 数
        if not block_ids:
            return block_ids

        # group 维度必须一一对应，否则无法用 group_block_size/group_specs 逐组裁剪
        assert len(block_ids) == len(self.group_unique_specs), "Number of KV cache groups must match"

        transfer_block_ids: list[list[int]] = []
        # 按 group 分别裁剪：每个 group 的 block 语义（attention/state/ring）不同
        for blocks, block_size, group_specs in zip(
            block_ids,
            self.group_block_size,
            self.group_unique_specs,
        ):
            # circular（ring buffer）组：整组只有一个请求生命周期的环 block，不能按 prompt 截断
            if all(is_circular_kv_cache_spec(spec) for spec in group_specs):
                # Circular caches own one request-lifetime ring block. It is
                # state, not a prompt-aligned attention-block sequence.
                transfer_block_ids.append(blocks)
            # Mamba/SSM 组：block 不与 prompt token 对齐，只需去掉投机尾部页
            elif any(isinstance(spec, MambaSpec) for spec in group_specs):
                # RecoverSSM stores its whole verify window in one state page,
                # so draft tokens do not imply extra checkpoint blocks.
                # 取各 spec 中最大的投机块数，保证裁掉所有可能多余的尾部 checkpoint
                num_speculative_blocks = max(
                    spec.num_speculative_blocks for spec in group_specs if isinstance(spec, MambaSpec)
                )
                # 尾部是投机验证用的临时页，不应随 KV 传给 D
                transfer_block_ids.append(blocks[:-num_speculative_blocks] if num_speculative_blocks else blocks)
            else:
                # 普通 attention 组：DCP 分片时每个 rank 只持 1/cp_size 的 token，
                # 因此 prompt 对应的 block 数要按 block_size*cp_size 折算
                cp_size = max(1, self.dcp_size) if any(spec.dcp_sharded for spec in group_specs) else 1
                num_prompt_blocks = cdiv(prompt_len, block_size * cp_size)
                transfer_block_ids.append(blocks[:num_prompt_blocks])
        # 返回元组，调用方按不可变快照使用，避免后续被原地修改
        return tuple(transfer_block_ids)

    def _state_prefill_token_count(self, num_prompt_tokens: int) -> int:
        """Return the prompt token count transferred for stateful models."""
        # 需要截断时 P 只负责前面 n-1 个 token；单 token prompt 无法再减，原样返回
        if self.need_truncate and num_prompt_tokens > 1:
            return num_prompt_tokens - 1
        return num_prompt_tokens

    def _truncate_request_for_prefill(self, request: "Request") -> None:
        """Drop the last P-side prompt token for stateful model transfer."""
        params = request.kv_transfer_params
        # 四个前置条件任一不满足都无需截断：非远端解码、无需截断、已截断过、prompt 太短
        if (
            params is None
            or not self.need_truncate
            or params.get("_p_side_truncated")
            or request.num_prompt_tokens <= 1
        ):
            return

        # prompt 可能是 token id 也可能是 embedding，二者选其一截掉最后一项
        if request.prompt_token_ids is not None:
            request.prompt_token_ids.pop()
        elif request.prompt_embeds is not None:
            request.prompt_embeds = request.prompt_embeds[:-1]
        else:
            return

        # 同步维护完整 token 序列与计数，避免与 prompt_token_ids 不一致
        request._all_token_ids.pop()
        request.num_prompt_tokens -= 1
        # P 侧只生成 1 个 token（即最后交给 D 的位置），其余由 D 重算
        request.max_tokens = 1
        hash_block_size = self.kv_cache_config.hash_block_size
        assert hash_block_size is not None
        # 前缀缓存 hash 也要跟着截断，否则 D 侧按新长度查哈希会错位
        lookahead = self.vllm_config.num_hash_lookahead_tokens
        truncate_hashes = getattr(request, "truncate_block_hashes", None)
        if callable(truncate_hashes):
            truncate_hashes(hash_block_size, lookahead)
        else:
            # 旧版 Request 没有该方法，退回仓库提供的兼容实现
            truncate_block_hashes_fallback(request, hash_block_size, lookahead)
        # 打标记：同一请求可能多次进入 on_new_request，避免重复 pop
        params["_p_side_truncated"] = True

    def on_new_request(self, request: "Request") -> None:
        # Truncate before local prefix-cache lookup so its hit count stays
        # consistent with the prompt length used by the scheduler.
        # 仅对“远端解码”的 P 侧请求截断；非 PD 请求保持原 prompt
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode") and self.need_truncate:
            self._truncate_request_for_prefill(request)

    def shutdown(self) -> None:
        """Release scheduler-side resources when the engine shuts down."""
        raise NotImplementedError

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        raise NotImplementedError

    # 【阅读提示】D 侧看到 do_remote_prefill 时，把 P 的 prompt token 数作为可复用 token。
    # 返回值第二个元素表示是否异步加载；Pull 模式通常为 True。
    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int | None, bool]:
        """Return remote prompt tokens, allowing subclasses to defer admission."""
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector get_num_new_matched_tokens: request_id=%s, num_computed_tokens=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            num_computed_tokens,
            params,
        )

        # 只有带 do_remote_prefill 的 D 侧请求才可能复用 P 的 KV；其余请求返回 (0, False)
        if params is not None and params.get("do_remote_prefill"):
            # prompt_token_ids 理论上非空；为 None 时按空处理，避免异常路径
            token_ids = request.prompt_token_ids or []
            # P 实际写出的 token 数（有状态模型会比 prompt 少 1），是“可复用上界”
            actual = self._state_prefill_token_count(len(token_ids))
            # 记录到 params 供 build_connector_meta 组装 ReqMeta 时读取
            params["num_computed_tokens"] = num_computed_tokens
            # 本地已算的部分无需再拉，只复用剩余区间；clamp 到 0 防止负数
            count = max(actual - num_computed_tokens, 0)
            # 第二个返回值 True 表示“异步加载”：scheduler 先继续调度，完成后再回收
            if count > 0:
                return count, True

        # 无可复用 token 或不走远端预填充：同步返回 0
        return 0, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        raise NotImplementedError

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        raise NotImplementedError

    def request_finished(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        raise NotImplementedError

    def set_xfer_handshake_metadata_from_workers(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> None:
        """Set worker transfer metadata on a concrete scheduler."""
        raise NotImplementedError

    def set_xfer_handshake_metadata(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> None:
        """Handle the legacy port-offset-keyed handshake entry point."""
        # 旧入口按端口偏移生成 key；新版统一走 from_workers，这里只做转发以保持兼容
        self.set_xfer_handshake_metadata_from_workers(metadata)


__all__ = ["MooncakeBaseConnectorScheduler"]
