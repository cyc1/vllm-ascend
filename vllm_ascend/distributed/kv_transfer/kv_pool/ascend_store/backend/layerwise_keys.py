# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bound wire-key construction shared by writers and scheduler lookups."""

# =============================================================================
# 【源码阅读导读】Layerwise key 构造
#
# 文件职责：
#   构造 layerwise 的完整 key：PoolKey + layer_id + PP/PCP/DCP 分片坐标。
#
# 在整体链路中的位置：
#   Scheduler 查命中、Worker 读写都要用同一套 key 规则。
#
# 阅读顺序 / 关键类：
#   1. LayerwiseKeyBuilder；
#   2. _add_shard_coordinates；
#   3. make_hit_check_keys。
#
# 关键概念：
#   - layout：block_key/gva 的布局标识；
#   - shard coordinates：pp/pcp/dcp 的 size/rank；
#   - hit check：所有分片都存在才算命中。
#
# 注意：
#   - key 规则变更会导致旧池对象不可读，需要换 namespace。
# =============================================================================

from collections.abc import Callable
from dataclasses import dataclass, field


# 【阅读提示】LayerwiseKeyBuilder 是"key 坐标系"的唯一来源：
# 后端提供 base key（模型/组/PP），本类在其后追加 layout、PCP、DCP 坐标，
# 保证 scheduler 的命中检查与 worker 的读写使用完全同一套字符串。
@dataclass(frozen=True)
class LayerwiseKeyBuilder:
    # The backend binds model/layout identity; callers supply only coordinates.
    # 后端绑定模型/布局身份；调用方只提供 group/hash/rank/stage 等坐标
    make_base_key: Callable[[int, str, int, int], str]
    pp_size: int
    pcp_size: int = 1
    # 只有 Mamba/recurrent 组按 PCP head 分片，其余组不加 pcp 坐标
    pcp_sharded_group_ids: set[int] = field(default_factory=set)
    dcp_size: int = 1
    # None 表示"所有组都按 DCP 分片"；集合表示只有列出的组需要
    dcp_sharded_group_ids: set[int] | None = None
    # 布局隔离前缀：规则变化或旧对象可能被覆盖时使用，让旧 key 永久不命中
    namespace: str = ""

    # 完整 key = 后端 base key + 该组需要的分片坐标
    def make_full_key(
        self,
        group_id: int,
        block_hash: str,
        rank: int,
        stage: int,
        pcp_rank: int = 0,
        dcp_rank: int | None = None,
    ) -> str:
        key = self.make_base_key(group_id, block_hash, rank, stage)
        return self._add_shard_coordinates(key, group_id, pcp_rank, dcp_rank)

    # 组是否走 DCP 分片：dcp_size>1 且该组在允许集合中（None 表示全部允许）
    def _uses_dcp_keys(self, group_id: int) -> bool:
        return self.dcp_size > 1 and (self.dcp_sharded_group_ids is None or group_id in self.dcp_sharded_group_ids)

    # 按布局、PCP、DCP 三个阶段依次追加坐标；顺序是线格式，不能调换
    def _add_shard_coordinates(self, key: str, group_id: int, pcp_rank: int, dcp_rank: int | None) -> str:
        # layout 前缀放在最前面，隔离不同 PP/分区布局产生的对象
        if self.namespace:
            key = f"{key}@layout:{self.namespace}"
        # 只有分片的组才带 pcp_size/rank，避免普通组 key 膨胀
        if self.pcp_size > 1 and group_id in self.pcp_sharded_group_ids:
            # State head partitions depend on the PCP topology.
            key = f"{key}@pcp_size:{self.pcp_size}@pcp_rank:{pcp_rank}"
        if self._uses_dcp_keys(group_id):
            # DCP 分片必须显式给出 rank，否则会静默写出错误 key
            if dcp_rank is None:
                raise ValueError("dcp_rank is required when dcp_size > 1")
            key = f"{key}@dcp_size:{self.dcp_size}@dcp_rank:{dcp_rank}"
        return key

    # 命中检查：展开 stage x pcp_rank x dcp_rank x rank 的全部 key，
    # 只有每个分片都存在才算整块命中（任一缺失都会导致读端拿到残缺数据）。
    def make_hit_check_keys(self, group_id: int, block_hash: str, num_ranks: int) -> list[str]:
        """Require every distinct shard on every PP stage."""
        # 非分片组把对应维度压成 1，避免生成无意义的坐标组合
        pcp_size = self.pcp_size if group_id in self.pcp_sharded_group_ids else 1
        dcp_size = self.dcp_size if self._uses_dcp_keys(group_id) else 1
        return [
            self.make_full_key(group_id, block_hash, rank, stage, pcp_rank, dcp_rank)
            for stage in range(self.pp_size)
            for pcp_rank in range(pcp_size)
            for dcp_rank in range(dcp_size)
            for rank in range(num_ranks)
        ]

    # in-flight 部分保存对象的地址：用请求坐标而非 block hash 定位，
    # 只有最后一个 range 提交后才改名为完整 hash key，中断的保存永远不会命中。
    def make_partial_key(
        self,
        model_name: str,
        req_id: str,
        group_id: int,
        block_index: int,
        end_token: int,
        head_or_tp_rank: int,
        pp_rank: int = 0,
        pcp_rank: int = 0,
        dcp_rank: int | None = None,
    ) -> str:
        """Address of one in-flight partial save object (GVA plane).

        Partial saves are addressed by request coordinates rather than block
        hashes: the object is renamed to the full hash key only after the
        last range write commits, so an interrupted save never satisfies a
        hit check. The format is the Memcache wire protocol's and must not
        drift from the scheduler's full-key format.
        """
        # PP>1 才追加 pp 后缀，与 make_full_key 的规则保持一致
        pp_tag = f"@pp{pp_rank}" if self.pp_size > 1 else ""
        key = f"{model_name}@partial@{req_id}@{group_id}@{block_index}@{end_token}{pp_tag}@{head_or_tp_rank}"
        # partial key 同样需要带分片坐标，提交改名时才能与完整 key 对齐
        return self._add_shard_coordinates(key, group_id, pcp_rank, dcp_rank)
