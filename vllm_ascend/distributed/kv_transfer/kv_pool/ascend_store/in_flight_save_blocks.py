# =============================================================================
# 【源码阅读导读】InFlightSaveBlockTracker：保存中 block 的钉住与 quorum 释放
#
# 文件职责：
#   异步保存期间，源 KV block 可能已被请求释放。该追踪器在 scheduler 侧
#   用 block_pool.touch 钉住待保存的 block，等所有 worker 上报完成后
#   再 free_blocks，避免保存线程读到已回收/被覆写的数据。
#
# 在整体链路中的位置：
#   build_connector_meta -> retain_blocks_for_save -> retain（钉住）
#   worker get_finished -> AscendStoreKVConnectorWorkerMetadata.completed_events
#     -> update_connector_output -> complete（累加计数，达 quorum 后释放）
#   注意 request_finished 恒返回 (False, None)，延迟释放不经过 connector。
#
# 阅读顺序 / 关键类：
#   1. retain：分配 event_id，touch 源 block，登记 (event_id -> block_ids)。
#   2. complete：按 event_id 累加各 worker 的上报数，达到 expected 即释放。
#   3. has_pending_work / has_tracked_blocks：供 push 与 reset 判断是否安全。
#
# 关键概念：
#   - event_id：一次保存操作的身份，由 uuid 生成，不会因 req_id 复用而混淆。
#   - expected_worker_count：world_size，即需要多少个 worker 上报。
#   - boundary_puts：Core 显式交接的 checkpoint/attention 证明源 block。
#
# 注意：
#   - 释放时按 reversed(block_ids) 释放，让共享前缀最后进入淘汰队列。
#   - 完成度只累加，不在中途释放；迟到的上报会一直留在计数中。
# =============================================================================

import uuid

from vllm.logger import logger
from vllm.v1.core.block_pool import BlockPool

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta


# 【阅读提示】追踪器以 event_id 为键记录“哪些 block 正在被异步保存”。
# swa_group_ids 用于把滑动窗口组的当前 block 表也纳入钉住范围，
# expected_worker_count 决定 quorum 阈值。
class InFlightSaveBlockTracker:
    """Keep bulk-save source blocks alive until every worker reports completion."""

    # 构造即固定 quorum 阈值与 SWA 组集合；两个字典都以 event_id 为键，分别记录待释放
    # block 和已累计的上报数（初值 0），后续不再增删字段，避免并发下状态漂移。
    def __init__(self, expected_worker_count: int, swa_group_ids: set[int] | None = None) -> None:
        self.swa_group_ids = swa_group_ids or set()  # 需要额外钉住的滑动窗口组 id
        self.expected_worker_count = expected_worker_count  # quorum：需多少个 worker 上报
        self.sending_blocks: dict[int, list[int]] = {}  # event_id -> 待释放的 block_id
        self.sending_events: dict[int, int] = {}  # event_id -> 已累计上报数

    # 【阅读提示】钉住一次保存的源 block：优先使用 boundary_puts 指定的精确源，
    # 若还有普通 save 范围（token_len_chunk>0），再补上 SWA 组的当前 block。
    # event_id 已存在说明是 finish-time 交接的复用，不能重复 touch。
    def retain(
        self,
        req_meta: ReqMeta,
        block_pool: BlockPool | None,
    ) -> None:
        # 无保存内容（纯加载或无新增 token）的请求不进入追踪，避免产生永不完成的 event。
        if not req_meta.can_save:
            return
        # event_id 非空说明请求结束时就已钉住、只是推迟到下一步发出；重复 retain 不能再 touch。
        if req_meta.event_id is not None:
            # Finish-time handoffs are pinned before request teardown and then
            # emitted on the next scheduler step. Never take a second pin.
            # 断言它在表中：缺失意味着钉住与登记不一致，属于状态机错误。
            assert req_meta.event_id in self.sending_events
            return

        # 优先取 Core 显式交接的 boundary 源：只有这些 block 被证明持有完整 checkpoint。
        block_ids = [put.block_id for put in req_meta.boundary_puts or []]
        # 0 号 block 是空占位，不能作为保存源，否则 touch 到的是无效数据。
        assert all(block_id > 0 for block_id in block_ids), "Null block cannot back a boundary save"
        # A boundary-only job reads its explicit sources, not the ordinary table.
        # 只有存在普通保存范围时才补 SWA 组；boundary-only 任务只读显式源。
        if req_meta.token_len_chunk > 0:
            for group_id in self.swa_group_ids:
                # 组 id 超出该请求的组数说明布局不匹配，跳过而不是越界访问。
                if group_id < len(req_meta.block_ids_by_group):
                    # 只钉真实 block（>0）；可能与 boundary 重叠，后面统一去重。
                    block_ids.extend(block for block in req_meta.block_ids_by_group[group_id] if block > 0)
        # 去重但保留顺序：同一 block 被 touch 两次会让引用计数多算，释放时无法归零。
        block_ids = list(dict.fromkeys(block_ids))
        # 没有有效源就无需登记，否则会留下一个永远等不到上报的 pending 事件。
        if not block_ids:
            return

        # 走到这里必然有 block 要钉，block_pool 缺失属于调度侧装配错误。
        assert block_pool is not None
        # uuid4 生成 128 位整数：与 req_id 解耦，同一请求的多批保存不会互相覆盖。
        event_id = uuid.uuid4().int
        # 极小概率碰撞时重抽，保证该 id 在 sending_events 中唯一。
        while event_id in self.sending_events:
            event_id = uuid.uuid4().int
        # 回写到 ReqMeta，worker 完成保存后带着同一个 id 上报，才能对回这批 block。
        req_meta.event_id = event_id
        logger.debug("event: %s touch blocks: %s", event_id, block_ids)
        # touch 增加 block 引用计数，让它在保存结束前不被 evict；下标即 block_id。
        block_pool.touch([block_pool.blocks[block_id] for block_id in block_ids])
        # 先登记 block 再登记计数，二者同时可见；complete 只按 event_id 查表。
        self.sending_blocks[event_id] = block_ids
        self.sending_events[event_id] = 0

    # 【阅读提示】累加各 worker 的完成计数，达到 expected_worker_count 后
    # 删除登记并 free_blocks。倒序释放：尾部 block 先返还，共享前缀后被淘汰。
    def complete(self, completed_events: dict[int, int], block_pool: BlockPool) -> None:
        # 逐个 event 累加：count 是某 worker 本次上报的完成数，可能一步报多个。
        for event_id, count in completed_events.items():
            logger.debug("event %s update with %s", event_id, count)
            # 未知 id 可能来自已释放事件或别的连接器，忽略并告警，不能让流程中断。
            total = self.sending_events.get(event_id)
            if total is None:
                logger.warning("worker reports an invalid event: %s, count %s", event_id, count)
                continue
            total += count
            # 未达 quorum：只更新计数，block 继续被钉住，等后续 worker 的上报。
            if total < self.expected_worker_count:
                self.sending_events[event_id] = total
                continue

            # 达到 quorum：先摘除两张表，避免同一 event 被重复释放；保存失败同样计数，
            # 因此失败路径也会走到这里，保证 pin 一定能解开。
            block_ids = self.sending_blocks.pop(event_id, [])
            del self.sending_events[event_id]
            if block_ids:
                logger.debug("event %s free blocks: %s", event_id, block_ids)
                # Release the tail first so a shared prefix reaches the eviction queue last.
                # 倒序释放让共享前缀更晚被淘汰，提高后续请求的前缀命中概率。
                block_pool.free_blocks([block_pool.blocks[block_id] for block_id in reversed(block_ids)])

    # push 侧判据：任一事件未达 quorum 就还有保存在路上，不能提前收尾。
    def has_pending_work(self) -> bool:
        return bool(self.sending_events)

    # reset 侧判据：只要任一表非空就有 block 被钉住，此时清池会让保存读到脏数据。
    def has_tracked_blocks(self) -> bool:
        return bool(self.sending_events or self.sending_blocks)
