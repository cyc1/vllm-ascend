# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Transfer statistics and Prometheus metrics for Mooncake."""

# =============================================================================
# 【源码阅读导读】Mooncake 传输统计
#
# 文件职责：
#   定义 MooncakeKVConnectorStats / MooncakePromMetrics，
#   聚合传输次数、耗时、失败等指标。
#
# 在整体链路中的位置：
#   connector 的 get_kv_connector_stats/build_prom_metrics 使用。
#
# 阅读顺序 / 关键类：
#   1. 统计数据结构；
#   2. clone_and_reset；
#   3. Prometheus 指标导出。
#
# 关键概念：
#   - stats 按类名在 MultiConnector 中聚合；
#   - 指标 label 需要能区分连接器。
#
# 注意：
#   - worker 侧轮询在 TP>1 时可能重复计数，解读指标时注意。
# =============================================================================

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.v1.metrics.utils import create_metric_per_engine


@dataclass
class MooncakeKVConnectorStats(KVConnectorStats):
    """D2D transfer statistics collected by a Mooncake worker."""

    def __post_init__(self) -> None:
        # 基类 dataclass 默认 data 为空 dict；这里补齐三个指标键，后续可直接 append
        if not self.data:
            self.reset()

    def reset(self) -> None:
        # Values must remain serializable because worker stats are aggregated
        # outside of the worker process.
        # 只放 list/int/float：worker 与 scheduler 进程间要经序列化聚合，不能塞 numpy/自定义对象
        self.data: dict[str, list[float | int]] = {
            # 每次成功 D2D 传输的耗时，单位秒
            "transfer_duration": [],
            # 每次成功传输的字节数（不是 block 数）
            "bytes_transferred": [],
            # 每次失败记一个 1，长度即失败次数
            "num_failed_transfers": [],
        }

    def record_transfer(self, transfer_duration: float, bytes_transferred: int) -> None:
        """Record one completed D2D transfer.

        ``transfer_duration`` is expressed in seconds.
        """
        # 成功与失败分开记：失败没有有效耗时/字节，混入会拉低均值
        self.data["transfer_duration"].append(transfer_duration)
        self.data["bytes_transferred"].append(bytes_transferred)

    def record_failed_transfer(self) -> None:
        # 只记次数不记原因：原因由 worker 日志承担，统计表保持可序列化且体积可控
        self.data["num_failed_transfers"].append(1)

    def clone_and_reset(self) -> "MooncakeKVConnectorStats":
        # 浅拷贝即可：reset 会把 self.data 重新绑定到新 dict，快照仍指向旧 dict
        previous = copy.copy(self)
        self.reset()
        return previous

    def is_empty(self) -> bool:
        # 成功次数为 0 且没有失败记录才算空；只有失败也必须上报
        return self.num_successful_transfers == 0 and not self.data["num_failed_transfers"]

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        # 聚合是“拼接原始样本”而非求和：reduce 时才能算分位数
        if not other.is_empty():
            for key, values in other.data.items():
                accumulator = self.data[key]
                assert isinstance(accumulator, list)
                accumulator.extend(values)
        return self

    def reduce(self) -> dict[str, int | float]:
        # 无成功样本时直接给零值，避免 mean/percentile 对空数组报错
        if self.num_successful_transfers == 0:
            return {
                "Num successful transfers": 0,
                "Num failed transfers": len(self.data["num_failed_transfers"]),
                "Avg xfer time (ms)": 0,
                "P90 xfer time (ms)": 0,
                "Avg MB per transfer": 0,
                "Throughput (MB/s)": 0,
            }

        # 耗时单位秒；字节按 2^20 换算成 MiB（展示名写 MB，遵循既有口径）
        durations = np.asarray(self.data["transfer_duration"])
        megabytes = np.asarray(self.data["bytes_transferred"]) / 2**20
        total_duration = durations.sum()
        # 吞吐用“总字节/总耗时”，是整体链路带宽；不是每次传输速率再平均
        throughput = megabytes.sum() / total_duration if total_duration > 0 else 0

        return {
            "Num successful transfers": self.num_successful_transfers,
            "Num failed transfers": len(self.data["num_failed_transfers"]),
            # 秒转毫秒并保留 3 位小数，便于日志阅读
            "Avg xfer time (ms)": round(durations.mean() * 1e3, 3),
            # P90 衡量长尾：比均值更能暴露偶发慢传输
            "P90 xfer time (ms)": round(np.percentile(durations, 90).item() * 1e3, 3),
            "Avg MB per transfer": round(megabytes.mean(), 3),
            "Throughput (MB/s)": round(float(throughput), 3),
        }

    @property
    def num_successful_transfers(self) -> int:
        # 成功次数由耗时样本数隐式表达，无需单独维护计数器
        return len(self.data["transfer_duration"])


class MooncakePromMetrics(KVConnectorPromMetrics):
    """Prometheus metrics for Mooncake D2D transfers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> None:
        super().__init__(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )

        transfer_duration = self._histogram_cls(
            name="vllm:mooncake_xfer_time_seconds",
            documentation=("Histogram of Mooncake KV cache D2D transfer duration."),
            # 分桶覆盖 5ms~5s：小 bucket 密集以便观察正常传输，再留大桶兜住异常长尾
            buckets=[
                0.005,
                0.01,
                0.025,
                0.05,
                0.075,
                0.1,
                0.2,
                0.3,
                0.5,
                0.75,
                1.0,
                5.0,
            ],
            labelnames=labelnames,
        )
        # create_metric_per_engine：每个 engine/data-parallel 副本各一套 label 值
        self.transfer_duration = create_metric_per_engine(transfer_duration, self.per_engine_labelvalues)

        bytes_transferred = self._histogram_cls(
            name="vllm:mooncake_bytes_transferred",
            documentation=("Histogram of bytes transferred per Mooncake KV cache D2D transfer."),
            # 2 的幂次分桶：2^11=2KB 到 2^33=8GB，跨越小层 KV 与大 prompt 全量传输
            buckets=[2 ** (10 + index) for index in range(1, 25, 2)],
            labelnames=labelnames,
        )
        self.bytes_transferred = create_metric_per_engine(bytes_transferred, self.per_engine_labelvalues)

        # 失败用 Counter（单调累加）而非 Histogram：只关心累计次数
        failed_transfers = self._counter_cls(
            name="vllm:mooncake_num_failed_transfers",
            documentation="Number of failed Mooncake KV cache D2D transfers.",
            labelnames=labelnames,
        )
        self.failed_transfers = create_metric_per_engine(failed_transfers, self.per_engine_labelvalues)

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0) -> None:
        # 逐样本 observe，保留每次传输的真实分布（而不是只上报均值）
        for duration in transfer_stats_data["transfer_duration"]:
            self.transfer_duration[engine_idx].observe(duration)
        for num_bytes in transfer_stats_data["bytes_transferred"]:
            self.bytes_transferred[engine_idx].observe(num_bytes)
        # 每个失败记录值为 1，累加后即失败总数
        for failure in transfer_stats_data["num_failed_transfers"]:
            self.failed_transfers[engine_idx].inc(failure)
