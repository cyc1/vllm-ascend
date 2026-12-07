# vLLM-Ascend KV Connector 深度分析

> 代码基线：`c8d1448dc`（2026-12-07，`/Users/cyc/openEuler/AI-infra/vllm-ascend`）
> 分析范围：`vllm_ascend/distributed/kv_transfer/**`、`vllm_ascend/hisparse/**`、`vllm_ascend/worker/v2/kvpp.py`、相关注册与配置入口。

---

## 1. 设计总览

vLLM-Ascend 的 KV Connector 不是单个连接器，而是一套**按数据面场景分层**的连接器族。它们都实现上游 vLLM 的 `KVConnectorBase_V1`（部分实现 `SupportsHMA`），由 vLLM 的 `KVConnectorFactory` 创建，分为三大主线：

| 主线 | 解决的问题 | 代表实现 | 数据面 |
| --- | --- | --- | --- |
| **P2P / PD 分离** | Prefill 与 Decode 分实例部署，KV 从 P 传到 D | `MooncakeConnectorV1`、`MooncakeConnectorV2`（Pull/Push）、`MooncakeLayerwiseConnector`、`MooncakeD2RHConnectorV1`、`SfaRemoteD2HConnector` | Mooncake TransferEngine（HCCS/RoCE/UBoE）、MemFabric |
| **KV Pool 池化** | 把 KV 放进跨节点共享池，做全局前缀复用 | `AscendStoreConnector`（Mooncake/Memcache/Yuanrong 后端）、`MooncakeConnectorStoreV1`（旧名） | Mooncake Store、Memcache、Yuanrong Datasystem |
| **单机卸载 / 特殊路径** | HBM→CPU/SSD 下沉、抢占恢复、外部 UCM、HiSparse、稀疏 KV | `OffloadingConnector`、`PreemptOffloadConnector`、`UCMConnector`、`HiSparseConnector`、`SparseKVOffloadManager` | torch_npu stream + batched memcpy、MemFabric、共享内存 |

此外还有两个**非 Connector 但强耦合**的能力：

- **KVPP（KV Pipeline Parallel）**：把历史 KV 按层分散到 TP×PCP rank 上，降低单卡常驻 KV；不是连接器，但改变 KV 的注册与搬运方式（`vllm_ascend/worker/v2/kvpp.py`）。
- **MultiConnector**：Ascend 用 `AscendMultiConnector` 覆盖上游 `MultiConnector`，负责组合顺序、HMA、统计别名、HiSparse 生命周期等。

### 1.1 总体架构图

```mermaid
flowchart TB
    subgraph Entry["vLLM Engine"]
        SCH["Scheduler<br/>scheduler-side connector"]
        WRK["Worker / ModelRunner<br/>worker-side connector"]
    end

    subgraph Register["注册与工厂"]
        BOOT["vllm_ascend.register_connector()"]
        KF["KVConnectorFactory"]
        OF["OffloadingSpecFactory"]
    end

    subgraph P2P["kv_p2p — PD 分离"]
        MP["Mooncake Pull<br/>V1 / V2"]
        MS["Mooncake Push<br/>Layerwise"]
        ML["MooncakeLayerwise<br/>旧版层推"]
        MH["MooncakeHybrid"]
        MD["Mooncake D2RH<br/>P HBM→D DRAM→D HBM"]
        SFA["MooncakeSFA<br/>/ SfaRemoteD2H"]
    end

    subgraph Pool["kv_pool — 池化与卸载"]
        AS["AscendStore<br/>Mooncake/Memcache/Yuanrong"]
        OFF["NPU Offloading<br/>CPU / Tiering"]
        PO["PreemptOffload"]
        UCM["UCM"]
    end

    subgraph Special["特殊路径"]
        HS["HiSparse"]
        SK["SparseKVOffload<br/>SFA/DSA Host Pool"]
        KVPP["KVPP<br/>非 Connector"]
    end

    BOOT --> KF
    BOOT --> OF
    KF --> MP
    KF --> MS
    KF --> ML
    KF --> MH
    KF --> MD
    KF --> SFA
    KF --> AS
    KF --> OFF
    KF --> PO
    KF --> UCM
    KF --> HS
    SCH --> KF
    WRK --> KF
    AS --> SK
    MP --> SK
    SFA --> SK
    KVPP -. 改变 KV 注册/搬运 .-> MP
    KVPP -. 改变 KV 注册/搬运 .-> AS
```

### 1.2 注册机制

入口在 [vllm_ascend/__init__.py](../vllm_ascend/__init__.py#L78-L91)，实际注册在 [distributed/kv_transfer/__init__.py](../vllm_ascend/distributed/kv_transfer/__init__.py#L57-L166)：

- `OffloadingSpecFactory` 被改写：`CPUOffloadingSpec → NPUOffloadingSpec`，`TieringOffloadingSpec → NPUTieringOffloadingSpec`（[L61-L72](../vllm_ascend/distributed/kv_transfer/__init__.py#L61-L72)）。
- `MultiConnector` 被替换为 `AscendMultiConnector`（[L75-L79](../vllm_ascend/distributed/kv_transfer/__init__.py#L75-L79)）。
- `HiSparseConnector` 用 `override=True` 接管，并额外注册类名别名（[L81-L84](../vllm_ascend/distributed/kv_transfer/__init__.py#L81-L84)）。
- 其余连接器按“配置名 → 模块/类”注册，详见 [L86-L166](../vllm_ascend/distributed/kv_transfer/__init__.py#L86-L166)。

`_register_with_class_name_alias` 的存在原因很关键：`MultiConnector` 用 `__class__.__name__` 聚合各子连接器的统计，而工厂默认按 `kv_connector` 配置名索引，因此必须同时注册类名别名，否则统计重建会抛 `ValueError`（[L22-L54](../vllm_ascend/distributed/kv_transfer/__init__.py#L22-L54)）。

---

## 2. 代码文件结构

```
vllm_ascend/distributed/kv_transfer/
├── __init__.py                         # 连接器注册总入口（约 166 行）
├── ascend_multi_connector.py           # AscendMultiConnector：组合顺序/HMA/HiSparse 生命周期（462 行）
├── kv_p2p/                             # ---------- PD 分离 / 点对点 ----------
│   ├── mooncake_connector.py           # 旧版 V1 单体实现：MooncakeConnector/Scheduler/Worker（4545 行）
│   ├── mooncake_hybrid_connector.py    # 旧版混合注意力版 V1（2345 行）
│   ├── mooncake_layerwise_connector.py # 旧版层推连接器（2304 行）
│   ├── mooncake_d2rh_connector.py      # D2RH：P HBM→D DRAM→D HBM（2601 行）
│   ├── hisparse_pd.py                  # HiSparse 与 MemFabric Pull/Push 的 PD 适配（619 行）
│   ├── mooncake/                       # V2 结构化实现（推荐）
│   │   ├── connector.py                # MooncakeBase/Pull/Push/V2 门面（380 行）
│   │   ├── metadata.py                 # handshake / ReqMeta / PushSendReqMeta（290 行）
│   │   ├── base_scheduler.py           # 元数据聚合线程 + 调度器基类（632 行）
│   │   ├── base_worker.py              # KV 注册 + handshake + 公共 worker（762 行）
│   │   ├── pull_scheduler.py           # Pull 调度器（746 行）
│   │   ├── pull_worker.py              # Pull worker + 接收线程（1643 行）
│   │   ├── push_scheduler.py           # Push 调度器 + D 元数据服务（292 行）
│   │   ├── push_worker.py              # Push worker + 逐层 WRITE/DONE（1075 行）
│   │   ├── transport.py                # MemFabric 传输适配
│   │   ├── heartbeat.py                # D 侧 lease 心跳
│   │   ├── stats.py                    # 统计与 Prometheus 指标
│   │   └── utils.py                    # Metaserver 客户端 / ZMQ 工具
│   ├── mooncake_sfa/                   # SFA/DSA 稀疏 KV 的 V2 扩展
│   │   ├── connector.py                # MooncakeSFACompatibleConnector（73 行）
│   │   ├── scheduler.py                # Copy-SFA slot 准入（99 行）
│   │   ├── worker.py                   # staging + host landing（737 行）
│   │   ├── staging.py                  # 主 KV 的 HBM staging 窗口（724 行）
│   │   ├── adapter.py                  # MooncakeSFAHostKV / PDState（339 行）
│   │   ├── transfer_targets.py         # Host/Device 传输目标注册表（242 行）
│   │   └── host_partition.py           # 共享 block group 分区
│   └── sfa_pd_rd2h/                    # SFA Remote D2H（独立 MemFabric 协议）
│       ├── connector.py                # SfaRemoteD2HConnector（309 行）
│       ├── scheduler.py                # P/D 两侧调度器（745 行）
│       ├── worker.py                   # P 层 READ_READY / D CPU pool 拉取（1213 行）
│       ├── read_thread.py              # 读线程（1129 行）
│       ├── send_thread.py              # 发送线程（575 行）
│       ├── protocol.py                 # 线协议（251 行）
│       └── dspark_context.py / dspark_kv.py
├── kv_pool/                            # ---------- 池化 / 卸载 ----------
│   ├── ascend_store/                   # KV Pool（AscendStore）
│   │   ├── ascend_store_connector.py   # 连接器门面（645 行）
│   │   ├── kv_transfer.py              # 发送/接收线程（1283 行）
│   │   ├── pool_scheduler.py           # 整块池化调度器（1103 行）
│   │   ├── pool_worker.py              # 整块池化 worker（2073 行）
│   │   ├── metadata.py                 # PoolKey/ChunkedTokenDatabase/ReqMeta（1436 行）
│   │   ├── coordinator.py              # HBM + 池 的最长前缀命中（646 行）
│   │   ├── lookup_key.py               # 调度器↔worker 的 ZMQ lookup RPC（219 行）
│   │   ├── in_flight_save_blocks.py    # 保存中 block 的钉住/释放
│   │   ├── buffer.py                   # BufferDescriptor / MemoryLocation
│   │   ├── backend/                    # mooncake / memcache / yuanrong 三后端
│   │   └── layerwise/                  # 逐层池化：scheduler/worker/transfer/planes
│   ├── kv_offload/
│   │   ├── native/                     # 上游 OffloadingConnector 的 NPU 版本
│   │   │   ├── offloading_connector.py # AscendOffloadingConnector/Worker（359 行）
│   │   │   ├── npu.py                  # NPUOffloadingSpec/NPUTieringOffloadingSpec
│   │   │   └── cpu_npu.py              # stream + batched memcpy 处理器（511 行）
│   │   └── preempt_offload/            # 抢占式卸载
│   │       ├── preempt_offload_connector.py
│   │       ├── manager.py              # CPU block 分配/哈希/事件账本（763 行）
│   │       ├── worker.py               # 阻塞 D2H + 异步 H2D（492 行）
│   │       └── metadata.py
│   └── ucm_connector/connector.py      # 外部 UCM 库的透传封装（333 行）
├── sparse_kv_offload/                  # SFA/DSA 稀疏 KV 主机池
│   ├── sparse_kv_offload_manager.py    # 单例管理器（2266 行）
│   ├── copy_sfa_topk_slots.py          # Copy-SFA 槽位分配
│   └── request_identity.py
└── utils/
    ├── mooncake_transfer_engine.py     # GlobalTE（Mooncake 进程单例）
    ├── memfabric_transfer_engine.py    # GlobalMemfabricTE
    └── utils.py                        # TP/PCP/DCP 映射、注册区间、QoS
```

### 2.1 连接器目录（配置名 → 类）

| `kv_connector` | 类 | 模块 | 典型场景 |
| --- | --- | --- | --- |
| `MooncakeConnectorV1` | `MooncakeConnector` | `kv_p2p/mooncake_connector.py` | 旧版 Pull PD，兼容存量部署 |
| `MooncakeConnectorV2` | `MooncakeSFACompatibleConnector`（默认转 Pull/Push） | `kv_p2p/mooncake_sfa/connector.py` | 推荐的新版 Pull；`use_layerwise=true` 转 Push |
| `MooncakePullConnector` | 同上，强制 Pull | 同上 | 显式 Pull |
| `MooncakePushConnector` | `MooncakePushConnector` | `kv_p2p/mooncake/connector.py` | 层推 PD |
| `MooncakeHybridConnector` | `MooncakeConnector` | `kv_p2p/mooncake_hybrid_connector.py` | 旧版混合注意力 |
| `MooncakeLayerwiseConnector` | `MooncakeLayerwiseConnector` | `kv_p2p/mooncake_layerwise_connector.py` | 旧版层推（含 SFA C8） |
| `MooncakeD2RHConnectorV1` | `MooncakeD2RHConnectorV1` | `kv_p2p/mooncake_d2rh_connector.py` | 两级搬运，P 先释放 |
| `SfaRemoteD2HConnector` | `SfaRemoteD2HConnector` | `kv_p2p/sfa_pd_rd2h/connector.py` | SFA Decode offload（MemFabric） |
| `AscendStoreConnector` / `MooncakeConnectorStoreV1` | `AscendStoreConnector` | `kv_pool/ascend_store/ascend_store_connector.py` | KV Pool（三后端） |
| `OffloadingConnector` | `AscendOffloadingConnector` | `kv_pool/kv_offload/native/offloading_connector.py` | CPU/Tiering offload |
| `PreemptOffloadConnector` | `PreemptOffloadConnectorV1` | `kv_pool/kv_offload/preempt_offload/` | 抢占请求重算缓存 |
| `UCMConnector` | `UCMConnectorV1` | `kv_pool/ucm_connector/connector.py` | 外部 UCM |
| `HiSparseConnector` | `HiSparseConnector` | `vllm_ascend/hisparse/connector.py` | 稀疏注意力 Host 镜像 |
| `MultiConnector` | `AscendMultiConnector` | `kv_transfer/ascend_multi_connector.py` | 组合多个连接器 |

---

## 3. vLLM 接口与通用生命周期

vLLM V1 把连接器调用分成 **scheduler-side** 与 **worker-side** 两半。所有 Ascend 连接器都遵循同一组钩子。

### 3.1 Scheduler 侧

| 方法 | 作用 | 典型实现 |
| --- | --- | --- |
| `get_num_new_matched_tokens` | 查询远端/池中可复用的 token 数，返回 `(tokens, load_async)` | Pull：`do_remote_prefill` 时返回整个 prompt；Pool：查 KV Pool |
| `update_state_after_alloc` | Core 分配 block 后，记录本地 block / 远端元数据 | 记录 `_reqs_need_recv` 或 pool `LoadSpec` |
| `build_connector_meta` | 生成本 step 的 `KVConnectorMetadata` | `ReqMeta` / `PushSendReqMeta` / `AscendConnectorMetadata` |
| `request_finished` | 决定 block 立即释放还是延迟释放，并生成 `kv_transfer_params` | P 侧延迟释放；D 侧直接释放 |
| `update_connector_output` | 消费 worker 聚合结果（完成/失败），回填 `finished_sending` | D 收到完成 → 通知 P 释放 |
| `set_xfer_handshake_metadata(_pp_aware)` | 把 worker 注册的地址/端口交给 scheduler 侧线程 | 启动 metadata ROUTER 线程 |

### 3.2 Worker 侧

| 方法 | 作用 |
| --- | --- |
| `register_kv_caches` | 注册 KV tensor 的基址、stride、block 数；启动传输线程 |
| `bind_connector_metadata` | 绑定本 step metadata；layerwise 路径在这里做 `prepare_layerwise_step` |
| `start_load_kv` | 启动 H2D / 远端 READ |
| `wait_for_layer_load` | 逐层等待 load 完成，供 attention 使用 |
| `save_kv_layer` | 逐层保存/推送 |
| `wait_for_save` | step 末等待所有 save 完成 |
| `get_finished` / `get_transfer_results` | 返回 `finished_sending` / `finished_recving` / `failed_recving` |
| `get_block_ids_with_load_errors` | 返回加载失败的 block，供 recompute 回退 |

### 3.3 通用时序

```mermaid
sequenceDiagram
    autonumber
    participant Core as vLLM Core/Scheduler
    participant CS as Connector(Scheduler)
    participant CW as Connector(Worker)
    participant BE as 传输/存储后端

    Core->>CS: get_num_new_matched_tokens(req, computed)
    CS-->>Core: (num_external_tokens, load_async)
    Core->>CS: update_state_after_alloc(req, blocks, n)
    Core->>CS: build_connector_meta(scheduler_output)
    CS-->>Core: metadata
    Core->>CW: bind_connector_metadata(meta)
    CW->>BE: register_kv_caches / start_load_kv
    Core->>CW: wait_for_layer_load (逐层)
    Core->>CW: save_kv_layer / wait_for_save
    Core->>CW: get_finished / get_transfer_results
    CW-->>Core: done_sending / done_recving / failed
    Core->>CS: request_finished / update_connector_output
```

> 关键点：**Ascend 的很多连接器把“谁干活”下沉到 worker 线程**。Scheduler 只做元数据与准入，真正的地址计算、TP/PCP/DCP 分片、批量 READ/WRITE 都在 worker 的常驻线程里完成，避免阻塞调度循环。

---

## 4. P2P（PD 分离）详解

### 4.1 Mooncake Pull（V2，推荐路径）

#### 类结构

- 门面：[`MooncakeBaseConnector`](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py#L73-L245) 把 scheduler/worker 方法转发给内部实现。
- Scheduler：[`MooncakeBaseConnectorScheduler`](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py#L379-L629) → [`MooncakePullConnectorScheduler`](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py#L397-L739)。
- Worker：[`MooncakeBaseConnectorWorker`](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py#L319-L759) → [`MooncakePullConnectorWorker`](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py#L1541-L1639)。
- 线程：
  - `MooncakeMetadataThread`：scheduler 侧 ROUTER，响应 `get_meta_msg`，下发合并后的 `MooncakeTransferMetadataGroups`。
  - `MooncakeSchedulerSendingThread`（P）：服务 D 的元数据查询、维护延迟释放请求、接收 D 的 `DONE_RECVING`。
  - `MooncakeSchedulerRecvingThread`（D）：把 D→P 的完成通知发出去。
  - `MooncakePullRecvingThread`（D worker）：真正执行批量 READ 的线程池。
  - `MooncakeHeartbeatThread`（D）：续租 P 侧 KV lease。

#### 核心流程

1. **P 侧注册与发布**：`register_kv_caches` 遍历 `kv_cache_config.kv_cache_tensors`，计算每一层的 `kv_caches_base_addr`、`block_strides`、`block_lens`、`block_shapes`、`block_size_scales`、group index、DCP 分片标志、indexer 复制因子，最后注册内存区间并生成 `MooncakeTransferMetadata`（[base_worker.py L579-L719](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py#L579-L719)）。
2. **P 收到 prefill 请求**：正常执行；`request_finished` 在 `FINISHED_LENGTH_CAPPED` 时计算需要传输的 prompt block，返回 `delay_free_blocks=True`，并把 `remote_block_ids / remote_host / remote_port / remote_engine_id / remote_request_id / remote_kv_lease_duration` 写进 `kv_transfer_params`（[pull_scheduler.py L620-L700](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py#L620-L700)）。
3. **Proxy 把请求转到 D**，携带上述参数。
4. **D 调度**：
   - `get_num_new_matched_tokens`：`do_remote_prefill=True` 时返回 prompt token 数（base_scheduler L578-L597）。
   - `update_state_after_alloc`：把 `(request, unhashed block ids, full block ids, num_external_tokens)` 放入 `_reqs_need_recv`；如果 `num_external_tokens==0`，直接通知 P 释放（pull_scheduler L529-L583）。
   - `build_connector_meta`：生成 `ReqMeta`（pull_scheduler L585-L605）。
5. **D worker `start_load_kv`**：按 `remote_engine_id` 分组，投递到 `MooncakePullRecvingThread`（pull_worker L1603-L1619）。
6. **接收线程**：
   - 通过 ZMQ 向 P scheduler 的 metadata ROUTER 请求 handshake 元数据；
   - 根据本地/远端 TP/PP/PCP/DCP 拓扑计算分片与地址；
   - 用 `global_te`（Mooncake TransferEngine）提交批量 READ；
   - 完成/失败写入 `finished_requests`，由 `get_transfer_results` 返回。
7. **D 完成 → P 释放**：D scheduler `update_connector_output` 收到 worker 聚合的 `finished_recving` 后，向 P scheduler 发送 `DONE_RECVING`；P scheduler 的发送线程收到 ACK 后把它转成 `finished_sending`，vLLM 走标准延迟释放（pull_scheduler L702-L739）。

#### Pull 时序图

```mermaid
sequenceDiagram
    autonumber
    participant Proxy as Proxy
    participant P as P Scheduler
    participant PW as P Worker
    participant D as D Scheduler
    participant DW as D Worker
    participant TE as Mooncake TE

    Proxy->>P: prefill（do_remote_decode=true）
    P->>P: 正常 prefill；request_finished 延迟释放
    P-->>Proxy: 首 token + kv_transfer_params
    Proxy->>D: decode（do_remote_prefill=true + params）
    D->>D: get_num_new_matched_tokens → 返回 prompt 长度
    D->>D: update_state_after_alloc → _reqs_need_recv
    D->>D: build_connector_meta → ReqMeta
    D->>DW: start_load_kv(meta)
    DW->>PW: GET_META(ZMQ) 取 handshake metadata
    PW-->>DW: 地址/stride/端口/拓扑
    DW->>TE: batch READ（P HBM → D HBM）
    TE-->>DW: 完成
    DW-->>D: finished_recving
    D->>P: DONE_RECVING（scheduler→scheduler）
    P->>P: finished_sending → 释放 blocks
    D->>D: 继续 decode
```

#### 值得注意的细节

- **HND 布局**：`get_required_kvcache_layout` 对非 MLA 返回 `"HND"`，避免 D2D 传输前的重排（[connector.py L100-L115](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py#L100-L115)）。
- **Lease**：D 侧 `MooncakeHeartbeatThread` 周期性续租，P 侧 `kv_lease_duration` 至少 6 秒；P/D 必须一致，否则启动失败（pull_scheduler L425-L487）。
- **状态截断**：对压缩缓存 / Mamba / SlidingWindow，P 会保留最后一个 prompt token 给 D 重算（`_needs_prefill_token_truncation`，base_scheduler L462-L478）。
- **KVPP**：`MooncakeMetadataThread` 在 KVPP 开启时按层合并不同 owner 的元数据；`use_kv_pp` 与 DCP 互斥（base_scheduler L82-L96）。
- **MemFabric**：`transfer_backend=memfabric` 时，worker 换成 `_MemFabricPullWorker`（connector L270-L275），传输引擎换成 `GlobalMemfabricTE`。

### 4.2 Mooncake Push（Layerwise）

Push 的方向与 Pull 相反：**D 先分配，P 按层 WRITE 到 D**。

#### 关键角色

- D scheduler：`MooncakePushConnectorScheduler`，负责把 D 的 block/拓扑/worker 地址异步 POST 到 proxy 的 `/v1/metaserver`（[push_scheduler.py L80-L131](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_scheduler.py#L80-L131)）。
- D scheduler 的 `MooncakePushMetadataThread`：对外提供 D 的 cache layout（ROUTER），并校验 `engine_id`。
- P scheduler：收到带 `do_remote_decode` 的请求后，记录 `_reqs_need_send_layerwise`，在 `build_connector_meta` 中为每个 chunk 生成 `PushSendReqMeta`（push_scheduler L133-L197）。
- P worker：`MooncakePushConnectorWorker`，`start_load_kv` 安装请求状态并异步查询 D 元数据；`save_kv_layer` 记录 NPU event、提交逐层 WRITE；`wait_for_save` 排空并发送 DONE（[push_worker.py L293-L364](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L293-L364)、[L912-L990](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L912-L990)）。
- D worker：`get_transfer_results` 汇总所有 P rank 的 DONE；缺失/失败按请求粒度标记，不拖垮 worker。

#### Push 时序图

```mermaid
sequenceDiagram
    autonumber
    participant Proxy
    participant D as D Scheduler
    participant DW as D Worker
    participant P as P Scheduler
    participant PW as P Worker

    Proxy->>D: decode（do_remote_prefill=true, metaserver URL）
    D->>D: update_state_after_alloc；build_connector_meta(push_requests)
    D->>DW: start_load_kv → 记录 D 目标 block
    D->>Proxy: POST /v1/metaserver（异步，D 拓扑/block ids/worker 地址）
    Proxy->>P: 转发 prefill（do_remote_decode=true）
    P->>P: update_state_after_alloc → _reqs_need_send_layerwise
    P->>P: build_connector_meta → push_send_requests
    P->>PW: start_load_kv(meta)
    PW->>D: GET_META(ZMQ) 取 D cache layout
    D-->>PW: MooncakeTransferMetadataGroups
    loop 每一层
        P->>PW: save_kv_layer(layer)
        PW->>DW: batch WRITE(layer)
    end
    P->>PW: wait_for_save()
    PW->>DW: DONE（每个 destination）
    DW-->>D: finished_recving
    Note over P,D: P 正常完成可立即释放；取消请求延迟到 WRITE drain
```

#### 限制（代码中明确标注）

- **P 抢占不支持**：`build_connector_meta` 中有 TODO，当前部署假设 P 请求不被抢占（push_scheduler L136-L140）。
- **metaserver HTTP 线程池与 P 完成耦合**：每个 POST 占用线程直到 P 返回，多 prompt 请求可能耗尽 32 线程池（[utils.py L42-L56](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/utils.py#L42-L56)）。
- **失败上报是请求级**：D 侧缺失 terminal DONE 或 WRITE 未确认只标记该 receive 失败；永久失联 P 的恢复尚未实现，重复失败可能耗尽 D 的 KV block。
- **P 侧正常完成立即释放**，取消请求才延迟；这与 Pull 的延迟释放策略不同。

### 4.3 旧版连接器

| 连接器 | 与 V2 的差异 | 现状 |
| --- | --- | --- |
| `MooncakeConnectorV1`（[mooncake_connector.py](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1632-L1764)） | 单体文件；自带 `MooncakeConnectorScheduler` / `MooncakeConnectorWorker`；TP/CP 分片、reformat、Mamba 处理都在同一文件 | 兼容存量；与 V2 有大量重复逻辑 |
| `MooncakeLayerwiseConnector`（[L750-L867](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L750-L867)） | P 逐层 push，D 通过 metaserver 先发起；支持 SFA C8 打包缓存 | 旧版；V2 Push 正在替代 |
| `MooncakeHybridConnector`（[L1283-L1360](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1283-L1360)） | 针对混合注意力/多 group 的 Pull 变体 | 旧版 |
| `MooncakeD2RHConnectorV1` | 两跳：P HBM→D DRAM→D HBM；P 第一跳完成即可释放 | 特定硬件/拓扑使用 |
| `MooncakeSFACompatibleConnector` | 仅在 `sparse_kv_offload_config.enabled` 时启用；禁止 `use_layerwise`；只走 Pull | A3 + SFA/DSA |
| `SfaRemoteD2HConnector` | 独立 MemFabric 协议；D 把主 KV 拉进 `SparseKVOffloadManager` CPU 池，indexer 落 HBM | A3 + SFA Decode offload |

#### D2RH 两跳流程

```mermaid
flowchart LR
    A["P HBM"] -->|"① READ"| B["D DRAM staging<br/>D2RHCPUCacheManager"]
    B -->|"② H2D"| C["D HBM"]
    A -. "第一跳完成通知" .-> P["P scheduler<br/>释放源 block"]
    B -. "staging ready" .-> D["D scheduler<br/>分配 device block"]
```

D2RH 的核心类：`D2RHCPUCacheManager`（块分配/驱逐）、`D2RHThread`（第一跳 P→D 主机）、`KVCacheRecvingThread`（第二跳 host→device）、`MooncakeConnectorScheduler`（发送 `START_PULL` 与哈希去重）。它用 block hash 做主机缓存命中，避免重复跨节点搬运。

### 4.4 AscendMultiConnector

`AscendMultiConnector`（[ascend_multi_connector.py](../vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py#L36-L462)）在 vLLM `MultiConnector` 之上补了 Ascend 特有的语义：

1. **子连接器选择**：把 `MooncakeConnectorV2` 在 `use_hisparse + transfer_backend=memfabric` 时替换为 `_HiSparseMooncakePullConnector`；显式 `MooncakePullConnector` 保持普通 Pull（L38-L64）。
2. **HMA**：要求所有子连接器都支持 HMA，否则断言失败（L150-L153）。
3. **共享 buffer 的槽位释放**：把 producer 连接器（如 Push/Layerwise）作为 `_layerwise_slot_release_providers`，其它连接器（如 AscendStore）作为 sink；`save_kv_layer` 分两阶段执行，保证 provider 先关闭 gate，sibling 再发布复用（L230-L256、L329-L341）。
4. **HiSparse + AscendStore 共置**：强制 `kv_both`、单节点、仅这两个子连接器，并按 AscendStore→HiSparse 顺序 shutdown（L97-L141、L258-L268）。
5. **统计/指标别名**：把 `_HiSparseMooncakePullConnector` 的 stats 合并到 `MooncakeConnectorV2` 名下（L66-L95）。
6. **DSpark prefix cache**：选择唯一能同时恢复 target/draft 的 store（L216-L228）。

---

## 5. KV Pool（AscendStore）详解

### 5.1 类层次

```mermaid
classDiagram
    class AscendStoreConnector
    class BaseKVPoolScheduler
    class KVPoolScheduler
    class LayerwiseKVPoolScheduler
    class BaseKVPoolWorker
    class KVPoolWorker
    class LayerwiseKVPoolWorker
    class KVTransferThread
    class KVCacheStoreSendingThread
    class KVCacheStoreRecvingThread
    class KVCacheStoreLayerSendingThread
    class KVCacheStoreLayerRecvingThread
    class Backend
    class MooncakeBackend
    class MemcacheBackend
    class YuanrongBackend

    AscendStoreConnector --> BaseKVPoolScheduler : SCHEDULER
    AscendStoreConnector --> BaseKVPoolWorker : WORKER
    BaseKVPoolScheduler <|-- KVPoolScheduler
    BaseKVPoolScheduler <|-- LayerwiseKVPoolScheduler
    BaseKVPoolWorker <|-- KVPoolWorker
    BaseKVPoolWorker <|-- LayerwiseKVPoolWorker
    KVTransferThread <|-- KVCacheStoreSendingThread
    KVTransferThread <|-- KVCacheStoreRecvingThread
    KVTransferThread <|-- KVCacheStoreLayerSendingThread
    KVTransferThread <|-- KVCacheStoreLayerRecvingThread
    Backend <|-- MooncakeBackend
    Backend <|-- MemcacheBackend
    Backend <|-- YuanrongBackend
    BaseKVPoolWorker --> Backend
```

- `AscendStoreConnector` 按 `role` 和 `use_layerwise` 选择实现（[ascend_store_connector.py L239-L250](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L239-L250)）。
- 整块模式：`KVPoolScheduler` + `KVPoolWorker`；逐层模式：`LayerwiseKVPoolScheduler` + `LayerwiseKVPoolWorker`。
- 非 layerwise 且 `rank==0` 时，worker 启动 `LookupKeyServer`，供 scheduler 通过 IPC 查询池。

### 5.2 Scheduler 侧：命中查询与准入

1. `get_num_new_matched_tokens`（[pool_scheduler.py L272-L368](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L272-L368)）：
   - 清掉旧 `LoadSpec`；
   - `_lookup_external_hit_tokens` → `LookupKeyClient.lookup`（ZMQ REQ，[lookup_key.py L76-L107](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/lookup_key.py#L76-L107)）；
   - rank0 worker 的 `LookupKeyServer` 收到请求后调用 `pool_worker.lookup_scheduler`，内部走 `AscendStoreCoordinator` / `m_store.exists`；
   - 根据 EAGLE、末尾 block、压缩组粒度做裁剪；
   - 写入 `LoadSpec(vllm_cached_tokens, kvpool_cached_tokens, can_load, ...)`。
2. `update_state_after_alloc`（L395-L452）：记录 `_unfinished_requests`；有 `LoadSpec` 时校验 token 数并置 `can_load=True`，异步加载加入 `_async_loading_req_ids`。
3. `build_connector_meta`（L673-L786）：
   - 清理 finished / preempted；
   - 对 new / cached / 未调度但待异步加载的请求分别生成 `ReqMeta`（`ReqMeta.from_request_tracker`）；
   - 非 layerwise 还处理 boundary-state offload、当前 save block ids；
   - 逐条 `retain_blocks_for_save`。
4. `request_finished` 基类恒返回 `(False, None)`，**不靠 connector 延迟释放**；延迟由 `InFlightSaveBlockTracker` 钉住 block，等所有 worker 的 `completed_events` 达到 quorum 后释放（[in_flight_save_blocks.py L9-L69](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/in_flight_save_blocks.py#L9-L69)）。

### 5.3 Worker 侧：注册、加载、保存

- `register_kv_caches`（[pool_worker.py L766-L915](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L766-L915)）：
  - 计算每层 `block_len/block_stride`、group 元数据、`group_layer_cache_entry_offsets`；
  - KVPP 时按 owner 过滤；
  - `token_database.set_group_buffers(...)` 绑定 key/地址生成器；
  - `m_store.register_buffer(BufferDescriptor...)` 注册 Host/Device 区间；
  - 启动发送/接收线程。
- 线程：
  - `KVCacheStoreSendingThread`（`can_put` 时）；
  - `KVCacheStoreRecvingThread`（`load_async` 时）；
  - layerwise 额外启动 `KVCacheStoreLayerSendingThread` / `KVCacheStoreLayerRecvingThread`。
- `start_load_kv`：
  - 逐请求取 `LoadSpec`；
  - `load_async` 时投递到接收线程，否则同步拼 key/addr/size 并 `m_store.get`；
  - 失败记录 invalid block / failed request。
- `wait_for_save`：
  - 新建 `torch.npu.Event` 记录写完成；
  - `send_thread.add_save_batch(requests)` 返回栅栏 `KVCacheStoreBatch`；
  - 下一个 step 的 `wait_for_previous_save` 轮询，避免覆盖。
- 发送线程 `_handle_stored_request`：
  - 处理 boundary puts；
  - 按 `store_mask` / saved offset / null block 过滤；
  - 按 TP/PCP/DCP 分片、去重；
  - `put` 后生成 `BlockStored` 事件。
- 接收线程：
  - `tp_mismatch` 走 `_load_kv_tp_mismatch`；
  - 否则拼 key、按 `load_masks` / tail boundary 过滤、`get`，最后 `set_finished_request`。

### 5.4 池化时序图

```mermaid
sequenceDiagram
    autonumber
    participant Core
    participant SS as AscendStore Scheduler
    participant LS as LookupKeyServer (rank0 worker)
    participant CW as Pool Worker
    participant ST as Send/Recv Thread
    participant BE as Mooncake/Memcache/Yuanrong

    Core->>SS: get_num_new_matched_tokens
    SS->>LS: LookupKeyClient.lookup (ZMQ IPC)
    LS->>CW: lookup_scheduler → coordinator/exists
    CW->>BE: exists(keys)
    BE-->>CW: exists 向量
    CW-->>LS: hit_length / tail boundaries
    LS-->>SS: StoreLookupResult
    SS-->>Core: (need_allocate, load_async)
    Core->>SS: update_state_after_alloc
    Core->>SS: build_connector_meta
    SS-->>Core: AscendConnectorMetadata(ReqMeta[])
    Core->>CW: start_load_kv(meta)
    CW->>ST: recv_thread.add_request 或同步 get
    ST->>BE: get(keys) / batch_get...
    BE-->>ST: 完成
    ST-->>CW: finished_requests
    Core->>CW: wait_for_save / save_kv_layer
    CW->>ST: add_save_batch / add_request
    ST->>BE: put / commit
    ST-->>CW: completed_events
    Core->>CW: get_finished
    CW-->>Core: done_recving / done_sending
    Core->>SS: update_connector_output(completed_events)
    SS->>SS: InFlightSaveBlockTracker.complete → 释放 block
```

### 5.5 Layerwise 模式

- `bind_connector_metadata` → `prepare_layerwise_step`（[layerwise/pool_worker.py L651-L678](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L651-L678)），把本 step 的请求、block table、save/load 任务准备好。
- `save_kv_layer` → `_submit_layer_save`，投递 `LayerTransferTask` 到 layer sending 线程；`wait_for_save` 只做收尾。
- `wait_for_layer_load` 按物理层推进，等待 `layer_load_finished_events[layer]`。
- 数据面有两种：
  - **block_key**：每层 `batch_copy_put`，最后一层 `batch_commit`，失败 `batch_revoke`（Mooncake）。
  - **gva**：`batch_alloc` 拿写 GVA、`batch_add_lease`，再 `batch_copy`（Memcache）。
- `LayerBatchBuilder` 把跨层不变的 block_ids/GVA 预计算成 `SharedBlockData`，`build_addrs` 只做逐层地址展开（[layerwise/kv_transfer.py L99-L207](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L99-L207)）。
- `cache_planner.LayerwiseCachePlanner` 用 `layerwise_num_shared_buffers` 规划多层共享同一块 backing，生成 `LayerwiseReuseLayout.prefetch_layer_map`，供 `AscendMultiConnector` 做槽位复用。

### 5.6 三个存储后端

| 维度 | Mooncake | Memcache | Yuanrong |
| --- | --- | --- | --- |
| 数据面 | `batch_put/get_from/into_multi_buffers` | GVA + `batch_copy_put/get` | `mset_d2h` / `mget_h2d` |
| layerwise | `block_key` | `gva` | 不支持 |
| Host/Device | 只支持 Device | 支持 Host/Device | 支持 Remote H2D |
| 租约 | 无显式租约 | `batch_add_lease/remove_lease` | 无 |
| 去重 | `requires_exists_before_put=True` | 需严格校验 get 结果 | `requires_exists_before_put=False` |
| 典型场景 | 默认、SSD offload | A3 HCCS / layerwise | openEuler 生态 / 多节点 |

后端选择在 `AscendStoreConnector.__init__` 中读取 `extra_config["backend"]`，并在 `backend/__init__.py` 注册表中解析。layerwise 数据面由 `Backend.layerwise_data_plane` 声明（`block_key` / `gva`）。

### 5.7 Key 设计与 TP/DCP mismatch

- `KeyMetadata`：`model_name / head_or_tp_rank / dcp_rank / pp_rank / kv_cache_group_id / cache_role / cache_family`（[metadata.py L133-L149](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metadata.py#L133-L149)）。
- `PoolKey.to_string()`：`model@dcp:..@head_or_tp_rank:..@pp_rank:..@group:..@cache_role:..@cache_family:..@hash`。
- `LayerPoolKey` 增加 `layer_id`；layerwise 线格式还追加 `@layout/@pcp_size/@pcp_rank/@dcp_size/@dcp_rank`，`make_hit_check_keys` 要求所有分片都存在才算命中。
- `TPMismatchInfo` / `infer_tp_mismatch_info` 处理 P/D TP 不等的 head 切分；`infer_dcp_mismatch_info` 处理 DCP 布局差异，layerwise 不一致直接报错。
- `AscendStoreCoordinator` 负责“HBM 命中 + 池命中”的最长前缀合并，支持 EAGLE 末块裁剪、Mamba/压缩组粒度、partial hash hits。

---

## 6. Offload、UCM 与 HiSparse

### 6.1 原生 Offloading（AscendOffloadingConnector）

- 注册层替换：`CPUOffloadingSpec → NPUOffloadingSpec`，`TieringOffloadingSpec → NPUTieringOffloadingSpec`（[npu.py L43-L160](../vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/npu.py#L43-L160)）。
- `AscendOffloadingConnectorWorker.register_kv_caches` 把 K/V 分离或 packed tensor 规范化为二维 int8 `[blocks, page_bytes]` 视图；SFA indexer 走 `hisparse_indexer_transfer_views`，Mamba 走 `_canonicalize_split_cache`（[offloading_connector.py L160-L340](../vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/offloading_connector.py#L160-L340)）。
- 传输由 `SingleDirectionNPUOffloadingHandler` 完成：维护 stream/event/buffer 池；D2H 前 `stream.wait_stream(current_stream)` 避免读到半写块；使用 `torch.npu.stream` + `torch.ops._C_ascend.swap_blocks_batch`（[cpu_npu.py L117-L300](../vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/cpu_npu.py#L117-L300)）。
- `NPUOffloadingWorker` 管理 pinned CPU / `SharedOffloadRegion`、mmap pin/unpin、`submit_store/submit_load`。

### 6.2 PreemptOffload

与普通 offload 的本质区别：**不查前缀缓存，只服务被抢占后重算的请求**。

1. `update_state_before_preempt` → `PreemptOffloadScheduler._create_preempt_state`：按 group 计算需保存 block（Mamba 仅最后 `1+num_spec_tokens` 块，滑窗补齐），尝试命中 CPU 块或新分配，写 `PreemptedRequestState(ready=False)`（[manager.py L304-L438](../vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/preempt_offload/manager.py#L304-L438)）。
2. `build_connector_meta` 生成 `store_event` / `load_event`。
3. Worker `handle_preemptions` 在 `_update_states` 前做**阻塞 D2H**，防止本步复用的 block 被覆盖；`start_load_kv` 提交 H2D；`wait_for_layer_load` 让 forward stream 等待 `load_stream`（[worker.py L258-L420](../vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/preempt_offload/worker.py#L258-L420)）。
4. 完成回报：worker `build_connector_worker_meta` 上报 `completed_store_events`；scheduler 累计到 `world_size` 后把块插入 hash 表并置 `ready=True`。
5. `request_finished` 在 ready 时释放 CPU 块，否则挂 `finished` 延迟清理。

```mermaid
flowchart TD
    A["请求被抢占"] --> B["update_state_before_preempt<br/>分配 CPU blocks / 生成 TransferMeta"]
    B --> C["worker.handle_preemptions<br/>阻塞 D2H，防止 block 复用覆盖"]
    C --> D["start_load_kv<br/>H2D 恢复"]
    D --> E["wait_for_layer_load<br/>forward stream 等待 load_stream"]
    E --> F["get_finished / completed_store_events"]
    F --> G["scheduler 累计 quorum → 置 ready → 释放 CPU 块"]
```

### 6.3 UCMConnectorV1

薄封装：构造时实例化外部 `ucm.integration.vllm.ucm_connector.UCMConnector`；普通钩子透传，_reserved hook_ 通过 `_get_ucm_delegate_for` 选择 dispatcher 自身或内部 `.connector`，再 `_call_ucm_reserved_hook` 调用（[connector.py L37-L333](../vllm_ascend/distributed/kv_transfer/kv_pool/ucm_connector/connector.py#L37-L333)）。能力完全取决于外部 UCM 库。

### 6.4 HiSparse

`HiSparseConnector` 继承上游 `CoreHiSparseConnector`（[connector.py L11](../vllm_ascend/hisparse/connector.py#L11)）。Scheduler 侧直接用父类；Worker 侧换成 `AscendHiSparseConnectorWorker`，原因是：

- 上游 Core V2 worker 假设 pageable CPU 池 / 原生 DMA；
- Ascend 用 `AscendHiSparseOffloadManager` 接管 shared MemFabric Host 区（TP0 为 writer）；
- `_init_dma` 注入 Ascend DMA 与 `RecycledGroupInvalidator`；
- `_restore_pages` 用 mapped registration 做 H2D；
- `_finish_previous_step` 跨 TP 同步 host 写完成。

约束：HiSparse 与 MemFabric `MooncakeConnectorV2` 组合时，HiSparse 必须排在前面；共置 AscendStore 时要求 `kv_both`、单节点、`eager_host_mirror=true`、`load_async=true`、`discard_partial_chunks=true`（[ascend_store_connector.py L186-L210](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L186-L210)）。

### 6.5 SparseKVOffload（SFA/DSA）

`SparseKVOffloadManager`（[sparse_kv_offload_manager.py L519-L2266](../vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L519-L2266)）在 Decode 侧维护：

- `Scene.SHARED` 主机池（仅 TP0 `alloc_size>0`）；
- `register_kv_caches` 校验 6 元组 `[k, v, k_cpu, v_cpu, topk_k, topk_v]`；
- `offload_new_kv` / `_offload_new_kv_on_current_stream`：decode 的 D2H；
- `dense_fill_copy_sfa_rows`：前缀回滚后按 block_table 从 Host 整行回填；
- `restore_copy_sfa_tails` / `copy_sfa_kv`：尾块 H2D；
- `prepare_fused_overlap_external_plan`：融合 LIM + Copy-SFA 的 overlap 规划。

集成点：

- `Mooncake SFA consumer` 把 manager 的主机 KV 包成 `MooncakeSFAHostKV`，只注册 device region（[mooncake_sfa/worker.py L619-L663](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_sfa/worker.py#L619-L663)）；
- `SfaRemoteD2HConnector` D 侧直接以 manager CPU 池为 MemFabric pull 目标（[sfa_pd_rd2h/worker.py L230-L240](../vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h/worker.py#L230-L240)）。

### 6.6 KVPP（非 Connector，但改变 KV 布局）

- 配置：`--additional-config '{"enable_kvpp": true}'`；`KVPPConfig.size = TP × PCP`（[ascend_config.py L68-L117](../vllm_ascend/ascend_config.py#L68-L117)）。
- 运行时：[`KVPPRuntime.create_from_kv_cache`](../vllm_ascend/worker/v2/kvpp.py#L39-L81) 为每个 owner rank 建立连续的 layer span，注入 `layerwise_kv_cache_hook`。
- 调度：[`KVPPScheduler`](../vllm_ascend/worker/v2/kvpp.py#L92-L120) 提前一层预取，通过 `BroadcastKVPPTransport` 广播给所有 rank。
- 兼容性：只支持非 hybrid MLA/SFA；DCP 不兼容；P/D 分离时只在 P 开启，D 必须关闭；支持 eager / PIECEWISE，不支持 full graph。

---

## 7. 关键数据结构、线程与通信

### 7.1 元数据

| 结构 | 位置 | 用途 |
| --- | --- | --- |
| `MooncakeTransferMetadata` | `kv_p2p/mooncake/metadata.py` | worker→scheduler 的 handshake：地址、stride、block 形状、组索引、DCP、indexer 复制因子 |
| `MooncakeTransferMetadataGroups` | 同上 | 按 PP/PCP/TP 组织后的完整拓扑 |
| `ReqMeta` | 同上 | Pull 请求：本地/远端 block ids、host/port、engine/request id |
| `PushSendReqMeta` | 同上 | Push 的 P 侧 chunk 快照 |
| `PoolKey` / `LayerPoolKey` | `kv_pool/ascend_store/metadata.py` | 池化 key：model/TP/DCP/PP/group/family/layer/hash |
| `LoadSpec` / `ReqMeta` | 同上 | 池化 load/save 计划 |
| `InFlightSaveBlockTracker` | `in_flight_save_blocks.py` | 保存中 block 的 pin/unpin 与 quorum 释放 |

### 7.2 线程模型

| 线程 | 所属 | 作用 |
| --- | --- | --- |
| `MooncakeMetadataThread` | P/D scheduler | ROUTER，响应 `get_meta_msg` |
| `MooncakeSchedulerSendingThread` | P scheduler | 延迟释放、接收 D 的 `DONE_RECVING` |
| `MooncakeSchedulerRecvingThread` | D scheduler | 发送 `DONE_RECVING` |
| `MooncakePullRecvingThread` | D worker | 批量 READ、地址分片 |
| `MooncakeHeartbeatThread` | D scheduler | 续租 P 侧 KV |
| `MooncakeDecodeListenerThread` | D worker (Push) | 接收 P 的 DONE |
| `KVCacheStoreSendingThread` | Pool worker | 池化 put |
| `KVCacheStoreRecvingThread` | Pool worker | 池化 get |
| `KVCacheStoreLayerSendingThread` | Layerwise pool | 逐层 put |
| `KVCacheStoreLayerRecvingThread` | Layerwise pool | 逐层 get |
| `LookupKeyServer` 线程 | rank0 pool worker | 响应 scheduler 的池查询 |
| `D2RHThread` | D2RH worker | 第一跳 P HBM→D DRAM |
| `HostListeningThread` | D2RH | 主机 staging 监听 |
| `SingleDirectionNPUOffloadingHandler` | Offload worker | stream/event 池 |

### 7.3 端口与通信

- Mooncake V2 worker handshake 端口：
  `handshake_port = kv_port + data_parallel_index * tp_size * pp_size * pcp_size + (pp_rank * pcp_size + pcp_rank) * tp_size + tp_rank`（[base_worker.py L368-L376](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py#L368-L376)）。
- Scheduler 控制端口紧随 worker 端口区间之后，避免冲突（[base_scheduler.py L419-L427](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py#L419-L427)）。
- Pool lookup 走 `ipc://{VLLM_RPC_BASE_PATH}/lookup_rpc_port_{port}_dp_rank{index}`（[lookup_key.py L40-L58](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/lookup_key.py#L40-L58)）。
- D2RH 端口：`D2RH_ZMQ_PORT_BASE=38100`，scheduler ready 端口 `38200`。

---

## 8. 现有约束与风险（代码/文档明确）

1. **新旧实现重复**：`mooncake_connector.py`（4545 行）、`mooncake_hybrid_connector.py`（2345 行）、`mooncake_layerwise_connector.py`（2304 行）、`mooncake_d2rh_connector.py`（2601 行）包含大量相似但已分叉的逻辑（`KVCacheRecvingThread`、地址分片、reformat）。维护成本高。
2. **recompute 回退不完整**：`kv_load_failure_policy=recompute` 尚不支持 hybrid attention 模型；池化 get 失败目前只记日志，可能影响该请求精度（`KV_Cache_Pool_Guide.md` 的 Limitations）。
3. **Push 的 P 抢占未支持**：`push_scheduler.py` 中有明确 TODO；当前假设 P 请求不被抢占。
4. **Push 失败恢复有限**：D 侧永久失联 P、late DONE/drain 恢复未实现，重复失败可能耗尽 D 的 KV block；metaserver HTTP 线程池与 P 完成耦合。
5. **D2RH 丢失 P 的恢复未实现**：主机 block 会一直 pin 住，直到请求结束或超时。
6. **功能互斥矩阵复杂**：KVPP × DCP、SparseKVOffload × 950、HiSparse × AscendStore × PD、PD + PP + PCP + DCP + TP 不等组合，均有硬编码校验；配置错误往往在启动期才暴露。
7. **端口冲突**：`lookup_rpc_port` 只隔离 IPC，不解决 Mooncake V1 handshake / V2 scheduler 控制端口的 TCP 冲突；DP index 不保证端口段不重叠。
8. **池对象布局兼容性**：strided MLA / 组件分段布局升级后，旧池对象不兼容，必须换 namespace 或失效化。
9. **指标覆盖有边界**：worker 侧轮询的连接器（`MooncakeConnector`、`AscendStoreConnector`）在 TP>1 时 `xfer_finished_total` 会按 TP rank 重复计数（[kv_transfer.py 指标注释](../vllm_ascend/observability/ms_metrics/handlers/kv_transfer.py#L18-L29)）。
10. **950/A5 与 sparse**：`SparseKVOffloadConfig` 明确 `is_950()` 报错；部分新硬件路径仍在验证。

---

## 9. 未来开发方向

以下按“优先级 × 可落地性”排序，均可直接对应到现有文件。

### 9.1 架构收敛：把 V1 旧实现迁移到 V2 结构化内核

**问题**：4 个旧版大文件与 V2 包功能重叠，bug 需要修多处。

**建议**：
- 以 `kv_p2p/mooncake/` 为唯一内核，把 `mooncake_connector.py` 中的 TP/PCP/DCP 分片、reformat、Mamba 处理抽成 `RoutingPlan` / `TransferLayout` 策略类；
- 把 `mooncake_hybrid_connector.py` 的 hybrid 逻辑并入 `base_worker` 的 group 处理；
- 把 `mooncake_layerwise_connector.py` 的 SFA C8 路径并入 `push_worker`；
- 把 `mooncake_d2rh_connector.py` 抽象成 `TwoHopTransport`（第一跳/第二跳可插拔）；
- 删除 `MooncakeConnectorStoreV1` 旧名与 `mooncake_rpc_port` 兼容层（代码中已标 deprecated）。

**收益**：减少重复代码、统一测试矩阵、降低新硬件适配成本。

### 9.2 失败语义与回退：从“记录日志”到“可恢复”

- 实现 `kv_load_failure_policy=recompute` 对 hybrid attention 的支持：按 group/block 粒度回滚，只失效失败 block，而不是整请求重算。
- 池化 `get` 失败：回退到“无池命中”并重新计算缺失 block；记录 `failed_recving` 到 scheduler，触发 `block_ids_with_load_errors` 路径。
- Push：补齐 P 抢占、请求级 transfer failure 上报、late DONE/drain 恢复、永久失联 P 的 block 回收；把 metaserver 的“接收元数据”与“P 完成”解耦（例如先 ACK 接收、后异步完成）。
- D2RH：增加丢失 P 的超时回收与 host block 释放。
- 统一 lease/timeout 配置：P/D 一致校验、可观测的过期原因。

### 9.3 性能：层间 overlap、零拷贝与批量地址

- **Layerwise 预取**：把 `layerwise_prefetch_layers` 推广到更多路径；将“保存完成”与“buffer 复用”解耦（已有 `wait_for_layer_reuse` / `supports_layerwise_buffer_reuse`，可扩展到 Pull、D2RH、Pool）。
- **批量地址接口**：Mooncake >= 0.3.14 的 `batch_transfer_sync_*_arrays` 已使用，继续减少 Python 侧 list 构造；合并相邻 page/component 描述符，减少 WRITE 次数。
- **零拷贝**：扩大 `_get_shared_page_metadata` / composite save 的适用范围；避免 MLA packed 布局的中间 reformat。
- **避免热路径同步**：遵守 AGENTS.md 的 `tensor.item()` 警告，用 NPU event 替代同步；把地址计算下沉到 worker 线程。
- **多流/SDMA**：在 A3/HCCS、950/UB 上优先使用 device_sdma / HIXL / FabricMem，减少 host 中转。

### 9.4 拓扑与模型覆盖：把“组合爆炸”变成“可验证矩阵”

- 支持更多 TP 不等组合（当前仅 P_tp > D_tp 且整除）；DCP 与 KVPP 的兼容；PP 与 PCP 的所有 stage/rank 映射。
- 混合注意力：Mamba/RecoverSSM、SlidingWindow、压缩 KV（DSv4/GLM-5）、SFA C8、DSpark 的组合。
- 统一 `KVPP` 与各连接器的 layer ownership 语义，避免 `map_kvpp_layers_to_owners` 在多处重复。
- 为每个组合生成配置校验器（启动期 fail-fast），并提供“支持矩阵”文档/CI。

### 9.5 池化：多级存储与生命周期

- 完善 Mooncake SSD offload / prefetch、Memcache L2/L3、Yuanrong Remote H2D 的容量与 QoS 策略；
- 池 key 增加布局版本/量化格式/namespace 版本，避免跨版本复用错误；
- 强化 `AscendStoreCoordinator` 对 partial hash hits、EAGLE、Mamba/压缩组的统一处理；
- 池化与 PD、KVPP、HiSparse 的保存/加载顺序继续收敛到 `AscendMultiConnector` 的槽位释放框架。

### 9.6 可观测性

- 补齐 scheduler 聚合视角的指标：transfer bytes、latency、queue depth、hit ratio、per-connector failure reason；
- 修复 TP>1 时 worker 侧计数重复的问题（把计数上移到 scheduler 聚合层）；
- 增加 trace/事件：`BlockStored` quorum、lease 续约、DONE/drain 时序；
- 把 `ms_metrics/config/kv_transfer_metrics.yaml` 与连接器实现绑定，避免新增连接器无指标。

### 9.7 测试与工程化

- 建立连接器 × 模型 × 拓扑 × cache layout 的矩阵测试；重点覆盖：不等 TP、PP/PCP/DCP、hybrid、SFA、KVPP、HiSparse。
- 故障注入：网络丢包/超时、P 重启、D 取消、metaserver 失败、池 put/get 失败、block 耗尽。
- 扩大 CPU UT：现有 `tests/ut/kv_offload/mooncake_v2/` 已覆盖 Push/Pull 大部分逻辑，可继续补齐 D2RH/SFA/offload。
- 每个用户可见变更补 release note（AGENTS.md 要求）。

### 9.8 上游对齐

- 跟踪 vLLM `KVConnectorBase_V1` / `SupportsHMA` / MRv2 的接口演进，尽量把通用钩子（`get_transfer_results`、`supports_layerwise_buffer_reuse`、`on_kv_cache_written`）贡献上游，减少 `vllm_ascend/patch/`。
- 与 Mooncake / MemFabric / HIXL / Yuanrong 的接口版本做能力探测（现有 `_mooncake_setup_supports_ssd_offload` 是良好范例），避免硬编码版本判断。

---

## 10. 建议阅读路径

1. 先看注册与门面：`distributed/kv_transfer/__init__.py` → `kv_p2p/mooncake/connector.py` → `ascend_multi_connector.py`。
2. 再看 Pull：`base_scheduler.py` → `pull_scheduler.py` → `base_worker.py` → `pull_worker.py`。
3. 然后 Push：`push_scheduler.py` → `push_worker.py`。
4. 池化：`ascend_store_connector.py` → `pool_scheduler.py` → `pool_worker.py` → `kv_transfer.py` → `metadata.py` → `coordinator.py` → `backend/`。
5. 卸载：`kv_offload/native/offloading_connector.py` → `cpu_npu.py` → `preempt_offload/manager.py` → `worker.py`。
6. 特殊路径：`hisparse/connector.py` → `hisparse/worker.py` → `sparse_kv_offload_manager.py` → `worker/v2/kvpp.py`。
7. 最后对照文档：`docs/source/developer_guide/Design_Documents/disaggregated_prefill.md`、`KV_Cache_Pool_Guide.md`、`kvpp.md`、`layerwise_and_sparse_kv_cache_offloading.md`。

---

## 11. 附：一句话总结

vLLM-Ascend 的 KV Connector 已经形成“**PD P2P + KV Pool + Offload + 稀疏/层并行**”四象限，核心竞争力在 Ascend 硬件上的批量地址计算、层间 overlap、MemFabric/Mooncake 双传输与多级池化；当前主要技术债是**旧版单体实现与新 V2 内核并存、失败恢复语义不完整、组合矩阵过大**。下一步最值得投入的是：统一 V2 内核、补齐 recompute/抢占/失联恢复、把层间 overlap 和零拷贝推广到所有路径，并建立可验证的拓扑/模型/后端矩阵。
