# vLLM-Ascend KV Connector 深度分析

> - 代码基线：`c8d1448dc`（2026-12-07，`/Users/cyc/openEuler/AI-infra/vllm-ascend`）
> - 分析范围：`vllm_ascend/distributed/kv_transfer/**`、`vllm_ascend/hisparse/**`、`vllm_ascend/worker/v2/kvpp.py`。
> - 讲解结构：每个模块按“功能与设计目标 → 执行流程 → 代码实现”三段展开。
> - 行号说明：链接行号基于上述基线；后续阅读注释提交可能造成偏移，以符号名为准。

这份文档按 **“功能 → 流程 → 代码”** 的三段式拆解 vLLM-Ascend 的 KV Connector：先回答每个模块为什么存在、设计目标是什么；再沿一次请求的路径把角色与状态变化串起来；最后落到类、线程与关键方法。你可以先按第 01 章建立全局图景；术语表放在第 14 章，正文中的术语链接可直接跳转。

## 关键结论速览

- **四象限连接器族**（01 / 架构）：P2P [PD 分离](#term-pd)、KV Pool 池化、单机 [Offload](#term-offload)、特殊路径（HiSparse / SparseKV / [KVPP](#term-kvpp)）共同组成，不是单一 Connector。
- **Pull 与 Push 是两条主轴**（02 / 数据流）：Pull 由 D 主动 READ，P 延迟释放；Push 由 D 先分配、P 按层 WRITE。V2 用同一内核按配置选择。
- **AscendStore 统一三后端**（03 / 池化）：Mooncake / [Memcache](#term-stores) / Yuanrong 通过 Backend 抽象接入；整块与 [layerwise](#term-layerwise) 两套 scheduler/worker。
- **旧实现重复、恢复语义不足**（04 / 技术债）：4 个旧版大文件与 V2 内核分叉；recompute、Push 抢占、永久失联 P 恢复仍是 TODO。

## 01 设计总览

> **阅读约定 · 每个模块的三段式**
>
> 从第 04 章起，每个模块都按同一结构展开：**① 功能与设计目标**回答“它解决什么问题、为什么这样设计、代价是什么”；**② 执行流程**沿一次请求把角色、时序与状态变化串起来；**③ 代码实现**再落到类、线程、关键方法与数据结构的对应关系。
>
> 这样你可以先判断模块是否与你的问题相关，再决定是否跟流程，最后只读对应代码，而不必从头到尾啃完所有文件。

> **怎么读这篇文档**
>
> **只想了解全貌**：读“关键结论速览” + 第 01 章 + 第 11 章。**要改代码**：先看第 03 章建立生命周期，再按第 04/05/06 章对应到具体文件。**要排查线上问题**：直接看第 07 章（线程/端口）和第 08 章（约束与风险）。每章开头的“先建立直觉”卡片给的是不看代码也能懂的版本，后面的内容才进入实现细节。

> **先建立直觉**
>
> 把推理引擎看成一个工厂：**[Prefill](#term-pd)** 是通读资料、做第一遍笔记的工序，**Decode** 是照着笔记逐字写答案的工序，而 **[KV Cache](#term-kv-cache)** 就是那份笔记。KV Connector 不负责算，它只负责**让笔记在正确的时间出现在正确的显存里**：递给另一个实例（P2P）、放进共享图书馆（KV Pool）、或者收进抽屉与仓库（[Offload](#term-offload)）。
>
> 这个定位决定了它的设计目标不止“搬得快”一项，而是四件事同时成立：调度不能被搬运阻塞、地址计算要适配昇腾的并行切分、数据释放必须等所有读者确认、后端与硬件要能替换。本章先给全景，再把“配置如何变成实例”的装配流程走一遍，最后落到注册代码。

### 1.1 功能与设计目标

vLLM-Ascend 的 KV Connector 是一套**按数据面场景分层的连接器族**，而不是单个连接器。它们都实现上游 vLLM 的 `KVConnectorBase_V1`（部分实现 `SupportsHMA`），由 `KVConnectorFactory` 按配置名创建。按“KV 从哪里来、要到哪里去”，可以分成四条主线：

| 主线 | 解决的问题 | 代表实现 | 数据面 |
| --- | --- | --- | --- |
| **P2P / [PD 分离](#term-pd)** | Prefill 与 Decode 分实例部署，KV 从 P 传到 D | `MooncakeConnectorV1`、`MooncakeConnectorV2`（Pull/Push）、`MooncakeLayerwiseConnector`、`MooncakeD2RHConnectorV1`、`SfaRemoteD2HConnector` | [Mooncake TransferEngine](#term-mooncake-te)（[HCCS](#term-links)/RoCE/UBoE）、[MemFabric](#term-memfabric) |
| **KV Pool 池化** | 把 KV 放进跨节点共享池，做全局[前缀复用](#term-prefix-kv) | `AscendStoreConnector`（Mooncake/[Memcache](#term-stores)/Yuanrong 后端）、`MooncakeConnectorStoreV1`（旧名） | Mooncake Store、Memcache、Yuanrong Datasystem |
| **单机[卸载](#term-offload)** | [HBM](#term-storage-tiers)→CPU/SSD 下沉、抢占恢复、外部 [UCM](#term-ucm) | `OffloadingConnector`、`PreemptOffloadConnector`、`UCMConnector` | torch_npu stream + batched memcpy、MemFabric、共享内存 |
| **特殊路径** | [稀疏注意力](#term-sfa-dsa)的主机镜像、稀疏 KV 冷热分层、层并行 KV | `HiSparseConnector`、`SparseKVOffloadManager`、`KVPP` | 共享 Host 池、SFA [Copy-SFA](#term-copy-sfa)、广播传输 |

如果只看接口，这些连接器都长一个样；真正把它们区分开的是**控制面**与**数据面**的组合：

- **控制面**回答“谁有权读、读完没有、什么时候能释放”。它由 [scheduler 侧](#term-scheduler-worker)钩子、元数据线程、[lease](#term-lease)/心跳、完成 ACK 组成。
- **数据面**回答“地址怎么算、用哪条链路搬、如何与计算 overlap”。它由 worker 侧注册、常驻线程、TransferEngine 或 NPU stream 组成。

后面每一章的模块讲解都会沿这两条线展开：先讲它要解决什么问题、付出了什么代价，再沿一次请求把控制面与数据面串起来，最后落到具体类与线程。

| 目标 | 做法 | 代价 / 边界 |
| --- | --- | --- |
| **调度不被阻塞** | scheduler 只做准入与元数据；地址计算、批量读写放进 worker 常驻线程 | 线程间状态同步复杂；失败只能异步回报 |
| **布局无关** | 注册时把 K/V、[MLA](#term-mla) latent、[Mamba](#term-mamba) state 统一成“基址 + 块长 + [步长](#term-stride)”的描述符 | 描述符必须与并行切分、[DCP](#term-dcp)、[indexer](#term-indexer) 复制因子严格对齐 |
| **安全释放** | 延迟释放、lease 心跳、DONE 回执、保存中的 [block](#term-block-page) 用 [quorum](#term-quorum) 钉住 | 租约配置必须 P/D 一致；失联恢复仍不完整 |
| **硬件/后端可替换** | Mooncake TE 与 MemFabric 统一封装；AscendStore 用 Backend 抽象接入三种存储 | 不同后端能力不一致（Host/Device、[layerwise](#term-layerwise)、租约） |
| **可组合** | `AscendMultiConnector` 负责子连接器选择、[HMA](#term-hma) 校验、槽位释放与统计别名 | 组合矩阵大，很多约束只能在启动期校验 |

### 1.2 从配置到实例：装配流程

Connector 的生命周期从引擎启动开始，而不是从第一个请求开始。理解装配顺序很重要：它决定了端口、线程、内存区间和元数据在什么时候就绪，也解释了为什么很多配置错误会在启动期直接报错。

```mermaid
flowchart TB
    CFG["--kv-transfer-config<br/>kv_connector / kv_role / extra_config"] --> INIT["vllm_ascend.register_connector()"]
    INIT --> FACTORY["KVConnectorFactory<br/>OffloadingSpecFactory"]
    FACTORY --> CONN["Connector 门面<br/>按 role 创建 scheduler / worker"]
    CONN --> SCH["Scheduler 侧<br/>准入、元数据、释放"]
    CONN --> WRK["Worker 侧<br/>注册、搬运、完成"]
    WRK --> THR["常驻线程<br/>metadata / send / recv / heartbeat"]
    THR --> TE["传输引擎<br/>Mooncake TE / MemFabric / NPU stream"]
    SCH -. "控制消息（ZMQ / IPC / metaserver）" .-> THR
          
```

*图 1 · 从配置到运行实例的装配链路*

1. **注册期**：`vllm_ascend` 包导入时调用 `register_connector()`，把 Ascend 的实现写入 vLLM 的工厂注册表；同时替换 [offload](#term-offload) spec 与 `MultiConnector`。
2. **实例化期**：引擎读取 `kv_transfer_config`，工厂按 `kv_connector` 找到门面类，再按 `kv_role`（producer / consumer / both）创建 scheduler 或 worker 对象。门面本身通常很薄，真正的逻辑在 `connector_scheduler` / `connector_worker` 里。
3. **注册期（worker）**：worker 执行 `register_kv_caches`，计算每层地址描述符、注册内存区间、启动常驻线程，并生成 [handshake](#term-handshake) 元数据。此时“怎么搬”已经确定。
4. **运行期**：scheduler 在每一步生成 metadata，worker 在 `bind_connector_metadata` 后启动 load/save；完成结果通过 `get_finished` / `get_transfer_results` 回到 scheduler，触发延迟释放或失败处理。

### 1.3 代码实现：注册表与工厂改写

入口在 [vllm_ascend/__init__.py L78-L91](../vllm_ascend/__init__.py#L78-L91)，实际注册在 [distributed/kv_transfer/__init__.py L57-L166](../vllm_ascend/distributed/kv_transfer/__init__.py#L57-L166)。这里有三类动作，目的各不相同：

| 动作 | 代码位置 | 目的 |
| --- | --- | --- |
| 替换 [offload](#term-offload) spec | [__init__.py L61-L72](../vllm_ascend/distributed/kv_transfer/__init__.py#L61-L72) | `CPUOffloadingSpec → NPUOffloadingSpec`、`TieringOffloadingSpec → NPUTieringOffloadingSpec`，让 [worker 侧](#term-scheduler-worker)走 NPU stream 与批量 memcpy |
| 替换 `MultiConnector` | [__init__.py L75-L79](../vllm_ascend/distributed/kv_transfer/__init__.py#L75-L79) | 用 `AscendMultiConnector` 接管组合语义（[HMA](#term-hma)、槽位释放、HiSparse 生命周期） |
| 接管 `HiSparseConnector` | [__init__.py L81-L84](../vllm_ascend/distributed/kv_transfer/__init__.py#L81-L84) | 用 `override=True` 覆盖上游实现，并额外注册类名别名 |
| 按配置名注册连接器 | [__init__.py L86-L166](../vllm_ascend/distributed/kv_transfer/__init__.py#L86-L166) | 建立“配置名 → 模块 / 类”的映射，供工厂按需加载 |

其中 `_register_with_class_name_alias` 的存在值得单独说明。vLLM 的 `MultiConnector` 用 `__class__.__name__` 聚合各子连接器的统计，而工厂默认按 `kv_connector` 配置名索引。如果只注册配置名（例如 `MooncakeConnectorV2`），统计重建时就找不到同名类，直接抛 `ValueError`。因此注册函数会同时写入类名别名（[__init__.py L22-L54](../vllm_ascend/distributed/kv_transfer/__init__.py#L22-L54)）。

> **为什么注册顺序也有讲究**
>
> `override=True` 只用于“Ascend 明确要接管上游同名连接器”的场景（如 `OffloadingConnector`、`HiSparseConnector`）；其余 Ascend 自有连接器走普通注册。顺序上先替换 spec/factory，再注册具体连接器，保证运行期解析时看到的是一张完整的表。

## 02 代码文件结构

这套子系统约 5 万行代码，但结构并不复杂：**一个注册入口、一组 P2P 实现、一组池化/[卸载](#term-offload)实现、一套传输与工具**。读代码前先建立这张地图，后面看到某个类时，能立刻判断它是“内核”还是“兼容层”。

```text
kv_transfer/
├── __init__.py                         # 注册总入口
├── ascend_multi_connector.py           # 组合语义：选择 / HMA / 槽位释放 / shutdown
├── kv_p2p/                             # ---------- PD 分离 / 点对点 ----------
│   ├── mooncake_connector.py           # 旧版 V1 单体实现
│   ├── mooncake_hybrid_connector.py    # 旧版混合注意力
│   ├── mooncake_layerwise_connector.py # 旧版层推
│   ├── mooncake_d2rh_connector.py      # 两跳：P HBM → D DRAM → D HBM
│   ├── hisparse_pd.py                  # HiSparse 与 MemFabric 的 PD 适配
│   ├── mooncake/                       # V2 结构化实现（推荐）
│   │   ├── connector.py                # Pull / Push / V2 门面
│   │   ├── metadata.py                 # handshake / ReqMeta / PushSendReqMeta
│   │   ├── base_scheduler.py           # 元数据线程 + 调度器基类
│   │   ├── pull_scheduler.py           # Pull 调度器
│   │   ├── pull_worker.py              # Pull worker + 接收线程
│   │   ├── push_scheduler.py           # Push 调度器 + D 元数据服务
│   │   ├── push_worker.py              # Push worker + 逐层 WRITE / DONE
│   │   ├── base_worker.py              # KV 注册 + handshake + 公共 worker
│   │   ├── transport.py                # MemFabric 传输适配
│   │   ├── heartbeat.py                # D 侧 lease 心跳
│   │   ├── stats.py                    # 统计与 Prometheus 指标
│   │   └── utils.py                    # metaserver 客户端 / ZMQ 工具
│   ├── mooncake_sfa/                   # SFA/DSA 稀疏 KV 的 V2 扩展
│   └── sfa_pd_rd2h/                    # SFA Remote D2H（独立 MemFabric 协议）
├── kv_pool/                            # ---------- 池化 / 卸载 ----------
│   ├── ascend_store/                   # KV Pool（三后端）
│   │   ├── ascend_store_connector.py   # 连接器门面
│   │   ├── pool_scheduler.py           # 整块池化调度器
│   │   ├── pool_worker.py              # 整块池化 worker
│   │   ├── kv_transfer.py              # 发送 / 接收线程
│   │   ├── metadata.py                 # PoolKey / ReqMeta / LoadSpec
│   │   ├── coordinator.py              # HBM + 池的最长前缀命中
│   │   ├── lookup_key.py               # scheduler ↔ worker 的 ZMQ lookup RPC
│   │   ├── in_flight_save_blocks.py    # 保存中 block 的钉住 / 释放
│   │   ├── backend/                    # mooncake / memcache / yuanrong
│   │   └── layerwise/                  # 逐层池化
│   ├── kv_offload/
│   │   ├── native/                     # 上游 OffloadingConnector 的 NPU 版本
│   │   └── preempt_offload/            # 抢占式卸载
│   └── ucm_connector/                  # 外部 UCM 透传
├── sparse_kv_offload/                  # SFA/DSA 稀疏 KV 主机池
└── utils/
    ├── mooncake_transfer_engine.py     # GlobalTE 进程单例
    ├── memfabric_transfer_engine.py    # GlobalMemfabricTE
    └── utils.py                        # TP/PCP/DCP 映射、注册区间、QoS
```

### 2.1 连接器目录（配置名 → 类）

这张表建议先收藏：看日志或配置时，先确认 `kv_connector` 字符串对应哪个门面，再去读它的 scheduler / worker。

| `kv_connector` | 类 | 模块 | 典型场景 |
| --- | --- | --- | --- |
| `MooncakeConnectorV1` | `MooncakeConnector` | `kv_p2p/mooncake_connector.py` | 旧版 Pull [PD](#term-pd)，兼容存量部署 |
| `MooncakeConnectorV2` | `MooncakeSFACompatibleConnector`（默认转 Pull/Push） | `kv_p2p/mooncake_sfa/connector.py` | 推荐的新版 Pull；`use_layerwise=true` 转 Push |
| `MooncakePullConnector` | 同上，强制 Pull | 同上 | 显式 Pull |
| `MooncakePushConnector` | `MooncakePushConnector` | `kv_p2p/mooncake/connector.py` | 层推 PD |
| `MooncakeHybridConnector` | `MooncakeConnector` | `kv_p2p/mooncake_hybrid_connector.py` | 旧版混合注意力 |
| `MooncakeLayerwiseConnector` | `MooncakeLayerwiseConnector` | `kv_p2p/mooncake_layerwise_connector.py` | 旧版层推（含 [SFA](#term-sfa-dsa) [C8](#term-c8)） |
| `MooncakeD2RHConnectorV1` | `MooncakeD2RHConnectorV1` | `kv_p2p/mooncake_d2rh_connector.py` | 两级搬运，P 先释放 |
| `SfaRemoteD2HConnector` | `SfaRemoteD2HConnector` | `kv_p2p/sfa_pd_rd2h/connector.py` | SFA Decode [offload](#term-offload)（[MemFabric](#term-memfabric)） |
| `AscendStoreConnector` / `MooncakeConnectorStoreV1` | `AscendStoreConnector` | `kv_pool/ascend_store/ascend_store_connector.py` | KV Pool（三后端） |
| `OffloadingConnector` | `AscendOffloadingConnector` | `kv_pool/kv_offload/native/offloading_connector.py` | CPU/Tiering offload |
| `PreemptOffloadConnector` | `PreemptOffloadConnectorV1` | `kv_pool/kv_offload/preempt_offload/` | 抢占请求重算缓存 |
| `UCMConnector` | `UCMConnectorV1` | `kv_pool/ucm_connector/connector.py` | 外部 [UCM](#term-ucm) |
| `HiSparseConnector` | `HiSparseConnector` | `vllm_ascend/hisparse/connector.py` | 稀疏注意力 Host 镜像 |
| `MultiConnector` | `AscendMultiConnector` | `kv_transfer/ascend_multi_connector.py` | 组合多个连接器 |

需要特别说明 `MooncakeConnectorV2`：它注册的类名是 `MooncakeSFACompatibleConnector`，但这个类只是一个**兼容门面**。普通部署下 `__new__` 会直接返回 `MooncakeConnectorV2` 或 `MooncakePullConnector`；只有开启 `sparse_kv_offload_config.enabled` 时，才会切到 SFA 专用的 scheduler/worker，并禁止 `use_layerwise`（[mooncake_sfa/connector.py L30-L70](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_sfa/connector.py#L30-L70)）。因此不要把“注册名”误读成“只在 SFA 场景启用”。

### 2.2 三条纵向阅读线

无论读哪个连接器，都可以沿这三条线往下钻；它们在同一模块里是相互咬合的，而不是三套独立代码。

| 纵线 | 关注点 | P2P 示例 | Pool 示例 |
| --- | --- | --- | --- |
| **控制面** | 谁发起、如何协商、何时释放 | `pull_scheduler.py` / `push_scheduler.py` / `heartbeat.py` | `pool_scheduler.py` / `lookup_key.py` / `in_flight_save_blocks.py` |
| **数据面** | 地址怎么算、线程怎么跑、如何完成 | `base_worker.py` / `pull_worker.py` / `push_worker.py` | `pool_worker.py` / `kv_transfer.py` / `layerwise/` |
| **传输/存储** | 用哪条链路、哪个后端、什么协议 | `utils/mooncake_transfer_engine.py` / `memfabric_transfer_engine.py` | `backend/`（Mooncake / [Memcache](#term-stores) / Yuanrong） |

## 03 接口与通用生命周期

vLLM 只认识一组固定的钩子；Ascend 的所有连接器都长在这组钩子上。理解钩子的调用顺序、返回值语义，以及“谁在等谁”，后面的模块就只是填空。

### 3.1 功能与设计目标：为什么切成两半

vLLM V1 把连接器调用分成 **[scheduler-side](#term-scheduler-worker)** 与 **worker-side** 两半，原因不是代码整洁，而是性能：scheduler 是单线程的调度循环，任何阻塞都会放大成尾延迟；而 KV 搬运天然是慢操作（跨节点、DMA、存储 IO）。把“决策”和“执行”拆开，scheduler 只回答**能不能复用、复用多少、何时释放**，worker 在独立线程里完成**怎么搬**。

| 侧 | 核心问题 | 典型动作 | 不能做的事 |
| --- | --- | --- | --- |
| **Scheduler** | 这一步要不要分配、分配多少、何时释放 | 查远端/池命中、记录请求状态、生成 metadata、累计完成事件 | 不能做批量读写、不能同步等待 DMA、不能做 `tensor.item()` |
| **Worker** | 数据从哪搬到哪、什么时候算搬完 | 注册 KV、计算地址、提交 READ/WRITE、[逐层](#term-layerwise) fence、回报完成/失败 | 不能改调度决策、不能阻塞 forward 主流程 |

### 3.2 执行流程：一次请求的完整生命周期

下面以一次“远端已有 KV”的请求为例，把钩子按时间顺序串起来。不同连接器可能跳过其中某些步骤（例如池化会把“远端”换成“池”），但骨架一致：**查询 → 分配 → 生成元数据 → 绑定 → 加载 → 前向 → 保存 → 回收 → 释放**。

```mermaid
sequenceDiagram
    autonumber
    participant Core as vLLM Core / Scheduler
    participant CS as Connector(Scheduler)
    participant CW as Connector(Worker)
    participant BE as 传输 / 存储后端

    Core->>CS: get_num_new_matched_tokens(req, computed)
    CS-->>Core: (num_external_tokens, load_async)
    Core->>CS: update_state_after_alloc(req, blocks, n)
    Core->>CS: build_connector_meta(scheduler_output)
    CS-->>Core: KVConnectorMetadata
    Core->>CW: bind_connector_metadata(meta)
    CW->>BE: start_load_kv（同步或投递线程）
    Core->>CW: wait_for_layer_load（逐层）
    Core->>CW: save_kv_layer / wait_for_save
    Core->>CW: get_finished / get_transfer_results
    CW-->>Core: finished_sending / finished_recving / failed
    Core->>CS: update_connector_output
    CS->>CS: 累计完成 → 触发释放或失败回退
          
```

*图 2 · 连接器的通用调用时序*

| 阶段 | 钩子 | 语义与返回值 |
| --- | --- | --- |
| **查询** | `get_num_new_matched_tokens` | 返回还可以从外部复用的 token 数，以及这次加载是否异步。返回 0 表示不走连接器。 |
| **分配后记录** | `update_state_after_alloc` | Core 已分配本地 [block](#term-block-page)；连接器记录“本地 block ↔ 远端元数据”的对应关系，必要时提前通知对端释放。 |
| **生成本步元数据** | `build_connector_meta` | 把本 step 要加载/保存的请求打包成 `KVConnectorMetadata`，交给 worker。 |
| **绑定** | `bind_connector_metadata` | worker 安装本 step 的 metadata；[layerwise](#term-layerwise) 路径会在这里准备逐层任务。 |
| **加载** | `start_load_kv` / `wait_for_layer_load` | 同步加载直接返回；异步加载投递到常驻线程，逐层路径在每层前等待对应 event。 |
| **保存** | `save_kv_layer` / `wait_for_save` | 逐层提交写任务；step 末等待所有写完成，并生成完成事件。 |
| **回收** | `get_finished` / `get_transfer_results` | 返回成功/失败的请求集合；`get_transfer_results` 还带 `failed_recving` 等细分结果。 |
| **释放/回退** | `request_finished` / `update_connector_output` | 决定 block 立即释放还是延迟释放；消费完成事件，达到 [quorum](#term-quorum) 后真正回收。 |

这里最关键的两个返回值是 `load_async` 与 `delay_free_blocks`：

- `load_async=True` 时，Core 不会等 KV 到位就继续调度；worker 必须在 `wait_for_layer_load` 或后续 step 把数据等到位。池化与 Pull 都用它来隐藏传输延迟。
- `delay_free_blocks=True` 时，Core 暂不释放本次请求的 block；连接器随后通过 `finished_sending`（或池化的 quorum）告诉 Core“可以释放了”。这是 P2P Pull 防止“P 已复用、D 还在读”的核心机制。

### 3.3 钩子契约与代码实现

下面两张表是阅读实现时的对照清单。注意：并非每个连接器都实现全部钩子；基类会给出安全默认值（例如池化基类的 `request_finished` 恒返回 `(False, None)`，释放交给 in-flight tracker）。

#### Scheduler 侧

| 方法 | 作用 | 典型实现 |
| --- | --- | --- |
| `get_num_new_matched_tokens` | 查询远端/池中可复用的 token 数，返回 `(tokens, load_async)` | Pull：`do_remote_prefill` 时返回整个 prompt；Pool：查 KV Pool |
| `update_state_after_alloc` | Core 分配 [block](#term-block-page) 后，记录本地 block / 远端元数据 | 记录 `_reqs_need_recv` 或 pool `LoadSpec` |
| `build_connector_meta` | 生成本 step 的 `KVConnectorMetadata` | `ReqMeta` / `PushSendReqMeta` / `AscendConnectorMetadata` |
| `request_finished` | 决定 block 立即释放还是延迟释放，并生成 `kv_transfer_params` | P 侧延迟释放；D 侧直接释放；Pool 恒不延迟 |
| `update_connector_output` | 消费 worker 聚合结果（完成/失败），回填 `finished_sending` | D 收到完成 → 通知 P 释放；Pool 累计 [quorum](#term-quorum) |
| `set_xfer_handshake_metadata(_pp_aware)` | 把 worker 注册的地址/端口交给 [scheduler 侧](#term-scheduler-worker)线程 | 启动 metadata [ROUTER](#term-router-dealer) 线程 |

#### Worker 侧

| 方法 | 作用 |
| --- | --- |
| `register_kv_caches` | 注册 KV tensor 的基址、[stride](#term-stride)、[block](#term-block-page) 数；启动传输线程 |
| `bind_connector_metadata` | 绑定本 step metadata；[layerwise](#term-layerwise) 路径在这里做 `prepare_layerwise_step` |
| `start_load_kv` | 启动 [H2D](#term-d2h-h2d) / 远端 READ |
| `wait_for_layer_load` | 逐层等待 load 完成，供 attention 使用 |
| `save_kv_layer` | 逐层保存/推送 |
| `wait_for_save` | step 末等待所有 save 完成 |
| `get_finished` / `get_transfer_results` | 返回 `finished_sending` / `finished_recving` / `failed_recving` |
| `get_block_ids_with_load_errors` | 返回加载失败的 block，供 recompute 回退 |

> **实现上的三条硬约束**
>
> **第一，scheduler 不能等 IO。** 所有可能阻塞的动作（ZMQ RPC、批量 READ、事件轮询）都必须在 worker 线程或 scheduler 的常驻控制线程里完成。**第二，完成必须是事件驱动。** 用 `torch.npu.Event` / `query()` / 完成队列，而不是在热路径里 `tensor.item()` 做同步。**第三，失败必须能回到 scheduler。** 即使只是记录日志，也要通过 `failed_recving` / `block_ids_with_load_errors` 让上层有机会回退，否则错误会静默变成精度问题。

## 04 P2P（PD 分离）详解

> **先建立直觉**
>
> **Pull 是消费者上门取货**：[Decode](#term-pd) 需要 KV 时，拿着地址主动去 Prefill 的显存里读；Prefill 收到“读完了”的回执才释放源 [block](#term-block-page)。**Push 是供货方送货上门**：Decode 先把自己的地址发布出去，Prefill 算完一层就往 Decode 写一层。
>
> 为什么要有两种方向？Pull 的控制链路短、D 侧掌握节奏，适合一次性搬大块；Push 能做到“算完第 i 层就传第 i 层”，层间 overlap 更好，但需要 D 提前分配并暴露地址，失败恢复也更复杂。V2 把两者放进同一套内核，用配置切换。

### 4.1 P2P 的核心问题与方向选择

[PD 分离](#term-pd)的动机很直接：Prefill 是算力密集型，Decode 是访存密集型，两者对硬件比例、并行策略、扩缩容的要求不同。拆开之后，P 算完的 KV 必须交给 D，否则 D 要重新 prefill 一遍。P2P Connector 要解决的就是这件事，并且要同时满足三个约束：**P 不能长期占着 KV 等 D**、**传输要能藏进计算**、**释放必须等 D 真正读完**。

| 维度 | Pull（D 主动读） | Push（P 主动写） |
| --- | --- | --- |
| **发起方** | Decode | Prefill |
| **控制面** | D 向 P 的 metadata [ROUTER](#term-router-dealer) 查询地址表 | D 把地址表发布到 [metaserver](#term-metaserver)，P 反查 |
| **数据面** | D 提交批量 READ：P [HBM](#term-storage-tiers) → D HBM | P 按层提交 WRITE：P HBM → D HBM |
| **释放时机** | P 延迟释放，收到 `DONE_RECVING` 后才放 | P 正常完成即可释放；取消请求延迟到 WRITE drain |
| **overlap 粒度** | 以请求/块为单位，适合大块批量 | 以层为单位，能贴住 prefill 的计算节奏 |
| **失败恢复** | [lease](#term-lease) + 心跳，失败仍会通知 P 释放，较成熟 | 请求级失败上报；永久失联 P 的恢复尚未实现 |

选择上可以先记一条经验规则：**追求实现简单、一次搬大块、P 可以多占一会儿显存，用 Pull；追求层间 overlap、愿意让 D 提前分配并暴露地址，用 Push。** 两者的门面都在 `kv_p2p/mooncake/connector.py`，共享 `MooncakeBaseConnector` 与 [handshake](#term-handshake) 元数据，所以切换成本主要是配置与拓扑约束，而不是重写调用方。

### 4.2 Mooncake Pull（V2，推荐路径）

#### ① 功能与设计目标

Pull 的职责是：**在 P 完成 [prefill](#term-pd) 之后，由 D 主动把 prompt 的 KV 从 P 的 [HBM](#term-storage-tiers) 读到自己的 HBM**。它要达成的目标不是“把数据搬过去”这么简单，而是三件事同时成立：

- **P 尽早释放**：P 的显存是稀缺资源，不能为了等 D 而长期保留整段 prompt KV。因此 P 在 `request_finished` 时延迟释放，等 D 的完成回执再真正回收。
- **带宽利用率高**：D 侧把多个请求、多个层、多个分片合并成批量 READ，避免一次只搬一个 [block](#term-block-page) 的往返开销。
- **释放安全**：D 周期续租，P 只在[租约](#term-lease)有效期内保留；即使 D 崩溃，P 也能在租约过期后回收。

设计上有一个关键选择：**P 不推送数据，只发布“地址表”**。P 的 worker 在 `register_kv_caches` 时把每层基址、块长、[stride](#term-stride)、group index、[DCP](#term-dcp) 分片标志、[indexer](#term-indexer) 复制因子打包成 `MooncakeTransferMetadata`，由 scheduler 的 metadata [ROUTER](#term-router-dealer) 对外提供。D 拿到地址表后，自己计算本地/远端 [TP](#term-tp)/[PP](#term-pp)/[PCP](#term-pcp)/DCP 的分片映射，再提交 READ。这样 P 的数据面完全被动，不需要为每个 D 维护发送状态。

#### ② 执行流程

一次 Pull 可以拆成“P 注册 → P 完成 [prefill](#term-pd) → 请求转到 D → D 准入 → D 拉取 → D 回执 → P 释放”七段。下面先把角色和数据流串起来，再逐段解释。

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
    DW->>P: GET_META(ZMQ) 取 handshake metadata
    P-->>DW: 地址 / stride / 端口 / 拓扑
    DW->>TE: batch READ（P HBM → D HBM）
    TE-->>DW: 完成
    DW-->>D: finished_recving
    D->>P: DONE_RECVING（scheduler→scheduler）
    P->>P: finished_sending → 释放 blocks
    D->>D: 继续 decode
          
```

*图 3 · Mooncake Pull 端到端时序*

1. **P 侧注册与发布。** P 的 worker 执行 `register_kv_caches`，把每层 KV 的地址描述符注册到 [TransferEngine](#term-mooncake-te)，并生成 `MooncakeTransferMetadata`。P 的 scheduler 在 `set_xfer_handshake_metadata` 后启动 `MooncakeSchedulerSendingThread`：它既是 metadata [ROUTER](#term-router-dealer)（响应 D 的 `get_meta_msg`），也负责延迟释放队列与 ACK 回执。
2. **P 完成 prefill。** 请求正常执行。到 `request_finished` 且状态为 `FINISHED_LENGTH_CAPPED` 时，P 计算需要传输的 prompt [block](#term-block-page)（含滑窗尾部裁剪、[Mamba](#term-mamba) 末块处理），返回 `delay_free_blocks=True`，并把 `remote_block_ids / remote_host / remote_port / remote_engine_id / remote_request_id / remote_kv_lease_duration` 写进 `kv_transfer_params`，交给 Proxy 转给 D。
3. **D 侧准入。** D 的 `get_num_new_matched_tokens` 看到 `do_remote_prefill=True`，返回 prompt 的 token 数；`update_state_after_alloc` 把请求、未哈希 block、完整 block、外部 token 数记入 `_reqs_need_recv`，并登记远端端点 `_reqs_recv_info`，供后续发 `DONE_RECVING` 使用。如果 `num_external_tokens == 0`，说明没有可加载的 KV，D 直接通知 P 释放，避免 P 白等。
4. **D 生成本步元数据。** `build_connector_meta` 把 `_reqs_need_recv` 里的条目转成 `ReqMeta`：本地 block、远端 block、P 的 host/port、engine/request id、prompt 长度等。worker 拿到后就知道“从哪里读、读多少、写到哪”。
5. **D worker 启动拉取。** `start_load_kv` 按 `remote_engine_id` 分组，把请求投递到 `MooncakePullRecvingThread`。接收线程先向 P 的 metadata ROUTER 发 `get_meta_msg`，缓存返回的地址表；然后根据本地与远端的 [TP](#term-tp)/[PP](#term-pp)/[PCP](#term-pcp)/[DCP](#term-dcp) 拓扑计算分片与地址。
6. **提交批量 READ 并回报。** 接收线程把本批请求的地址/长度拼成数组，调用 `global_te`（Mooncake TransferEngine）提交 READ。完成后把成功/失败写入 `finished_requests`，由 `get_transfer_results` 返回给 D scheduler。
7. **D 回执，P 释放。** D scheduler 的 `update_connector_output` 收到聚合后的 `finished_recving` 后，通过 `MooncakeSchedulerRecvingThread` 向 P 发送 `DONE_RECVING`；P 的 sending thread 收到 ACK 后放进 `finished_sending`，vLLM 走标准延迟释放流程。D 则继续 decode。

这条流程里有两个容易被忽略的“旁路”：

- **零外部 token**：D 查到的 prompt 全部已在本地命中，不需要读 P；此时仍要通知 P 释放，否则 P 的 block 会被一直钉住。
- **失败/取消**：即使 READ 失败或请求被取消，D 也会发完成通知（并记录 `failed_recving`）；P 释放 block，D 通过 `get_block_ids_with_load_errors` 走 recompute 回退。这个设计优先保证“不泄漏 P 的显存”，精度回退由上层策略决定。

#### ③ 代码实现

| 角色 | 实现 | 文件 / 行号 | 职责 |
| --- | --- | --- | --- |
| 门面 | [MooncakeBaseConnector](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py#L73-L245) / `MooncakePullConnector` | `mooncake/connector.py` | 把 vLLM 钩子转发给 scheduler / worker；`use_layerwise=false` 时选择 Pull |
| Scheduler 基类 | [MooncakeBaseConnectorScheduler](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py#L379-L629) | `base_scheduler.py` | 公共状态、端口、token 截断规则、metadata 线程 |
| Pull Scheduler | [MooncakePullConnectorScheduler](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py#L397-L739) | `pull_scheduler.py` | 请求准入、延迟释放、DONE 回执、[lease](#term-lease) 校验 |
| Worker 基类 | [MooncakeBaseConnectorWorker](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py#L319-L759) | `base_worker.py` | KV 注册、地址描述符、[handshake](#term-handshake) 元数据、端口 |
| Pull Worker | [MooncakePullConnectorWorker](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py#L1541-L1639) | `pull_worker.py` | 启动接收线程、汇总传输结果 |
| 接收线程 | `MooncakePullRecvingThread` | `pull_worker.py` | 查询远端元数据、计算分片、提交批量 READ |
| 控制线程 | `MooncakeSchedulerSendingThread` / `MooncakeSchedulerRecvingThread` / `MooncakeHeartbeatThread` | `pull_scheduler.py` / `heartbeat.py` | metadata [ROUTER](#term-router-dealer)、延迟释放、DONE 回执、lease 续租 |

实现上最值得对照的是 scheduler 里的四个字典，它们就是 Pull 的状态机：

| 状态 | 含义 | 生命周期 |
| --- | --- | --- |
| `_reqs_need_recv` | 等待 worker 启动 READ 的请求（request, 本地 [block](#term-block-page), 远端 block, token 数） | `update_state_after_alloc` 写入 → `build_connector_meta` 清空 |
| `_reqs_recv_info` | D 请求到 P 端点（host, port, request id）的映射 | 准入时写入 → 完成回执后弹出 |
| `_reqs_need_send` | P 侧延迟释放中的请求，记录开始时间 | `request_finished` 写入 → ACK 后移除 |
| `_reqs_in_batch` | 本 step 参与传输的请求集合，用于统计/批次 | 每个 step 重置 |

P 侧的 `request_finished` 是理解释放语义的关键（[pull_scheduler.py L620-L700](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py#L620-L700)）：它先判断请求是否真的需要传输（`do_remote_decode`、`FINISHED_LENGTH_CAPPED`），再调用 `_get_transfer_block_ids` 裁剪出要发布的 block（滑窗只保留尾部窗口 + 1 个边界页），如果裁剪后没有 block 就不延迟释放。返回的 `kv_transfer_params` 是 D 侧准入所需的全部信息，可以把它看成一张“取货单”。

> **一个容易读错的细节**
>
> P 延迟释放并不等于“P 一直等 D”。sending thread 只是把请求挂在延迟队列里，P 的调度循环继续跑；真正释放发生在收到 `DONE_RECVING` 之后。若 D 崩溃，租约过期会让 P 回收，避免永久泄漏。

[Worker 侧](#term-scheduler-worker)的注册逻辑决定了“地址怎么算”。`register_kv_caches` 不只是记一个基址，它按层遍历 `kv_cache_config.kv_cache_tensors`，为每个缓存 tensor 记录：

- `kv_caches_base_addr`：该层每个缓存分量的基址；
- `block_strides` / `block_lens`：相邻 block 的字节距离与实际块长（两者可能因 padding 不同）；
- `block_shapes` / `block_size_scales`：传输时的形状与“一个调度 block 对应几个物理块”的比例；
- `group_indices` / `dcp_sharded` / `indexer_replication_sizes`：混合注意力、[DCP](#term-dcp) 分片、[SFA](#term-sfa-dsa) [indexer](#term-indexer) 复制因子。

对 [MLA](#term-mla) 的 packed 布局，注册阶段还会尝试 `_get_shared_page_metadata`，把多个组件视图合成一个“整页描述符”，避免 D 侧按组件逐个拼地址。[KVPP](#term-kvpp) 开启时，非 owner 的层会被过滤掉，只有真正持有该层 KV 的 rank 才发布地址。这些细节都指向同一个目标：**让 D 侧只做一次地址展开，就能覆盖整页/整层**。

接收线程的代码路径可以概括为“三段式”：

1. **取元数据**：`_get_remote_metadata` 用 ZMQ REQ 向 P 的 metadata ROUTER 发 `get_meta_msg`，按 `remote_engine_id` 缓存结果，并校验 [TP](#term-tp) rank 是否完整、层索引是否对齐。
2. **算地址**：`_build_remote_transfer_layout` 把远端 TP/[PP](#term-pp)/[PCP](#term-pcp) 的层映射与本地 [block table](#term-block-table) 对齐，生成每个分片的源/目的地址和长度；DCP 分片、indexer 复制、SFA [C8](#term-c8) 都在这里体现。
3. **提交与回收**：把地址数组交给 `global_te` 做 batch READ；完成后写 `finished_requests`，失败则记录 failed request 与 invalid block，供 `get_transfer_results` 读取。

> **Pull 的五个实现细节**
>
> **[HND](#term-hnd-nhd) 布局**：`get_required_kvcache_layout` 对非 MLA 返回 `"HND"`，把 head 提到最外层；按 head 做 TP 切片时每片地址连续，省掉传输前的重排（[connector.py L100-L115](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py#L100-L115)）。
>
> **Lease**：D 侧 heartbeat 周期续租，P 侧 `kv_lease_duration` 至少 6 秒；[P/D](#term-pd) 必须一致，否则启动失败（[pull_scheduler.py L425-L487](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py#L425-L487)）。
>
> **状态截断**：对压缩缓存 / [Mamba](#term-mamba) / SlidingWindow，P 会保留最后一个 prompt token 给 D 重算（`_needs_prefill_token_truncation`，[base_scheduler.py L462-L478](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py#L462-L478)）。
>
> **KVPP**：metadata thread 在 KVPP 开启时按层合并不同 owner 的元数据；`use_kv_pp` 与 DCP 互斥（[base_scheduler.py L82-L96](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py#L82-L96)）。
>
> **[MemFabric](#term-memfabric)**：`transfer_backend=memfabric` 时，worker 换成 `_MemFabricPullWorker`，传输引擎换成 `GlobalMemfabricTE`（[connector.py L270-L275](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py#L270-L275)）。

### 4.3 Mooncake Push（Layerwise）

#### ① 功能与设计目标

Push 的方向与 Pull 相反：**D 先分配好目标 [block](#term-block-page)，P 在 [prefill](#term-pd) 过程中按层 WRITE 到 D**。它要解决的是“等整段 prompt 算完再搬”带来的空窗期：如果 P 每算完一层就把这一层推走，传输就能和后续层的计算重叠，D 也能更早开始消费已到达的层。

代价是控制面更复杂：D 必须先把“我有哪些 block、地址布局是什么、worker 地址在哪”发布出去，P 才能写；P 的每一层还要记录“这一层的 KV 是否已经算完”的 NPU event，避免把半写的数据推走。因此 Push 的核心设计是 **D 发布元数据 + P [逐层](#term-layerwise) fence + 请求级完成通知**。

#### ② 执行流程

```mermaid
sequenceDiagram
    autonumber
    participant Proxy
    participant D as D Scheduler
    participant DW as D Worker
    participant P as P Scheduler
    participant PW as P Worker

    Proxy->>D: decode（do_remote_prefill=true, metaserver URL）
    D->>D: update_state_after_alloc；build_connector_meta
    D->>DW: start_load_kv → 记录 D 目标 block
    D->>Proxy: POST /v1/metaserver（异步，D 拓扑 / block ids / worker 地址）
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

*图 4 · Mooncake Push（Layerwise）时序*

1. **D 先分配并发布元数据。** D 收到带有 `do_remote_prefill` 的 [decode](#term-pd) 请求后，在 `update_state_after_alloc` 记录目标 [block](#term-block-page)；`build_connector_meta` 生成 D 侧的接收请求。随后 D scheduler 通过 `MooncakePushMetadataThread` 对外提供 cache layout，并把 D 的 block/拓扑/worker 地址异步 POST 到 proxy 的 `/v1/metaserver`（[push_scheduler.py L80-L131](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_scheduler.py#L80-L131)）。
2. **Proxy 把 prefill 转到 P。** P 收到的请求携带 `do_remote_decode=true`，以及 D 的 [metaserver](#term-metaserver) 地址、D 的 block、拓扑和 worker 地址。
3. **P 记录待推送请求。** `update_state_after_alloc` 把请求放入 `_reqs_need_send_layerwise`；`build_connector_meta` 为每个 [chunk](#term-chunk) 生成 `PushSendReqMeta`，包含本地 block、prompt 范围、D 的 block 与 worker 地址（[push_scheduler.py L133-L197](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_scheduler.py#L133-L197)）。
4. **P worker 查询 D 的布局。** `start_load_kv` 安装请求状态，对每个 destination 异步查询 D 的 metadata；`_get_remote_metadata` 通过 ZMQ 向 D 的 metadata [ROUTER](#term-router-dealer) 发 `get_meta_msg`，拿到 D 的地址表后建立 WRITE 目标。
5. **[逐层](#term-layerwise)保存与推送。** 每层 attention 完成后，vLLM 调用 `save_kv_layer`；P worker 记录该层对应 token 范围的 NPU event，把“已就绪”的层交给发送逻辑，按 D 的地址表提交 WRITE。最后一层会触发 `_send_completions`。
6. **step 末排空。** `wait_for_save` 检查超时、补齐没有命名 hook 的 [Mamba](#term-mamba)/辅助缓存、等待所有 pending metadata 查询与 WRITE 完成，再向 D 发送 DONE。
7. **D 汇总完成。** D worker 的 `get_transfer_results` 汇总所有 P rank 的 DONE；缺失或失败的请求按请求粒度标记，不阻塞其它请求。

#### ③ 代码实现

| 角色 | 实现 | 职责 |
| --- | --- | --- |
| D scheduler | [MooncakePushConnectorScheduler](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_scheduler.py#L101-L220) | 发布 D 元数据、记录接收请求、处理取消/完成 |
| D metadata 线程 | `MooncakePushMetadataThread` | 对外提供 D 的 cache layout（[ROUTER](#term-router-dealer)），校验 `engine_id` |
| P scheduler | 同上 | 记录 `_reqs_need_send_layerwise`，生成 `PushSendReqMeta` |
| P worker | [MooncakePushConnectorWorker](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L312-L364) | 查询 D 元数据、[逐层](#term-layerwise) WRITE、发送 DONE |
| D 监听线程 | `MooncakeDecodeListenerThread` | 接收 P 的 DONE，按请求聚合 |

P worker 的内部状态围绕“层是否就绪”展开：`SendReqInfo` 保存请求的 metadata、destination 列表、每层的 `(已计算 token 上界, event)`。`save_kv_layer` 不直接拼地址，而是先记录“该层已算到哪个 token”并抓一个 event，再交给发送逻辑；发送逻辑只处理“已就绪且未发送”的层。这样即使某一层算得慢，也不会阻塞其它层，更不会把半写的数据推走（[push_worker.py L293-L364](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L293-L364)）。

`wait_for_save` 是 Push 的“收口”（[push_worker.py L912-L990](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L912-L990)）：它先做超时检查，再补齐没有 layer hook 的缓存，等待所有 metadata 查询与已提交 WRITE 完成，最后发送 DONE。这里的顺序不能反：如果先发 DONE 再排空，D 可能开始 [decode](#term-pd) 时还有 layer 没写完。

> **限制 · 代码中明确标注**
>
> **P 抢占不支持**：`build_connector_meta` 中有 TODO，当前部署假设 P 请求不被抢占（[push_scheduler.py L136-L140](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_scheduler.py#L136-L140)）。
>
> **[metaserver](#term-metaserver) HTTP 线程池与 P 完成耦合**：每个 POST 占用线程直到 P 返回，多 prompt 请求可能耗尽 32 线程池（[utils.py L42-L56](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/utils.py#L42-L56)）。
>
> **失败上报是请求级**：D 侧缺失 terminal DONE 或 WRITE 未确认只标记该 receive 失败；永久失联 P 的恢复尚未实现，重复失败可能耗尽 D 的 KV [block](#term-block-page)。
>
> **P 侧正常完成立即释放**，取消请求才延迟；这与 Pull 的延迟释放策略不同。

### 4.4 旧版连接器族

#### ① 功能与定位

旧版连接器不是“历史垃圾”：它们覆盖了 V2 尚未完全接管的拓扑与模型组合，也承担存量部署的兼容。读它们的目的不是逐行理解，而是知道**某个场景为什么必须走这条路径**，以及它和 V2 的语义差异。

#### ② 流程差异

| 连接器 | 与 V2 的差异 | 现状 |
| --- | --- | --- |
| `MooncakeConnectorV1`（[mooncake_connector.py](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1632-L1764)） | 单体文件；自带 `MooncakeConnectorScheduler` / `MooncakeConnectorWorker`；[TP](#term-tp)/CP 分片、reformat、[Mamba](#term-mamba) 处理都在同一文件 | 兼容存量；与 V2 有大量重复逻辑 |
| `MooncakeLayerwiseConnector`（[mooncake_layerwise_connector.py L750-L867](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L750-L867)） | P [逐层](#term-layerwise) push，D 通过 [metaserver](#term-metaserver) 先发起；支持 [SFA](#term-sfa-dsa) [C8](#term-c8) 打包缓存 | 旧版；V2 Push 正在替代 |
| `MooncakeHybridConnector`（[mooncake_hybrid_connector.py L1283-L1360](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py#L1283-L1360)） | 针对混合注意力/多 group 的 Pull 变体 | 旧版 |
| `MooncakeD2RHConnectorV1` | 两跳：P [HBM](#term-storage-tiers)→D DRAM→D HBM；P 第一跳完成即可释放 | 特定硬件/拓扑使用 |
| `MooncakeSFACompatibleConnector` | V2 的兼容门面；普通部署直接转 Pull/Push，开启 `sparse_kv_offload_config` 后才走 SFA 专用 scheduler/worker，并禁止 `use_layerwise` | A3 + SFA/DSA |
| `SfaRemoteD2HConnector` | 独立 [MemFabric](#term-memfabric) 协议；D 把主 KV 拉进 `SparseKVOffloadManager` CPU 池，[indexer](#term-indexer) 落 HBM | A3 + SFA [Decode](#term-pd) [offload](#term-offload) |

[D2RH](#term-d2rh) 是其中最值得单独看的一条，因为它的数据流是“两跳”而不是一跳：

```mermaid
flowchart LR
    A["P HBM"] -->|"① READ"| B["D DRAM staging<br/>D2RHCPUCacheManager"]
    B -->|"② H2D"| C["D HBM"]
    A -. "第一跳完成通知" .-> P["P scheduler<br/>释放源 block"]
    B -. "staging ready" .-> D["D scheduler<br/>分配 device block"]
          
```

*图 5 · D2RH 两级搬运*

为什么要多一跳？因为某些拓扑下 P→D 的 HBM 直连不可用或带宽不佳，而 D 的主机内存更适合作为中转。D2RH 用 [block](#term-block-page) hash 做主机缓存命中，避免同一段前缀重复跨节点搬运；第一跳完成后 P 就能释放源 block，第二跳在 D 本地做 [H2D](#term-d2h-h2d)，不占用 P。

#### ③ 代码实现与维护代价

[D2RH](#term-d2rh) 的核心类都在 `mooncake_d2rh_connector.py`：`D2RHCPUCacheManager`（主机 [block](#term-block-page) 分配/驱逐）、`D2RHThread`（第一跳 P→D 主机）、`KVCacheRecvingThread`（第二跳 host→device）、`MooncakeConnectorScheduler`（发送 `START_PULL` 与哈希去重）。这些类与 V2 的接收线程、地址计算有大量相似但已分叉的实现，这是当前最大的维护成本之一。

### 4.5 AscendMultiConnector

#### ① 功能与设计目标

`MultiConnector` 是 vLLM 提供的组合机制：一个实例可以同时挂多个连接器，例如“[PD](#term-pd) 传 KV + AscendStore 做池化”。Ascend 用 `AscendMultiConnector` 覆盖上游实现，不是因为它想重新发明组合，而是因为 Ascend 的连接器多了几类上游不知道的语义：[HMA](#term-hma)（混合 KV 管理）、[layerwise](#term-layerwise) 共享 buffer 的槽位释放、HiSparse 的生命周期顺序、统计别名。

它的设计目标可以概括为一句话：**让多个连接器共享同一份 KV，而不会互相踩踏**。共享是收益（同一份数据既能传给 D，又能存进池），踩踏是风险（一个连接器释放/复用了另一个连接器还在读的 buffer）。

#### ② 执行流程

```mermaid
flowchart LR
    V2["MooncakeConnectorV2"] -->|"use_hisparse + memfabric"| HS["_HiSparseMooncakePullConnector"]
    V2 -->|"默认"| PULL["MooncakePullConnector"]
    V2 -->|"use_layerwise"| PUSH["MooncakePushConnector"]
    CH["children"] --> MC["AscendMultiConnector"]
    MC --> CHECK["HMA 校验"]
    MC --> SLOT["槽位释放<br/>provider → sink"]
    MC --> STATS["统计 / 指标别名"]
    MC --> SHUT["shutdown 顺序<br/>AscendStore → HiSparse"]
          
```

*图 6 · AscendMultiConnector 的选择与组合语义*

1. **子连接器选择。** 先校验 [SFA](#term-sfa-dsa) 包装是否合法，再让父类展开 children；随后把 `MooncakeConnectorV2` 在 `use_hisparse + transfer_backend=memfabric` 时替换为 `_HiSparseMooncakePullConnector`。显式的 `MooncakePullConnector` 保持普通 Pull，不被 HiSparse 劫持（`ascend_multi_connector.py L38-L64`）。
2. **组合约束校验。** 所有子连接器必须支持 [HMA](#term-hma)，否则断言失败（`L150-L153`）。HiSparse 与 AscendStore 共置时，强制 `kv_both`、单节点、只允许这两个子连接器，并按 AscendStore→HiSparse 顺序 shutdown（`L97-L141`、`L258-L268`）。
3. **运行期 fan-out。** vLLM 的钩子先到 `AscendMultiConnector`，再按顺序转发给各子连接器；读取类钩子（`get_finished`、`get_transfer_results`）做并集，写入类钩子按顺序执行。
4. **两阶段槽位释放。** 共享 buffer 由 producer 连接器（如 Push/[Layerwise](#term-layerwise)）写入，其它连接器（如 AscendStore）作为 sink 复用。`save_kv_layer` 分两阶段：先让 provider 关闭 gate，确认这一层的写入已经提交；再让 sibling 发布复用。这样 sink 不会在 provider 还在写时读同一块 buffer（`L230-L256`、`L329-L341`）。

#### ③ 代码实现

这段逻辑集中在 [ascend_multi_connector.py L36-L462](../vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py#L36-L462)，可以按六个语义点对照阅读：

| 职责 | 实现位置 | 要点 |
| --- | --- | --- |
| 子连接器选择 | `L38-L64` | HiSparse+[MemFabric](#term-memfabric) 时替换 V2；显式 Pull 保持不变 |
| [HMA](#term-hma) 校验 | `L150-L153` | 所有子连接器都支持才允许混合 KV 管理 |
| 槽位释放 | `L230-L256`、`L329-L341` | provider 先关 gate，sink 再复用；避免共享 buffer 踩踏 |
| HiSparse + AscendStore 共置 | `L97-L141`、`L258-L268` | 强制 `kv_both`、单节点、固定组合与关闭顺序 |
| 统计/指标别名 | `L66-L95` | 把 `_HiSparseMooncakePullConnector` 的 stats 合并到 `MooncakeConnectorV2` 名下 |
| [DSpark](#term-dspark) prefix cache | `L216-L228` | 选择唯一能同时恢复 target/draft 的 store |

## 05 KV Pool（AscendStore）详解

> **先建立直觉**
>
> 把 KV Pool 想成一座**共享图书馆**：每段[前缀 KV](#term-prefix-kv) 是一本按内容哈希编号的书。任何实例算完一段前缀就把书放进去（put），下次任何实例（哪怕换了节点）遇到同样的前缀，先查目录（lookup），命中就直接借回显存（get），不必重新 [prefill](#term-pd)。
>
> 因此池化的两个核心问题就是：**怎么给书编号**（key 设计）和 **怎么确认“这套书一本不少”**（[TP](#term-tp)/[DCP](#term-dcp) 分片、[quorum](#term-quorum) 确认）。存储后端（Mooncake / [Memcache](#term-stores) / Yuanrong）只决定书放哪个仓库、怎么搬。

### 5.1 功能与设计目标

AscendStore 的职责是：**把 KV 从前缀的“请求私有数据”变成“集群共享资产”**。它在 [scheduler 侧](#term-scheduler-worker)做命中查询与准入，在 worker 侧做批量 put/get，并通过存储后端把数据放到远端。与 P2P 不同，池化没有明确的 [P/D](#term-pd) 对端：任何实例都可能写、任何实例都可能读，因此它必须自己解决三个问题：

| 目标 | 做法 | 代价 / 边界 |
| --- | --- | --- |
| **跨实例命中** | 用内容哈希 + 并行维度生成 key；scheduler 通过 IPC 查 rank0 worker | key 必须包含 [TP](#term-tp)/[DCP](#term-dcp)/[PP](#term-pp)/group/family，否则会读到错误分片 |
| **加载不阻塞调度** | `load_async` + 接收线程；同步模式也只做批量 get | 异步请求需要额外的生命周期跟踪 |
| **保存不丢数据** | 保存中的 [block](#term-block-page) 用 `InFlightSaveBlockTracker` 钉住，等所有 worker 完成（[quorum](#term-quorum)）再释放 | 延迟释放会增加显存占用 |
| **后端可替换** | `Backend` 抽象：Mooncake / [Memcache](#term-stores) / Yuanrong | 三者能力不一致：Host/Device、[layerwise](#term-layerwise)、[租约](#term-lease) |

### 5.2 组件层次与角色分工

`AscendStoreConnector` 本身是门面，真正的实现按 `role` 和 `use_layerwise` 分流。整块模式使用 `KVPoolScheduler` + `KVPoolWorker`；[逐层](#term-layerwise)模式使用 `LayerwiseKVPoolScheduler` + `LayerwiseKVPoolWorker`。

| 层 | 基类 | 实现 | 职责 |
| --- | --- | --- | --- |
| Connector | `AscendStoreConnector` | — | 按 `role` / `use_layerwise` 创建 scheduler / worker；rank0 启动 lookup server |
| Scheduler | `BaseKVPoolScheduler` | `KVPoolScheduler`（整块）<br>`LayerwiseKVPoolScheduler`（逐层） | 命中查询、准入、ReqMeta、[block](#term-block-page) 保留 |
| Worker | `BaseKVPoolWorker` | `KVPoolWorker`（整块）<br>`LayerwiseKVPoolWorker`（逐层） | KV 注册、load/save、线程管理 |
| 传输线程 | `KVTransferThread` | `KVCacheStoreSendingThread` / `KVCacheStoreRecvingThread`<br>`KVCacheStoreLayerSendingThread` / `KVCacheStoreLayerRecvingThread` | put/get 与逐层传输 |
| 存储后端 | `Backend` | Mooncake（`block_key`）<br>[Memcache](#term-stores)（`gva`）<br>Yuanrong（无 layerwise） | 存储与批量 API |

角色分流在 [ascend_store_connector.py L239-L250](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L239-L250)。需要特别注意：**Scheduler 与 worker 不在同一个进程**。scheduler 想查池里有没有命中，不能直接调用 worker 的方法，而是通过 `LookupKeyClient` 发 ZMQ REQ 到 rank0 worker 的 `LookupKeyServer`，由后者调用 `pool_worker.lookup_scheduler`。这条 IPC 链路是池化调度延迟的重要组成部分。

### 5.3 执行流程

#### 5.3.1 查询与准入：先确认“值不值得加载”

请求进入 scheduler 时，第一步不是分配 [block](#term-block-page)，而是问池子：“这段前缀有没有、能命中多少？” 流程如下（[pool_scheduler.py L272-L368](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L272-L368)）：

1. 清掉该请求上一轮的 `LoadSpec`，避免复用旧命中。
2. `_lookup_external_hit_tokens` 调用 `LookupKeyClient.lookup`（ZMQ REQ，[lookup_key.py L76-L107](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/lookup_key.py#L76-L107)）。
3. rank0 worker 的 `LookupKeyServer` 收到请求后调用 `pool_worker.lookup_scheduler`；内部走 `AscendStoreCoordinator`（[HBM](#term-storage-tiers) 命中 + 池命中的最长前缀）或后端 `exists`。
4. 返回 `StoreLookupResult(hit_length, tail_key_boundaries)`；scheduler 再做三类裁剪：EAGLE 末块（保留 draft 重算区）、末尾 block（不能把最后一个 token 也命中）、压缩组的 `cache_transfer_granularity` 对齐。
5. 把结果写入 `LoadSpec(vllm_cached_tokens, kvpool_cached_tokens, can_load, ...)`，返回 `(need_to_allocate, load_async)` 给 Core。

这段裁剪不是为了“保守”，而是为了正确性：EAGLE 的最后一个 block 需要 D 重新计算 hidden state；压缩缓存/[Mamba](#term-mamba) 的组粒度与 token 粒度不一致；如果命中数落在块的中间，直接加载会得到不完整的状态。因此池化宁可少命中一个块，也不返回不可用的 KV。

#### 5.3.2 加载：同步与异步两条路

Core 分配 [block](#term-block-page) 后调用 `update_state_after_alloc`：记录 `_unfinished_requests`，校验 `num_external_tokens == kvpool_cached - vllm_cached`，置 `can_load=True`；如果是异步加载，把请求加入 `_async_loading_req_ids`。

worker 的 `start_load_kv` 逐请求取 `LoadSpec`：

- **异步模式**：把请求投递到 `KVCacheStoreRecvingThread`，立即返回；后续由 `get_finished` 轮询接收结果。
- **同步模式**：拼 key / 地址 / 长度，按 `tp_rank` 做循环移位后调用 `m_store.get`；失败时记录 invalid block 或 failed request。
- **[TP](#term-tp) mismatch**：当 [P/D](#term-pd) 的 TP 大小不同，走 `_load_kv_tp_mismatch`，按 head 子集加载并重排。

#### 5.3.3 保存与释放：为什么要等 quorum

保存路径比加载更微妙：KV 是异步写出的，如果请求结束就立刻释放 [block](#term-block-page)，后台线程可能还在读这些 block。池化的做法是**不依赖 `request_finished` 延迟释放**（基类恒返回 `(False, None)`），而是用 `InFlightSaveBlockTracker` 在保存前钉住 block，等所有 worker 的 `completed_events` 达到 [quorum](#term-quorum) 后再释放（[in_flight_save_blocks.py L9-L69](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/in_flight_save_blocks.py#L9-L69)）。

保存的代码路径是：`build_connector_meta` 生成 `ReqMeta` 并 `retain_blocks_for_save` → `wait_for_save` 记录 `torch.npu.Event`、调用 `send_thread.add_save_batch(requests)` 返回栅栏 → 下一个 step 的 `wait_for_previous_save` 轮询，确保 buffer 不会被覆盖。发送线程再按 `store_mask`、saved offset、null block 过滤，按 [TP](#term-tp)/[PCP](#term-pcp)/[DCP](#term-dcp) 分片去重后 `put`，最后生成 `BlockStored` 事件。

#### 5.3.4 端到端时序

```mermaid
sequenceDiagram
    autonumber
    participant Core
    participant SS as AscendStore Scheduler
    participant LS as LookupKeyServer (rank0 worker)
    participant CW as Pool Worker
    participant ST as Send/Recv Thread
    participant BE as Mooncake / Memcache / Yuanrong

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

*图 7 · AscendStore 池化端到端时序*

### 5.4 代码实现

#### 5.4.1 Scheduler 侧：状态、准入与保留

`BaseKVPoolScheduler` 负责请求追踪、meta 构建、coordinator、key/块粒度推断；`KVPoolScheduler` 实现整块批量语义并持有 `InFlightSaveBlockTracker`。读它的代码时，抓住三个对象：

- `LoadSpec`：一次加载的计划（vLLM 已缓存多少、池命中多少、能否加载、尾部边界）。
- `ReqMeta.from_request_tracker`：把请求状态转成 worker 可执行的 load/save 计划；load 与 save 互斥，`skip_save` 时不会同时下发。
- `InFlightSaveBlockTracker`：保存中的 [block](#term-block-page) 账本；`retain` 时 `block_pool.touch` 钉住，`complete` 达到 `expected_worker_count` 后逆序释放尾块。

`build_connector_meta`（[pool_scheduler.py L673-L786](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L673-L786)） 会先清理 finished / preempted，再按 new / cached / 未调度但待异步加载三类请求分别生成 `ReqMeta`；非 [layerwise](#term-layerwise) 还会叠加 boundary-state [offload](#term-offload) 与当前 save block ids，最后逐条 `retain_blocks_for_save`。

#### 5.4.2 Worker 侧：注册、线程与搬运

`register_kv_caches`（[pool_worker.py L766-L915](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L766-L915)） 是 worker 最重要的初始化：它按 group 收集每层 `data_ptr`，计算 `block_len / block_stride / segment`，[KVPP](#term-kvpp) 时按 owner 过滤，推断 group 元数据，并把 key/地址生成器绑定到 `token_database.set_group_buffers(...)`；最后把 Host/Device 区间封装成 `BufferDescriptor` 注册到后端，再启动发送/接收线程。

线程的启动条件也体现了“按需付费”：

- `KVCacheStoreSendingThread`：只有 `can_put` 时启动；
- `KVCacheStoreRecvingThread`：只有 `load_async` 时启动；
- [layerwise](#term-layerwise) 额外启动 `KVCacheStoreLayerSendingThread` / `KVCacheStoreLayerRecvingThread`，并携带层完成 event。

发送线程的 `_handle_stored_request` 是保存路径的核心：先处理 boundary puts，再按 `store_mask` / saved offset / null [block](#term-block-page) 过滤，按 [TP](#term-tp)/[PCP](#term-pcp)/[DCP](#term-dcp) 分片去重，调用 `put` 后生成 `BlockStored` 事件。接收线程则先判断 `tp_mismatch`，否则拼 key、按 `load_masks` / tail boundary 过滤、`get`，最后 `set_finished_request`。

#### 5.4.3 Layerwise：把整页拆成逐层流水

[逐层](#term-layerwise)模式的目标是让池化也能和计算 overlap：不等到整页算完再 put，而是每层算完就写一层。它的钩子顺序与整块模式不同：

- `bind_connector_metadata` → `prepare_layerwise_step`，把本 step 的请求、[block table](#term-block-table)、save/load 任务准备好（[layerwise/pool_worker.py L651-L678](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L651-L678)）。
- `save_kv_layer` → `_submit_layer_save`，投递 `LayerTransferTask` 到 layer sending 线程；`wait_for_save` 只做收尾。
- `wait_for_layer_load` 按物理层推进，等待 `layer_load_finished_events[layer]`。

数据面有两种实现，区别在于“按名字找”还是“按地址写”：

- **block_key**（Mooncake）：每层、每个 [block](#term-block-page) 一个字符串 key；先 `batch_copy_put` 写数据，最后一层 `batch_commit` 才让整组 key 可见，任一层失败就 `batch_revoke` 回滚，避免读到“写了一半”的层组。
- **[gva](#term-gva)**（[Memcache](#term-stores)）：先 `batch_alloc` 拿到一段全局虚拟地址并 `batch_add_lease` 占住，再 `batch_copy` 直接往该地址写，省掉按 key 查找的开销。

`LayerBatchBuilder` 把跨层不变的 block_ids/GVA 预计算成 `SharedBlockData`，`build_addrs` 只做逐层地址展开（[layerwise/kv_transfer.py L99-L207](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L99-L207)）。`LayerwiseCachePlanner` 则用 `layerwise_num_shared_buffers` 规划多层共享同一块 backing，生成 `LayerwiseReuseLayout.prefetch_layer_map`，供 `AscendMultiConnector` 做槽位复用。

#### 5.4.4 三个存储后端

| 维度 | Mooncake | Memcache | Yuanrong |
| --- | --- | --- | --- |
| 数据面 | `batch_put/get_from/into_multi_buffers` | [GVA](#term-gva) + `batch_copy_put/get` | `mset_d2h` / `mget_h2d` |
| [layerwise](#term-layerwise) | `block_key` | `gva` | 不支持 |
| Host/Device | 只支持 Device | 支持 Host/Device | 支持 Remote [H2D](#term-d2h-h2d) |
| [租约](#term-lease) | 无显式租约 | `batch_add_lease/remove_lease` | 无 |
| 去重 | `requires_exists_before_put=True` | 需严格校验 get 结果 | `requires_exists_before_put=False` |
| 典型场景 | 默认、[SSD](#term-storage-tiers) [offload](#term-offload) | A3 [HCCS](#term-links) / layerwise | openEuler 生态 / 多节点 |

后端选择在 `AscendStoreConnector.__init__` 中读取 `extra_config["backend"]`，并在 `backend/__init__.py` 注册表中解析。layerwise 数据面由 `Backend.layerwise_data_plane` 声明（`block_key` / `gva`）。读后端代码时，先看这三个能力位，再看具体 API，能少走很多弯路。

#### 5.4.5 Key 设计与 TP/DCP mismatch

`KeyMetadata` 包含 `model_name / head_or_tp_rank / dcp_rank / pp_rank / kv_cache_group_id / cache_role / cache_family`（[metadata.py L133-L149](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metadata.py#L133-L149)）。`PoolKey.to_string()` 的形式是：

```text
model@dcp:..@head_or_tp_rank:..@pp_rank:..@group:..@cache_role:..@cache_family:..@hash
```

这些字段不是为了好看：**同一段 token 在不同 [TP](#term-tp)/[DCP](#term-dcp) 切分下是不同的物理数据**。如果不把并行维度写进 key，TP=2 的实例会读到 TP=4 实例留下的半个分片；`cache_role` 区分 target/draft，`cache_family` 区分主 KV 与 [indexer](#term-indexer) 等不同缓存族。`LayerPoolKey` 再增加 `layer_id`；[layerwise](#term-layerwise) 线格式还追加 `@layout/@pcp_size/@pcp_rank/@dcp_size/@dcp_rank`，`make_hit_check_keys` 要求所有分片都存在才算命中。

`TPMismatchInfo` / `infer_tp_mismatch_info` 处理 [P/D](#term-pd) TP 不等的 head 切分；`infer_dcp_mismatch_info` 处理 DCP 布局差异，layerwise 不一致直接报错。`AscendStoreCoordinator` 负责“[HBM](#term-storage-tiers) 命中 + 池命中”的最长前缀合并，支持 EAGLE 末块裁剪、[Mamba](#term-mamba)/压缩组粒度、partial hash hits。读到这里可以回头对照 5.3.1 的裁剪逻辑：那些规则最终都落在这几个类里。

## 06 Offload、UCM 与特殊路径

> **先建立直觉**
>
> **[Offload](#term-offload) 是“把暂时不看的书从书桌挪到书架，再挪到仓库”**：书桌 = [HBM](#term-storage-tiers)，书架 = 主机内存（DRAM），仓库 = SSD。层级越往下越便宜、越大、也越慢，所以真正要回答的是三个问题：**什么时候搬**（准入/淘汰）、**搬多少**（[block](#term-block-page) / [chunk](#term-chunk) 粒度）、**能不能在用到之前搬回来**（预取与 overlap）。本章几条路径的差别，本质就是这三个问题的不同答案。

### 6.1 原生 Offloading（AscendOffloadingConnector）

#### ① 功能与设计目标

这条路径复用上游 vLLM 的 `OffloadingConnector`：调度侧的准入、LRU 淘汰、CPU 块管理全部沿用，Ascend 只替换两件事——**worker 如何把 KV 归一化成可搬运的字节视图**，以及**用什么机制做 NPU↔CPU 拷贝**。这样做的收益是生命周期、指标、淘汰策略与上游保持一致，代价是必须把 Ascend 的分离式 K/V、[Mamba](#term-mamba) state、[SFA](#term-sfa-dsa) [indexer](#term-indexer) 都塞进上游假设的“连续页”模型。

#### ② 执行流程

1. **注册期替换 spec。** `CPUOffloadingSpec → NPUOffloadingSpec`，`TieringOffloadingSpec → NPUTieringOffloadingSpec`；调度侧 manager 仍是上游的，只有 [worker 侧](#term-scheduler-worker)换实现。
2. **worker 注册 KV。** `register_kv_caches` 把 K/V 分离或 packed tensor 规范化为二维 int8 `[blocks, page_bytes]` 视图；这一步只构造视图，不复制数据。
3. **保存（[D2H](#term-d2h-h2d)）。** 上游 manager 决定要下沉哪些 [block](#term-block-page)；worker 提交 D2H，D2H 前必须等模型 stream，避免读到写了一半的 block。
4. **加载（[H2D](#term-d2h-h2d)）。** 命中时提交 H2D，回到原 block；同样用 event 记录完成，`get_finished` 轮询回收资源。

#### ③ 代码实现

规格层在 [npu.py L43-L160](../vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/npu.py#L43-L160)。`NPUOffloadingSpec` 只通过 `_NPUWorkerMixin` 覆盖 `create_worker/get_worker`；`NPUTieringOffloadingSpec` 额外声明 `_uses_shared_region()=True`，并在 `get_manager()` 中自建 `SharedOffloadRegion` + `CPUPrimaryTierOffloadingManager` + 二级 tier，避免上游硬编码单文件映射。

[worker 侧](#term-scheduler-worker)的关键是 `AscendOffloadingConnectorWorker.register_kv_caches`（[offloading_connector.py L160-L340](../vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/offloading_connector.py#L160-L340)）。它先按 `get_offloading_group_ids` 选出真正参与下沉的 group（[混合模型](#term-hybrid)里的 Engram/稀疏组不注册，否则 [block](#term-block-page) id 会对不上），然后分三种情况规范化：

- **K/V 分离或 packed attention**：`_canonicalize_cache_parts` 找到能覆盖整页的视图，或把各分量拼成“块 × 页字节”；
- **[SFA](#term-sfa-dsa) [indexer](#term-indexer)**：走 `hisparse_indexer_transfer_views`，保留 indexer 自己的布局；
- **[Mamba](#term-mamba)**：走 `_canonicalize_split_cache`，按状态块而不是 token 块处理。

真正的拷贝由 `SingleDirectionNPUOffloadingHandler` 完成（[cpu_npu.py L117-L300](../vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/cpu_npu.py#L117-L300)）。它维护 stream/event/buffer 三个池：每次传输从池里取 stream 和 event，[D2H](#term-d2h-h2d) 前执行 `stream.wait_stream(current_stream)`，然后用 `torch.ops._C_ascend.swap_blocks_batch` 做批量拷贝，end event 记录完成。这样既避免了每块一次 Python 调用的开销，也保证“模型写完”先于“D2H 读”。

`NPUOffloadingWorker` 负责 [pinned](#term-pinned) CPU 或 `SharedOffloadRegion` 视图、[mmap](#term-mmap) pin/unpin 与 `submit_store/submit_load`。pinned 内存不会被 OS 换出，DMA 可以直接读写；mmap 共享区让调度器和所有 worker 映射同一份字节，因此调度器看到的 CPU 池就是 worker 正在读写的那块内存，不需要再同步内容。

### 6.2 PreemptOffload

#### ① 功能与设计目标

抢占[卸载](#term-offload)与普通 offload 的本质区别：**不查[前缀缓存](#term-prefix-kv)，只服务被抢占后重算的请求**。当显存不足、调度器抢占一个未完成请求时，它已经算过的 KV 如果直接丢掉，恢复后要整段重算；PreemptOffload 在抢占瞬间把需要的 [block](#term-block-page) 存到 CPU，恢复时再 [H2D](#term-d2h-h2d) 回来，从而把“重算成本”换成“一次拷贝成本”。

它的设计约束很明确：CPU-only、无跨节点、按请求维护状态；容量不足时直接跳过（不保证一定保存）。因此它不需要复杂的 key/命中体系，重点是**时机**：必须在 block 被复用前完成 [D2H](#term-d2h-h2d)。

#### ② 执行流程

```mermaid
flowchart TD
    A["请求被抢占"] --> B["update_state_before_preempt<br/>分配 CPU blocks / 生成 TransferMeta"]
    B --> C["worker.handle_preemptions<br/>阻塞 D2H，防止 block 复用覆盖"]
    C --> D["start_load_kv<br/>H2D 恢复"]
    D --> E["wait_for_layer_load<br/>forward stream 等待 load_stream"]
    E --> F["get_finished / completed_store_events"]
    F --> G["scheduler 累计 quorum → 置 ready → 释放 CPU 块"]
          
```

*图 8 · PreemptOffload 流程*

1. `update_state_before_preempt` → `PreemptOffloadScheduler._create_preempt_state`：按 group 计算需保存的 [block](#term-block-page)（[Mamba](#term-mamba) 仅最后 `1+num_spec_tokens` 块，滑窗补齐），尝试命中 CPU 块或新分配，写 `PreemptedRequestState(ready=False)`（[manager.py L304-L438](../vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/preempt_offload/manager.py#L304-L438)）。
2. `build_connector_meta` 生成 `store_event` / `load_event`。
3. worker `handle_preemptions` 在 `_update_states` 前做**阻塞 [D2H](#term-d2h-h2d)**，防止本步复用的 block 被覆盖；`start_load_kv` 提交 [H2D](#term-d2h-h2d)；`wait_for_layer_load` 让 forward stream 等待 `load_stream`（[worker.py L258-L420](../vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/preempt_offload/worker.py#L258-L420)）。
4. 完成回报：worker `build_connector_worker_meta` 上报 `completed_store_events`；scheduler 累计到 `world_size` 后把块插入 hash 表并置 `ready=True`。
5. `request_finished` 在 ready 时释放 CPU 块，否则挂 `finished` 延迟清理。

#### ③ 代码实现

职责划分很清楚：`manager.py` 只做块分配、哈希与事件账本；`worker.py` 只做 CPU↔NPU 拷贝与完成事件。worker 的 `_submit_transfer` 用 `torch.npu.stream` + `copy_` 提交，[Mamba](#term-mamba) 的 conv state 由 `_copy_mamba_conv_loads` 做 offset 修正。读这段代码时，重点看两个 stream 的同步：`handle_preemptions` 的 [D2H](#term-d2h-h2d) 是阻塞的（必须在 [block](#term-block-page) 复用前完成），而 `start_load_kv` 的 [H2D](#term-d2h-h2d) 通过 `wait_for_layer_load` 与 forward stream 对齐。

### 6.3 UCMConnectorV1

#### ① 功能与设计目标

UCMConnector 是一个**薄封装**：Ascend 不实现自己的 [UCM](#term-ucm) 逻辑，而是把外部 `ucm.integration.vllm.ucm_connector.UCMConnector` 接进 vLLM 的钩子体系。它的价值是让已有 UCM 部署可以不改调用方直接接入；能力完全取决于外部库。

#### ② 执行流程

构造时实例化 delegate；普通钩子直接透传；带 `reserved` 标记的钩子先看 dispatcher 自身是否实现，没有则回退到内部 `.connector`。因此调用链是“Ascend 门面 → 可选 dispatcher → [UCM](#term-ucm) 实现”，而不是把所有逻辑复制到 Ascend。

#### ③ 代码实现

入口在 [ucm_connector/connector.py L37-L333](../vllm_ascend/distributed/kv_transfer/kv_pool/ucm_connector/connector.py#L37-L333)。普通钩子透传；reserved hook 通过 `_get_ucm_delegate_for` 选择 dispatcher 自身或内部 `.connector`，再由 `_call_ucm_reserved_hook` 调用。需要排查问题时，先确认外部 [UCM](#term-ucm) 版本是否实现了对应 reserved hook；缺失时会静默回退到基类默认，不会报错。

### 6.4 HiSparseConnector

#### ① 功能与设计目标

HiSparse 面向[稀疏注意力](#term-sfa-dsa)：不是所有历史 KV 都会在每个 step 被用到，因此可以把冷页放到主机镜像，只把当前 top-k 需要的页留在 [HBM](#term-storage-tiers)。它的目标是**用 Host 内存换 HBM**，同时保持稀疏注意力的语义不变。本节只给定位；Host Source / Resident / Hot 的完整分析、resolver/gather 与组合约束见 [第 13 章](#hisparse-deep)。

#### ② 执行流程

[Scheduler 侧](#term-scheduler-worker)直接复用上游 `CoreHiSparseConnector` 的准入与页选择；Worker 侧换成 `AscendHiSparseConnectorWorker`，因为上游 Core V2 worker 假设 pageable CPU 池 / 原生 DMA，而 Ascend 需要：

- 用 `AscendHiSparseOffloadManager` 接管 shared [MemFabric](#term-memfabric) Host 区（TP0 为 writer）；
- `_init_dma` 注入 Ascend DMA 与 `RecycledGroupInvalidator`；
- `_restore_pages` 用 mapped registration 做 [H2D](#term-d2h-h2d)；
- `_finish_previous_step` 跨 [TP](#term-tp) 同步 host 写完成。

#### ③ 代码实现

`HiSparseConnector` 继承上游 `CoreHiSparseConnector`（[hisparse/connector.py L11-L30](../vllm_ascend/hisparse/connector.py#L11-L30)）。SCHEDULER 角色直接用父类；WORKER 角色跳过父类构造，改为 `AscendHiSparseConnectorWorker`，并要求 `kv_cache_config.hisparse_host_num_blocks` 非空。具体实现在 `hisparse/worker.py` 与 `hisparse/host_pool.py`，核心是“host pool 的写者/读者顺序”和“mapped registration 的 [H2D](#term-d2h-h2d)”。

> **组合约束**
>
> HiSparse 与 [MemFabric](#term-memfabric) `MooncakeConnectorV2` 组合时，HiSparse 必须排在前面；共置 AscendStore 时要求 `kv_both`、单节点、`eager_host_mirror=true`、`load_async=true`、`discard_partial_chunks=true`（[ascend_store_connector.py L186-L210](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L186-L210)）。这些不是可选项，而是共享 Host 区的正确性前提。

### 6.5 SparseKVOffload（SFA/DSA）

#### ① 功能与设计目标

SparseKVOffload 面向 [SFA](#term-sfa-dsa)/DSA 这类稀疏注意力：每一步只挑 top-k 历史 [block](#term-block-page)，冷 KV 可以放到主机池，但 **top-k 行和尾块必须随时可取**。它的目标是把“全量历史 KV 常驻 [HBM](#term-storage-tiers)”变成“热行 + 主机冷池”，同时不破坏 [Copy-SFA](#term-copy-sfa) 的行复制语义。

#### ② 执行流程

1. `SparseKVOffloadManager` 在 [Decode](#term-pd) 侧建立 `Scene.SHARED` 主机池（仅 TP0 `alloc_size>0`），并注册 6 元组 `[k, v, k_cpu, v_cpu, topk_k, topk_v]`。
2. `offload_new_kv` / `_offload_new_kv_on_current_stream`：decode 产生的新 KV 做 [D2H](#term-d2h-h2d)；
3. `dense_fill_copy_sfa_rows`：前缀回滚后按 [block_table](#term-block-table) 从 Host 整行回填；
4. `restore_copy_sfa_tails` / `copy_sfa_kv`：尾块 [H2D](#term-d2h-h2d)；
5. `prepare_fused_overlap_external_plan`：把 [LIM](#term-lim) 与 [Copy-SFA](#term-copy-sfa) 的 overlap 规划合到一起，减少同步点。

#### ③ 代码实现

manager 在 [sparse_kv_offload_manager.py L519-L2266](../vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L519-L2266)，初始化由 `init_sparse_kv_offload_manager` 限制在 A3 且进程单例。它有两个集成点：Mooncake [SFA](#term-sfa-dsa) consumer 把主机 KV 包成 `MooncakeSFAHostKV`，只注册 device region（[mooncake_sfa/worker.py L619-L663](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_sfa/worker.py#L619-L663)）；`SfaRemoteD2HConnector` 的 D 侧直接以 manager CPU 池为 [MemFabric](#term-memfabric) pull 目标（[sfa_pd_rd2h/worker.py L230-L240](../vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h/worker.py#L230-L240)）。读这段代码时，先分清“主 KV 主机池”和“[indexer](#term-indexer) 留 [HBM](#term-storage-tiers)”两条线，再看 [Copy-SFA](#term-copy-sfa) 的行/尾块操作。

### 6.6 KVPP（非 Connector，但改变 KV 布局）

#### ① 功能与设计目标

[KV Pipeline Parallel](#term-kvpp) 把历史 KV 按**层**分散到 [TP](#term-tp)×[PCP](#term-pcp) 个 rank 上：每个 rank 只常驻一部分层的历史 KV，用到下一层时提前从 owner 广播过来。它不解决“KV 怎么跨实例传”，而是解决“单卡常驻 KV 太多”。因此它不是 Connector，但会改变 KV 的注册方式与搬运时机，所有连接器都必须理解 layer ownership。

#### ② 执行流程

1. 配置 `--additional-config '{"enable_kvpp": true}'`；`KVPPConfig.size = TP × PCP`（[ascend_config.py L68-L117](../vllm_ascend/ascend_config.py#L68-L117)）。
2. `KVPPRuntime.create_from_kv_cache` 为每个 owner rank 建立连续的 layer span，把每个组件绑定到同一段连续存储，并向 attention 层注入 `layerwise_kv_cache_hook`（[kvpp.py L39-L81](../vllm_ascend/worker/v2/kvpp.py#L39-L81)）。
3. `KVPPScheduler` 提前一层[预取](#term-offload)：当前层计算时，下一层的 owner 已经通过 `BroadcastKVPPTransport` 把数据广播到所有 rank；计算到该层时只等 event（[kvpp.py L92-L120](../vllm_ascend/worker/v2/kvpp.py#L92-L120)）。
4. [layerwise](#term-layerwise) 存储场景下，预取前还要 `wait_for_layer_load_ready`，保证池化层加载已完成。

#### ③ 代码实现

关键类是 `KVPPRuntime`（绑定布局）与 `KVPPScheduler`（[预取](#term-offload)调度）。`KVPPScheduler` 用一个单线程 executor + 独立 NPU stream 做预取，`wait_for_layer` 在 attention 前同步。兼容性约束很硬：只支持非 [hybrid](#term-hybrid) [MLA](#term-mla)/[SFA](#term-sfa-dsa)；[DCP](#term-dcp) 不兼容；[P/D](#term-pd) 分离时只在 P 开启，D 必须关闭；支持 eager / PIECEWISE，不支持 full graph。

## 07 关键数据结构、线程与通信

前面每个模块都有自己的元数据、线程和端口。这一章把它们放在同一张表里，方便对照：当你看到一个日志或一个对象时，能快速判断它属于哪条流程。

### 7.1 元数据与账本

| 结构 | 位置 | 用途 | 出现在哪条流程 |
| --- | --- | --- | --- |
| `MooncakeTransferMetadata` | `kv_p2p/mooncake/metadata.py` | worker→scheduler 的 [handshake](#term-handshake)：地址、[stride](#term-stride)、[block](#term-block-page) 形状、组索引、[DCP](#term-dcp)、[indexer](#term-indexer) 复制因子 | Pull/Push 注册 |
| `MooncakeTransferMetadataGroups` | 同上 | 按 [PP](#term-pp)/[PCP](#term-pcp)/[TP](#term-tp) 组织后的完整拓扑 | Pull/Push 元数据查询 |
| `ReqMeta` | 同上 | Pull 请求：本地/远端 block ids、host/port、engine/request id | Pull 加载 |
| `PushSendReqMeta` | 同上 | Push 的 P 侧 [chunk](#term-chunk) 快照 | Push 保存 |
| `PoolKey` / `LayerPoolKey` | `kv_pool/ascend_store/metadata.py` | 池化 key：model/TP/DCP/PP/group/family/layer/hash | Pool 查询/存取 |
| `LoadSpec` / `ReqMeta` | 同上 | 池化 load/save 计划 | Pool 准入与加载 |
| `InFlightSaveBlockTracker` | `in_flight_save_blocks.py` | 保存中 block 的 pin/unpin 与 [quorum](#term-quorum) 释放 | Pool 保存/释放 |

### 7.2 线程模型

| 线程 | 所属 | 作用 |
| --- | --- | --- |
| `MooncakeMetadataThread` | [P/D](#term-pd) scheduler | [ROUTER](#term-router-dealer)，响应 `get_meta_msg` |
| `MooncakeSchedulerSendingThread` | P scheduler | metadata ROUTER、延迟释放、接收 D 的 `DONE_RECVING` |
| `MooncakeSchedulerRecvingThread` | D scheduler | 发送 `DONE_RECVING` |
| `MooncakePullRecvingThread` | D worker | 批量 READ、地址分片 |
| `MooncakeHeartbeatThread` | D scheduler | 续租 P 侧 KV |
| `MooncakeDecodeListenerThread` | D worker (Push) | 接收 P 的 DONE |
| `KVCacheStoreSendingThread` | Pool worker | 池化 put |
| `KVCacheStoreRecvingThread` | Pool worker | 池化 get |
| `KVCacheStoreLayerSendingThread` | [Layerwise](#term-layerwise) pool | 逐层 put |
| `KVCacheStoreLayerRecvingThread` | Layerwise pool | 逐层 get |
| `LookupKeyServer` 线程 | rank0 pool worker | 响应 scheduler 的池查询 |
| `D2RHThread` | [D2RH](#term-d2rh) worker | 第一跳 P [HBM](#term-storage-tiers)→D DRAM |
| `HostListeningThread` | D2RH | 主机 staging 监听 |
| `SingleDirectionNPUOffloadingHandler` | [Offload](#term-offload) worker | stream/event 池 |

### 7.3 端口与通信

Mooncake V2 的 worker [handshake](#term-handshake) 端口按 [DP](#term-dp)/[PP](#term-pp)/[PCP](#term-pcp)/[TP](#term-tp) 维度展开，公式如下（[base_worker.py L368-L376](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py#L368-L376)）：

```text
handshake_port = kv_port
    + data_parallel_index * tp_size * pp_size * pcp_size
    + (pp_rank * pcp_size + pcp_rank) * tp_size
    + tp_rank
```

Scheduler 控制端口紧随 worker 端口区间之后，避免冲突（[base_scheduler.py L419-L427](../vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py#L419-L427)）。Pool lookup 走 `ipc://{VLLM_RPC_BASE_PATH}/lookup_rpc_port_{port}_dp_rank{index}`（[lookup_key.py L40-L58](../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/lookup_key.py#L40-L58)）。[D2RH](#term-d2rh) 的 ZMQ 端口基址是 `38100`，scheduler ready 端口是 `38200`。

> **端口冲突的现实风险**
>
> `lookup_rpc_port` 只隔离 IPC，不解决 Mooncake V1 handshake / V2 scheduler 控制端口的 TCP 冲突；DP index 也不保证端口段不重叠。多实例同机部署时，`kv_port` 需要按实例规划，不能只依赖默认值。

## 08 现有约束与风险

> **代码 / 文档明确标注**
>
> 以下问题不是推测，而是当前实现与设计文档中已经暴露的约束。按影响面分成三组：架构债、正确性、运维与可观测性。

### 8.1 架构债

1. **新旧实现重复**：`mooncake_connector.py`（4545 行）、`mooncake_hybrid_connector.py`（2345 行）、`mooncake_layerwise_connector.py`（2304 行）、`mooncake_d2rh_connector.py`（2601 行）包含大量相似但已分叉的逻辑（`KVCacheRecvingThread`、地址分片、reformat）。维护成本高。
2. **功能互斥矩阵复杂**：[KVPP](#term-kvpp) × [DCP](#term-dcp)、SparseKVOffload × 950、HiSparse × AscendStore × [PD](#term-pd)、PD + [PP](#term-pp) + [PCP](#term-pcp) + DCP + [TP](#term-tp) 不等组合，均有硬编码校验；配置错误往往在启动期才暴露。
3. **池对象布局兼容性**：strided [MLA](#term-mla) / 组件分段布局升级后，旧池对象不兼容，必须换 namespace 或失效化。

### 8.2 正确性

1. **recompute 回退不完整**：`kv_load_failure_policy=recompute` 尚不支持 [hybrid](#term-hybrid) attention 模型；池化 get 失败目前只记日志，可能影响该请求精度（`KV_Cache_Pool_Guide.md` 的 Limitations）。
2. **Push 的 P 抢占未支持**：`push_scheduler.py` 中有明确 TODO；当前假设 P 请求不被抢占。
3. **Push 失败恢复有限**：D 侧永久失联 P、late DONE/drain 恢复未实现，重复失败可能耗尽 D 的 KV [block](#term-block-page)；[metaserver](#term-metaserver) HTTP 线程池与 P 完成耦合。
4. **[D2RH](#term-d2rh) 丢失 P 的恢复未实现**：主机 block 会一直 pin 住，直到请求结束或超时。

### 8.3 运维与可观测性

1. **端口冲突**：`lookup_rpc_port` 只隔离 IPC，不解决 Mooncake V1 [handshake](#term-handshake) / V2 scheduler 控制端口的 TCP 冲突；[DP](#term-dp) index 不保证端口段不重叠。
2. **指标覆盖有边界**：[worker 侧](#term-scheduler-worker)轮询的连接器（`MooncakeConnector`、`AscendStoreConnector`）在 [TP](#term-tp)>1 时 `xfer_finished_total` 会按 TP rank 重复计数（[kv_transfer.py 指标注释](../vllm_ascend/observability/ms_metrics/handlers/kv_transfer.py#L18-L29)）。
3. **950/A5 与 sparse**：`SparseKVOffloadConfig` 明确 `is_950()` 报错；部分新硬件路径仍在验证。

## 09 未来开发方向

以下按“影响 × 可落地性”排序，均可直接对应到现有文件。优先做“收敛内核 + 补齐失败语义”，因为它们同时降低维护成本与线上风险；性能与覆盖类工作可以在收敛后的内核上迭代。

### 9.1 架构收敛：把 V1 旧实现迁移到 V2 结构化内核

> **问题**
>
> 4 个旧版大文件与 V2 包功能重叠，bug 需要修多处。

- 以 `kv_p2p/mooncake/` 为唯一内核，把 `mooncake_connector.py` 中的 [TP](#term-tp)/[PCP](#term-pcp)/[DCP](#term-dcp) 分片、reformat、[Mamba](#term-mamba) 处理抽成 `RoutingPlan` / `TransferLayout` 策略类；
- 把 `mooncake_hybrid_connector.py` 的 [hybrid](#term-hybrid) 逻辑并入 `base_worker` 的 group 处理；
- 把 `mooncake_layerwise_connector.py` 的 [SFA](#term-sfa-dsa) [C8](#term-c8) 路径并入 `push_worker`；
- 把 `mooncake_d2rh_connector.py` 抽象成 `TwoHopTransport`（第一跳/第二跳可插拔）；
- 删除 `MooncakeConnectorStoreV1` 旧名与 `mooncake_rpc_port` 兼容层（代码中已标 deprecated）。

**收益**：减少重复代码、统一测试矩阵、降低新硬件适配成本。

### 9.2 失败语义与回退：从“记录日志”到“可恢复”

- 实现 `kv_load_failure_policy=recompute` 对 [hybrid](#term-hybrid) attention 的支持：按 group/[block](#term-block-page) 粒度回滚，只失效失败 block，而不是整请求重算。
- 池化 `get` 失败：回退到“无池命中”并重新计算缺失 block；记录 `failed_recving` 到 scheduler，触发 `block_ids_with_load_errors` 路径。
- Push：补齐 P 抢占、请求级 transfer failure 上报、late DONE/drain 恢复、永久失联 P 的 block 回收；把 [metaserver](#term-metaserver) 的“接收元数据”与“P 完成”解耦（例如先 ACK 接收、后异步完成）。
- [D2RH](#term-d2rh)：增加丢失 P 的超时回收与 host block 释放。
- 统一 [lease](#term-lease)/timeout 配置：[P/D](#term-pd) 一致校验、可观测的过期原因。

### 9.3 性能：层间 overlap、零拷贝与批量地址

- **[Layerwise](#term-layerwise) [预取](#term-offload)**：把 `layerwise_prefetch_layers` 推广到更多路径；将“保存完成”与“buffer 复用”解耦（已有 `wait_for_layer_reuse` / `supports_layerwise_buffer_reuse`，可扩展到 Pull、[D2RH](#term-d2rh)、Pool）。
- **批量地址接口**：Mooncake >= 0.3.14 的 `batch_transfer_sync_*_arrays` 已使用，继续减少 Python 侧 list 构造；合并相邻 [page](#term-block-page)/component 描述符，减少 WRITE 次数。
- **零拷贝**：扩大 `_get_shared_page_metadata` / composite save 的适用范围；避免 [MLA](#term-mla) packed 布局的中间 reformat。
- **避免热路径同步**：遵守 AGENTS.md 的 `tensor.item()` 警告，用 NPU event 替代同步；把地址计算下沉到 worker 线程。
- **多流/SDMA**：在 A3/[HCCS](#term-links)、950/UB 上优先使用 `device_sdma` / HIXL / FabricMem，减少 host 中转。

### 9.4 拓扑与模型覆盖：把“组合爆炸”变成“可验证矩阵”

- 支持更多 [TP](#term-tp) 不等组合（当前仅 `P_tp > D_tp` 且整除）；[DCP](#term-dcp) 与 [KVPP](#term-kvpp) 的兼容；[PP](#term-pp) 与 [PCP](#term-pcp) 的所有 stage/rank 映射。
- 混合注意力：[Mamba](#term-mamba)/RecoverSSM、SlidingWindow、压缩 KV（DSv4/GLM-5）、[SFA](#term-sfa-dsa) [C8](#term-c8)、[DSpark](#term-dspark) 的组合。
- 统一 `KVPP` 与各连接器的 layer ownership 语义，避免 `map_kvpp_layers_to_owners` 在多处重复。
- 为每个组合生成配置校验器（启动期 fail-fast），并提供“支持矩阵”文档/CI。

### 9.5 池化：多级存储与生命周期

- 完善 Mooncake [SSD](#term-storage-tiers) [offload / prefetch](#term-offload)、[Memcache](#term-stores) L2/L3、Yuanrong Remote [H2D](#term-d2h-h2d) 的容量与 QoS 策略；
- 池 key 增加布局版本/量化格式/namespace 版本，避免跨版本复用错误；
- 强化 `AscendStoreCoordinator` 对 partial hash hits、EAGLE、[Mamba](#term-mamba)/压缩组的统一处理；
- 池化与 [PD](#term-pd)、[KVPP](#term-kvpp)、HiSparse 的保存/加载顺序继续收敛到 `AscendMultiConnector` 的槽位释放框架。

### 9.6 可观测性

- 补齐 scheduler 聚合视角的指标：transfer bytes、latency、queue depth、hit ratio、per-connector failure reason；
- 修复 [TP](#term-tp)>1 时 [worker 侧](#term-scheduler-worker)计数重复的问题（把计数上移到 scheduler 聚合层）；
- 增加 trace/事件：`BlockStored` [quorum](#term-quorum)、[lease](#term-lease) 续约、DONE/drain 时序；
- 把 `ms_metrics/config/kv_transfer_metrics.yaml` 与连接器实现绑定，避免新增连接器无指标。

### 9.7 测试与工程化

- 建立连接器 × 模型 × 拓扑 × cache layout 的矩阵测试；重点覆盖：不等 [TP](#term-tp)、[PP](#term-pp)/[PCP](#term-pcp)/[DCP](#term-dcp)、[hybrid](#term-hybrid)、[SFA](#term-sfa-dsa)、[KVPP](#term-kvpp)、HiSparse。
- 故障注入：网络丢包/超时、P 重启、D 取消、[metaserver](#term-metaserver) 失败、池 put/get 失败、[block](#term-block-page) 耗尽。
- 扩大 CPU UT：现有 `tests/ut/kv_offload/mooncake_v2/` 已覆盖 Push/Pull 大部分逻辑，可继续补齐 [D2RH](#term-d2rh)/SFA/[offload](#term-offload)。
- 每个用户可见变更补 release note（AGENTS.md 要求）。

### 9.8 上游对齐

- 跟踪 vLLM `KVConnectorBase_V1` / `SupportsHMA` / MRv2 的接口演进，尽量把通用钩子（`get_transfer_results`、`supports_layerwise_buffer_reuse`、`on_kv_cache_written`）贡献上游，减少 `vllm_ascend/patch/`。
- 与 Mooncake / [MemFabric](#term-memfabric) / HIXL / [Yuanrong](#term-stores) 的接口版本做能力探测（现有 `_mooncake_setup_supports_ssd_offload` 是良好范例），避免硬编码版本判断。

## 10 建议阅读路径

文档按“功能 → 流程 → 代码”组织；读代码也建议按同样顺序：先确认场景，再跟一次请求走完，最后钻进类与线程。下面给出两条路径：一条按模块由浅入深，一条按问题直接定位。

### 10.1 按模块循序阅读

1. 先读第 01 章建立四象限；术语表放在第 14 章，正文中可随时跳转。然后看 `distributed/kv_transfer/__init__.py` 的注册表。
2. 读第 03 章的生命周期，对照 `kv_p2p/mooncake/base_scheduler.py` 与 `base_worker.py` 的钩子签名。
3. 读 Pull：`connector.py` → `pull_scheduler.py` → `pull_worker.py`，重点看 `_reqs_need_recv` 与 DONE 回执。
4. 读 Push：`push_scheduler.py` → `push_worker.py`，重点看 [metaserver](#term-metaserver)、`save_kv_layer` 的 event fence 与 `wait_for_save`。
5. 读池化：`ascend_store_connector.py` → `pool_scheduler.py` → `pool_worker.py` → `kv_transfer.py` → `metadata.py` → `coordinator.py` → `backend/`。
6. 读[卸载](#term-offload)：`kv_offload/native/offloading_connector.py` → `cpu_npu.py` → `preempt_offload/manager.py` → `worker.py`。
7. 读特殊路径：`hisparse/connector.py` → `hisparse/worker.py` → `sparse_kv_offload_manager.py` → `worker/v2/kvpp.py`。
8. 读 V4.1-Flash 实战：第 12 章的 PD/池化配置、六阶段调度流程与边界场景，把前面的机制落到一个真实型号。
9. 读 HiSparse 深潜：第 13 章的 Host Source/Resident/Hot 三层、resolver/gather、投机并集、PCP 与 AscendStore 组合。
10. 最后对照设计文档：`disaggregated_prefill.md`、`KV_Cache_Pool_Guide.md`、`kvpp.md`、`layerwise_and_sparse_kv_cache_offloading.md`。

### 10.2 按问题直接定位

| 你想解决的问题 | 先看 | 关键钩子 / 类 |
| --- | --- | --- |
| [PD](#term-pd) 的 KV 传不过去 | 第 4.2 / 4.3 节 | `request_finished`、`get_meta_msg`、`DONE_RECVING` |
| 池化命中率低 | 第 5.3.1 / 5.4.5 节 | `PoolKey`、`AscendStoreCoordinator`、`LoadSpec` |
| 请求结束但 [block](#term-block-page) 不释放 | 第 4.2 / 5.3.3 节 | `delay_free_blocks`、`InFlightSaveBlockTracker`、`finished_sending` |
| [Offload](#term-offload) 读到半写数据 | 第 6.1 / 6.2 节 | `stream.wait_stream`、`handle_preemptions` |
| HiSparse / 池化组合启动失败 | 第 4.5 / 6.4 节 | `AscendMultiConnector` 的 [HMA](#term-hma) 与 shutdown 顺序 |
| V4.1-Flash 的 KV 怎么配 | 第 12 章 | `MooncakeConnectorV2`、`MultiConnector`、`AscendStoreConnector` |
| HiSparse 怎么省显存 / 怎么调 | 第 13 章 | `HiSparseConnector`、resolver、`host_pool_gib` |
| 想接新存储后端 | 第 5.4.4 节 | `Backend` 抽象、`layerwise_data_plane` |

## 11 总结

> **一句话**
>
> vLLM-Ascend 的 KV Connector 已经形成“**[PD](#term-pd) P2P + KV Pool + [Offload](#term-offload) + 稀疏/层并行**”四象限，核心竞争力在 Ascend 硬件上的批量地址计算、层间 overlap、[MemFabric](#term-memfabric)/Mooncake 双传输与多级池化；当前主要技术债是**旧版单体实现与新 V2 内核并存、失败恢复语义不完整、组合矩阵过大**。

如果把这份文档压缩成三句话：

1. **控制面与数据面分离**是所有连接器的共同骨架：scheduler 只做准入、元数据与释放决策，worker 线程负责地址计算与搬运。
2. **Pull 与 Push 是同一内核的两种时序**：Pull 让 D 掌握节奏、P 延迟释放；Push 让 P [逐层](#term-layerwise)推送、D 提前分配。选择取决于 overlap 需求与失败恢复成本。
3. **池化与卸载的本质都是“用更便宜的介质换显存”**：池化还要解决跨实例的 key 身份与 [quorum](#term-quorum)，卸载还要解决“何时搬、搬多少、能否预取”。

下一步最值得投入的是：统一 V2 内核、补齐 recompute/抢占/失联恢复、把层间 overlap 和零拷贝推广到所有路径，并建立可验证的拓扑/模型/后端矩阵。

## 12 DeepSeek-V4.1-Flash KV 配置实战

这一章把前面的连接器机制落到一个具体型号：DeepSeek-V4.1-Flash。官方教程给出的 PD 与池化示例都以 `MooncakeConnectorV2` 的**默认非 layerwise Pull** 为基线；理解这套配置，可以把第 03 章的钩子、第 04 章的 Pull 流程与第 05 章的池化逻辑串成一条完整链路。

> **先给结论**
>
> **最简 PD**：P 侧 `kv_role=kv_producer`、D 侧 `kv_role=kv_consumer`，两侧同一个 `MooncakeConnectorV2`，只给一个 `kv_port` 基址即可；不写 `kv_connector_extra_config` 就是默认 Pull。
>
> **加全局前缀复用**：在外层换成 `MultiConnector`，组合 `MooncakeConnectorV2` 与 `AscendStoreConnector`（Memcache 后端）；Prefill 负责查池、加载、写入，Decode 负责接收 P2P KV。
>
> **V4.1-Flash 的约束**：DSA/MLA + DSpark 5 个投机 token；Prefill 开 prefix caching，Decode 关 prefix caching 并开 recompute scheduler；`kv_load_failure_policy` 保持 `"fail"`，不要套用 `recompute`。

### 12.1 场景、拓扑与配置目标

DeepSeek-V4.1-Flash 的 PD 部署有三个与 KV 配置直接相关的特征：

- **长上下文**：`--max-model-len 1048576`，KV block 为 `128` 个 token，前缀命中收益很高。
- **DSA/MLA + DSpark**：KV 布局含稀疏注意力/潜在缓存，DSpark 带 5 个投机 token；连接器注册时要处理 layer/group、DCP 分片与 indexer 复制因子。
- **角色分工**：Prefill 负责 prompt 与前缀缓存，Decode 只负责逐 token 生成；Prefill 开 `--enable-prefix-caching`，Decode 关闭并启用 `recompute_scheduler_enable`。

| 角色 | DP / TP / EP | API 端口 | KV handshake 端口 | `kv_port` | KV 角色 |
| --- | --- | --- | --- | --- | --- |
| Prefill | 8 / 1 / 8 | 7100-7107 | 26010-26017 | 26010 | `kv_producer` |
| Decode | 8 / 1 / 8 | 7100-7107 | 27010-27017 | 27010 | `kv_consumer` |

两个角色跑在不同节点上，因此可以复用相同的 API 端口和 DP RPC 端口；真正需要区分的是 `kv_port` 基址。连接器会在这个基址上按 DP/TP/PCP rank 展开实际端口，所以同一角色的所有 rank 用同一个基址，P/D 之间必须错开。

### 12.2 完整 KV 配置示例

下面所有 JSON 都是 `--kv-transfer-config` 的取值；其余 `vllm serve` 参数（模型路径、EPLB、Engram、DSpark、编译配置等）沿用官方教程，不在本章重复。

#### 12.2.1 基础 PD：默认 Pull

**Prefill：**

```json
{
  "kv_connector": "MooncakeConnectorV2",
  "kv_role": "kv_producer",
  "kv_port": 26010
}
```

**Decode：**

```json
{
  "kv_connector": "MooncakeConnectorV2",
  "kv_role": "kv_consumer",
  "kv_port": 27010
}
```

这里没有 `kv_connector_extra_config`，因此连接器使用默认值：`use_layerwise=false`（Pull）、`pull_transfer_mode="request"`、`kv_load_failure_policy="fail"`。P 在 `request_finished` 时延迟释放源 block，D 通过 `get_meta_msg` 取 P 的地址表后提交批量 READ，完成后发 `DONE_RECVING`。

#### 12.2.2 加 Memcache 池化：MultiConnector

如果还需要跨实例的前缀复用，官方示例用 `MultiConnector` 组合 `MooncakeConnectorV2`（P→D）与 `AscendStoreConnector`（Memcache 池）。**Prefill 的 AscendStore 负责查池、加载和写入；Decode 只负责接收 P2P KV。**

**Prefill：**

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_producer",
  "kv_load_failure_policy": "fail",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": 26010
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
          "backend": "memcache",
          "lookup_rpc_port": "0",
          "use_layerwise": false
        }
      }
    ]
  }
}
```

**Decode：**

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_consumer",
  "kv_load_failure_policy": "fail",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": 27010
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "backend": "memcache",
          "lookup_rpc_port": "0",
          "use_layerwise": false
        }
      }
    ]
  }
}
```

`kv_load_failure_policy` 放在 `MultiConnector` 顶层，官方示例保持 `"fail"`。池化侧还需要 MetaService 与每个节点的 `mmc-local.conf`；官方示例给每个 LocalService 配置 `25GB` DRAM，八个 worker 合计约 `200 GiB/节点`，两个节点约 `400 GiB`，并可选开启 SSD tier。

#### 12.2.3 拓扑变体：换硬件时只改少数参数

| 硬件 / 拓扑 | Prefill | Decode | P / D `kv_port` | 传输模式 |
| --- | --- | --- | --- | --- |
| 950DT · DP8/TP1/EP8 | 8 DP rank | 8 DP rank | 26010 / 27010 | 默认 Pull（`request`） |
| A3 · DP4/TP1/PCP4 | 4 DP rank，每 rank PCP4 | 8 DP rank | 30000 / 30100 | 默认 Pull |
| A2 · DP2/TP1/PCP4 | 2 DP rank，每 rank PCP4 | 8 DP rank | 30000 / 30100 | `pull_transfer_mode="batch"` |

A2 的示例在 `kv_connector_extra_config` 里额外写了 `{"pull_transfer_mode": "batch"}`：完成通知按批次栅栏聚合，而不是逐请求回报。这不是默认值；如果换成 A2 拓扑，要按官方示例显式加上，否则仍是 `request`。

#### 12.2.4 参数与默认值

| 参数 | 默认值 | V4.1 示例值 | 说明 |
| --- | --- | --- | --- |
| `kv_connector` | `None` | `MooncakeConnectorV2` / `MultiConnector` | 不设置就不启用 KV 传输 |
| `kv_role` | `None` | P `kv_producer`；D `kv_consumer` | 设置 connector 后必须显式指定 |
| `kv_port` | `14579` | 26010 / 27010（950DT） | 控制端口基址，按 rank 展开；P/D 必须错开 |
| `kv_load_failure_policy` | `"fail"` | `"fail"` | V4.1 官方示例保持 fail；不要用 recompute |
| `use_layerwise` | `false` | `false` | false = Pull；true = Push/逐层 |
| `pull_transfer_mode` | `"request"` | `"request"`；A2 用 `"batch"` | Pull 的完成回报粒度 |
| `backend` | `"mooncake"` | `"memcache"` | AscendStore 的存储后端 |
| `lookup_rpc_port` | 无默认，池化必填 | `"0"` | 调度器与 worker 的本地 IPC 标识 |
| `enable_lookup` | producer/both 默认 true；consumer 默认 false | Prefill 默认 true；Decode 默认 false | 是否查询 KV Pool |
| `save_decode_cache` | `false` | `false` | 是否保存 Decode 侧完整 KV block |

### 12.3 调度流程：从初始化到持久化

下面按一次请求的执行时序拆成六个阶段。前两个阶段发生在请求到达之前/到达时，后四个阶段覆盖命中、未命中、淘汰与写入。把这张图和第 04 章的 Pull 时序对照，可以看到 `MultiConnector` 只是在 P2P 之外多挂了一条池化支路。

```mermaid
sequenceDiagram
    autonumber
    participant Proxy
    participant PS as Prefill Scheduler
    participant PW as Prefill Worker
    participant Pool as Memcache Pool
    participant DS as Decode Scheduler
    participant DW as Decode Worker
    participant TE as Mooncake TE

    Proxy->>PS: prefill request
    PS->>PS: 本地前缀命中？
    PS->>Pool: AscendStore lookup（enable_lookup=true）
    Pool-->>PS: hit_length / tail boundaries
    alt 池命中
        PS->>PW: start_load_kv
        PW->>Pool: get(prefix KV)
        Pool-->>PW: KV 数据
    end
    PS->>PW: 计算剩余 prefill
    PS->>PW: wait_for_save
    PW->>Pool: put(prefix KV)
    PS-->>Proxy: 首 token + kv_transfer_params
    Proxy->>DS: decode + params
    DS->>DW: start_load_kv
    DW->>PS: get_meta_msg
    PS-->>DW: 地址 / stride / 拓扑
    DW->>TE: batch READ（P HBM → D HBM）
    TE-->>DW: 完成
    DW-->>DS: finished_recving
    DS->>PS: DONE_RECVING
    PS->>PS: finished_sending → 释放 block
    DS->>DS: 继续 decode
  
```

*图 12-1 · V4.1-Flash「Prefill 池化 + Decode Pull」的端到端时序*

#### 12.3.1 KV Cache 初始化：先把“地址表”准备好

模型加载完成后，vLLM 按 `block_size=128`、`max-model-len=1048576` 和 `gpu-memory-utilization` 分配 KV block。随后连接器进入注册阶段：

1. **P/D worker 注册 KV。** `register_kv_caches` 逐层计算基址、块长、stride、block 形状、group index、DCP 分片标志与 indexer 复制因子；对 MLA/DSA 的 packed 布局会尝试合成整页描述符，避免逐组件拼地址。
2. **注册传输区间。** P2P 走 Mooncake TransferEngine，把设备内存区间注册进去；AscendStore 走 `BufferDescriptor`，把 Host/Device 区间注册给 Memcache 后端。
3. **启动控制线程。** P 侧启动 metadata ROUTER/发送线程与延迟释放队列；D 侧启动接收线程、DONE 通知线程与 lease 心跳。
4. **启动池化服务。** Prefill 的 rank0 worker 启动 `LookupKeyServer`；每个 worker 初始化 Memcache LocalService，`lookup_rpc_port="0"` 标识调度器与 worker 之间的 IPC；两个节点共用同一个 MetaService。

初始化完成后，P 已经能对外回答“我这层 KV 的地址是什么”，D 已经能回答“我要读哪一段”，池化侧也已经知道“哪些 key 可查、往哪写”。这三个能力分别对应后面的 P2P、池化命中与持久化。

#### 12.3.2 请求路由与前缀匹配：先决定“值不值得复用”

请求先到 PD proxy。**proxy 负责把 prefill 发给 P、decode 发给 D**；真正的“前缀匹配”发生在 P 的 scheduler：

1. **本地前缀缓存。** Core 先看本地 prefix cache 能否命中；命中部分直接复用，不进入连接器。
2. **池化查询。** P 的 `get_num_new_matched_tokens` 调 `LookupKeyClient`，通过 IPC 找到 `LookupKeyServer`，再走 `AscendStoreCoordinator` / Memcache `exists`。key 里包含模型、TP/DCP/PP、KV group、cache family 与 block hash；同一段 token 在不同并行切分下不会误命中。
3. **裁剪命中长度。** scheduler 会按 DSpark 末块、末尾 block、压缩组粒度做裁剪；只返回“可以安全加载”的 token 数，并保留 `tail_key_boundaries` 供 worker 使用。
4. **Decode 侧匹配。** D 的 `get_num_new_matched_tokens` 看到 `do_remote_prefill=True`，直接把 prompt 长度当作外部 token 数；本示例中 D 的 AscendStore 是 `kv_consumer` 且 `enable_lookup=false`，因此 D 不查池，只准备接收 P2P KV。

#### 12.3.3 命中分支：池化命中与 P2P 命中

“命中”在这套配置里有两层：P 的池化命中，以及 D 的 P2P 命中。两者的处理链路不同。

| 命中类型 | 发生位置 | 关键动作 | 完成信号 |
| --- | --- | --- | --- |
| **池化命中** | Prefill scheduler / worker | `LoadSpec` → `update_state_after_alloc` → `start_load_kv` → Memcache `get`；同步或异步加载，然后继续计算剩余 token | `finished_recving`（异步）或同步返回；随后 `wait_for_save` 写回 |
| **P2P 命中** | Decode scheduler / worker | `_reqs_need_recv` → `ReqMeta` → `MooncakePullRecvingThread` → `get_meta_msg` → batch READ | `finished_recving` → D 发 `DONE_RECVING` → P `finished_sending` |

池化命中时，P 只加载命中部分，剩余的 prompt 仍然要算；加载与计算可以重叠（`load_async` 时）。P2P 命中时，D 的 prompt 全部视为外部 token，D 不重复 prefill；如果 `num_external_tokens == 0`，D 直接通知 P 释放，避免 P 的 block 被无意义地钉住。

#### 12.3.4 未命中分支：正常 prefill 与失败路径

未命中通常有三种：

- **池化未命中、P2P 正常**：P 正常 prefill，`request_finished` 生成 `kv_transfer_params` 并延迟释放；D 通过 Pull 拉取。P 的 prefix KV 在 `wait_for_save` 时写入池。
- **D 侧没有可拉取的 KV**：如果 P 没有产生传输参数，D 只能本地重算；本示例通过 Decode 的 `recompute_scheduler_enable` 把请求回到 P 重算，而不是依赖连接器的 `recompute` 策略。
- **加载失败**：本配置 `kv_load_failure_policy="fail"`，请求直接失败，不会静默降级；这是 V4.1 官方示例的选择，因为 `recompute` 对 DeepSeek V4 这类混合/稀疏注意力并不可用。

> **不要把两个 recompute 混在一起**
>
> `kv_load_failure_policy="recompute"` 是**连接器**的失败回退；Decode 的 `recompute_scheduler_enable` 是**调度器**的 PD 重算策略。V4.1 官方示例保留前者为 `fail`，只启用后者。

#### 12.3.5 内存淘汰与延迟释放：三层回收

“淘汰”在这套系统里不是单一策略，而是三层：

| 层级 | 触发条件 | 行为 | 与连接器的关系 |
| --- | --- | --- | --- |
| **HBM block pool** | 显存不足、prefix cache 需要新 block、请求被抢占 | vLLM 回收空闲 block；必要时抢占/重算；Decode 侧由 recompute scheduler 接管 | 连接器延迟释放会暂时增加占用；`request_finished` 返回 `delay_free_blocks=True` 时 block 不能立刻复用 |
| **P2P 源 block** | D 完成读取、请求取消、lease 过期 | P 的 sending thread 收到 `DONE_RECVING` 后转成 `finished_sending`；lease 过期强制释放 | Pull 的核心安全机制；D 侧还有 heartbeat 续租 |
| **池化容量** | Memcache DRAM/SSD 达到预算、后端自身淘汰策略触发 | 由 Memcache/Mooncake Store 后端管理容量；官方示例每 LocalService 25GB DRAM，节点约 200GiB | 连接器只负责 `put/get` 与完成确认，不在连接器内实现池内 LRU |

另外还有一层“保存中的 block”账本：`InFlightSaveBlockTracker` 会在 `wait_for_save` 时 `retain` 住 block，等所有 worker 的 `completed_events` 达到 quorum 后再释放。它防止“请求已经结束、后台 put 还在读 block”的覆盖问题。

#### 12.3.6 池化持久化与完成确认：写入共享池，而不是落盘

这里的“持久化”指把 KV 写入 Memcache 共享池，供其它请求/实例复用，不是 checkpoint 落盘。一次写入的时序是：

1. `build_connector_meta` 为需要保存的请求生成池化 `ReqMeta`，并调用 `retain_blocks_for_save` 钉住源 block。
2. `wait_for_save` 记录一个 `torch.npu.Event`，调用 `send_thread.add_save_batch(requests)` 返回写栅栏；下一个 step 的 `wait_for_previous_save` 轮询，避免 buffer 被覆盖。
3. 发送线程按 `store_mask`、saved offset、null block 过滤，按 TP/PCP/DCP 分片去重后调用 `put`；完成后生成 `BlockStored` 事件。
4. worker 的 `completed_events` 回到 scheduler；`InFlightSaveBlockTracker.complete` 达到 `expected_worker_count` 后释放 block，整个保存生命周期结束。

与此同时，P2P 路径仍在并行推进：P 的 `request_finished` 已经返回传输参数，D 在 Pull；D 完成后发 `DONE_RECVING`，P 才真正释放源 block。池化 put 与 P2P 读是两条独立的完成链，`AscendMultiConnector` 负责把两者在同一个 worker 里 fan-out，并在需要共享 buffer 时协调槽位释放。

### 12.4 性能特性

官方教程给出的是配置与拓扑，不是 benchmark 数字；下面的“收益/代价”是机制层面的，不应直接当成某个硬件上的实测值。

| 机制 | 收益 | 代价 / 注意 |
| --- | --- | --- |
| **非 layerwise Pull** | 按请求/块批量 READ，控制消息少；D 掌握读取节奏；实现简单、恢复路径成熟 | 没有逐层 overlap；P 要持有 KV 到 D 读完；首 token 后 D 仍要等一次批量传输 |
| **Prefill 池化查询** | 跨实例复用前缀，直接减少 prefill token；长上下文/多轮场景收益明显 | 每次请求多一次 IPC/池查询；未命中时有额外开销；池容量与带宽成为新瓶颈 |
| **Memcache DRAM 池** | Host DRAM 比 HBM 便宜且容量大；官方示例每节点约 200GiB，可加 SSD tier | 占用主机内存；与 Engram offload 共享预算；池满后由后端淘汰，命中率会波动 |
| **`pull_transfer_mode="request"`** | 按请求报完成，尾延迟可控，便于定位单个请求 | 请求多时控制消息更频繁；A2 示例改用 `batch` 聚合 |
| **V4.1 角色参数** | P 的 `max-num-batched-tokens=8192` 偏吞吐；D 的 `384` 偏低延迟；D 开 recompute scheduler | P/D 参数不能照抄；D 关闭 prefix caching，依赖 P 侧缓存与重算 |

### 12.5 边界场景处理

| 场景 | 系统行为 | 建议 |
| --- | --- | --- |
| 零外部 token | D 没有可拉取的 KV，直接通知 P 释放，避免 block 泄漏 | 确认 `kv_transfer_params` 完整；不要手工省略 `remote_*` 字段 |
| 池化 partial hit / 尾块边界 | 按 DSpark 末块、末尾 block、压缩组粒度裁剪；`tail_key_boundaries` 交给 worker | 不要绕过 scheduler 直接按 token 数加载 |
| 池服务不可用 / lookup 失败 | 按 miss 处理；若加载失败且策略为 `fail`，请求失败 | 先查 MetaService、`mmc-local.conf`、`lookup_rpc_port` |
| P/D TP/PCP/DCP 不一致 | V2 在 handshake 时校验 TP rank/层索引；DCP 不一致可能直接拒绝 | P/D 的并行拓扑、layer ownership 必须匹配；不要只改 `kv_port` |
| P 被抢占 | Pull 下 P 延迟释放/lease 可回收；Push 下 P 抢占尚未支持 | V4.1 默认 Pull；不要为了 overlap 盲目切 Push |
| D 取消请求 | D 仍会发完成通知，P 释放 block | 监控 `failed_recving` 与 lease 过期日志 |
| lease 过期 | P 强制释放，避免永久占用 | P/D 的 `kv_lease_duration` 必须一致（至少 6 秒） |
| 端口冲突 | `kv_port` 基址按 rank 展开，DP 段可能重叠 | P/D 用不同基址；同机多实例统一规划；检查防火墙 |
| 池容量耗尽 | Memcache 后端淘汰；连接器不保证命中 | 观察命中率与 DRAM 使用；按需加 SSD tier 或扩容 |
| `kv_load_failure_policy=recompute` | V4.1/DeepSeek V4 路径不支持 | 保持 `fail`；用 Decode 的 recompute scheduler 做 PD 重算 |

### 12.6 与其他 KV 配置的差异

| 配置 | 数据面 | 典型用途 | 与本章配置的差异 |
| --- | --- | --- | --- |
| `MooncakeConnectorV1` | Pull/旧版单体 | 存量部署 | 静态拓扑参数更多；与 V2 有重复逻辑；新部署优先 V2 |
| `MooncakeConnectorV2` 默认 Pull | D READ P HBM | V4.1 官方基线 | 本章的基础 PD 配置；动态 handshake、lease、DONE |
| V2 + `use_layerwise=true` | P 逐层 WRITE D | 追求层间 overlap | 控制面更复杂；P 抢占/失联恢复有限；V4.1 教程未采用 |
| `AscendStoreConnector` 单独 | 池化 put/get | 纯前缀复用，无 PD | 没有 P→D 传输；P 查池/写池，适合单实例或共享池 |
| `MultiConnector`（V2 + AscendStore） | P2P + 池化 | 本章的池化 PD | 多一条池化支路与 MetaService；P 查池/写池，D 接收 P2P |
| `MooncakeD2RHConnectorV1` | P HBM→D DRAM→D HBM | 特定拓扑/两跳 | 多一跳，P 第一跳后即可释放；V4.1 默认不用 |
| `kv_load_failure_policy=recompute` | 失败回退 | 可重算的模型 | V4.1 不适用；本章保持 `fail` |

### 12.7 上线检查清单

1. P/D 两侧 `kv_connector`、`kv_role`、`kv_port` 成对配置；P/D 基址不同，防火墙放通端口段。
2. P 开 `--enable-prefix-caching`，D 关闭并确认 `recompute_scheduler_enable`；不要把两者互换。
3. `kv_load_failure_policy` 保持 `"fail"`；不要用 `recompute` 替代 Decode 的 recompute scheduler。
4. 池化部署先起 MetaService，再起 P/D；两个节点共用同一个 MetaService，`mmc-local.conf` 的 `dram.size` 与主机内存预算匹配。
5. `lookup_rpc_port` 在同一服务内保持一致；独立服务共用 RPC 目录时使用不同值。
6. 启动 PD proxy，确认所有 API 端口健康，再发请求；观察 `finished_sending`、`DONE_RECVING`、lease 过期与池命中率。
7. 先用小流量验证命中/未命中、零外部 token、请求取消与 P 重启；不要直接按 peak 压测。

## 13 HiSparse 深度分析

第 6.4 节给的是 HiSparse 的定位；这一章把它展开成一条完整的数据通路。核心结论是：**HiSparse 不是“整块 KV 搬到 CPU”的普通 offload，而是面向稀疏 MLA/SFA 长上下文的“行级 KV 分层”**。它把完整稀疏 KV 行镜像在 Host，在 NPU 上保留 Resident 与 Hot 两级缓存；每步 attention 只把 top-k 选中、且不在 NPU 的行从 Host 回填到 Hot。

> **先给结论**
>
> **Host Source 存全量，Resident 存最近，Hot 存当前工作集**。resolver 每步先把同一请求所有 query 行（含投机 draft）选中的行做并集保护，再驱逐 LRU 槽，gather 只搬缺失行，最后用 HostMirror 保证 Host 镜像不过期。
>
> 它的收益是长上下文下的 HBM 容量；代价是 Host 带宽、resolver/gather 开销、跨 TP 写同步，以及硬件/格式/PCP/PD 组合约束。

### 13.1 功能与设计目标

稀疏注意力每步只选 top-k 个历史行，但传统实现仍要把整段 KV 放在 HBM。上下文到 1M 时，HBM 主要被 KV 占满。HiSparse 的假设是：**没被 top-k 选中的行，不需要常驻 HBM**。于是它把 KV 分成三层：

| 层级 | 位置 | 内容 | 作用 |
| --- | --- | --- | --- |
| **Host Source** | Host DDR | 完整的稀疏 MLA KV 行镜像（Main + Indexer） | 全量后备，miss 时回填 |
| **NPU Resident** | NPU HBM | 最近使用的 KV 行 | 一级快速命中 |
| **NPU Hot** | NPU HBM | 从 Host 回填的 per-request 工作集 | 二级快速命中 |

设计目标可以拆成四条：

- **只保留工作集**：Resident + Hot 只覆盖最近/当前请求需要的行，而不是全量历史。
- **只搬缺失行**：resolver 先查 Resident 与 Hot，gather 只把 miss 的行从 Host 搬到 Hot，避免整块 offload 的放大。
- **不破坏稀疏语义**：top-k 选中哪些行，attention 就必须看到哪些行；Host Source 必须完整，写回必须及时。
- **与投机解码共存**：同一请求所有 query token（包括 draft）的选中行先做并集保护，再驱逐 LRU，避免 draft 之间互相踢行。

### 13.2 总体架构：Host Source、Resident、Hot

```mermaid
flowchart TB
    A["Attention 选择 top-k 行"] --> R{"Resolver<br/>查 Resident / Hot"}
    R -->|Resident 命中| RES["NPU Resident"]
    R -->|Hot 命中| HOT["NPU Hot"]
    R -->|未命中| G["Gather 缺失行"]
    HOST[("Host Source<br/>完整 KV 镜像")] --> G
    G --> HOT
    RES --> ATT["Attention 计算"]
    HOT --> ATT
    ATT --> W["新 KV 写入"]
    W --> RES
    W --> M["Host mirror 写回"]
    M --> HOST
  
```

*图 13-1 · HiSparse 的行级 KV 分层与回填路径*

这张图里有三条容易混淆的“写”：

- **写入 Resident**：新算出的 KV 行先进入 NPU 的常驻缓存，供后续 step 直接命中。
- **写入 Hot**：从 Host 回填的缺失行进入 Hot，attention 在当前 step 读取。
- **写回 Host**：新 KV 行必须 mirror 回 Host Source，否则 Host 镜像会过期；HostMirror 负责把写回与 draft/输出收尾排序。

Main KV 与 Indexer KV 都在 Host Source 中；A2/A3 使用 INT8 C8（Main KV 存 INT8，RoPE 为 BF16，scale 为 FP32；Indexer KV 为 INT8 + FP16 scale）。950PR/950DT 使用 BF16 或 native C8（E4M3FN + FP32 scale），Main/Indexer 的 dtype 可以独立选择。C8 单行是 656B：512B NoPE + 128B RoPE + 16B scale。

### 13.3 执行流程

#### 13.3.1 初始化：Host 池、映射与 DMA

1. **配置检查。** `hisparse_config` 打开，`eager_host_mirror=true`；`host_pool_gib` 指定 Host 池大小，`device_buffer_size` 指定每请求 Hot 行容量。
2. **后端选择。** A2/A3 走 arch22 resolver；950PR/950DT 走 SIMT resolver；需要对应 CANN/HDK 与自定义算子。
3. **Host 池分配。** 单实例用 `allocate_mapped_host` 分配 pinned、页对齐的 Host 内存并建立 AIV/DMA 映射；共享/PD 场景用 `MemFabricSharedHostRegion`，TP0 申请物理池，其他 rank 只拿同一虚拟地址的元数据视图；池按 1GiB 向上取整。
4. **Worker 初始化。** `HiSparseConnector` 的 scheduler 侧完全复用 Core；worker 侧换成 `AscendHiSparseConnectorWorker`，要求 `kv_cache_config.hisparse_host_num_blocks` 非空。
5. **DMA 初始化。** `_init_dma` 注入 Ascend DMA 与 `RecycledGroupInvalidator`；`swap_blocks_batch` 注册 D2H/H2D 批量拷贝。
6. **Workspace 预分配。** resolver scratch 在 profiling/图捕获前分配，保证地址固定；C8 的 attention 长度表也一并纳入显存统计。
7. **Host mirror 准备。** Core 维护 Host 镜像；`HostMirrorConnector` 负责把 Host 写回与 draft/输出收尾排序。

#### 13.3.2 每步 decode：resolver → gather → attention

1. **选行。** 稀疏 attention 产生 top-k `global_indices`。
2. **resolver。** `hisparse_resolve_residency` 接收 `global_indices`、`hot_block_table`、`lru_slots`、`request_state_indices`、source/resident block table 等。
3. **保护并集。** 同一请求所有 query 行（含 draft）选中的 token 先做并集保护，防止后续 LRU 驱逐把即将使用的行踢掉。
4. **驱逐 LRU。** 在保护并集之外按 LRU 槽驱逐；输出 `hot_indices`、`swap_host_physical_rows`、`swap_device_physical_rows`、`swap_counts` 等计划。
5. **gather。** `hisparse_gather_compact` / `hisparse_gather_plan` 按计划把 Host 行拷到 Hot；Host 地址通过 `MappedHostTensor.address_of` 换算成设备可访问 DVA。
6. **attention。** Resident/Hot 命中行直接参与计算；未命中行已经在 Hot 中。
7. **写回。** 新 KV 写入 Resident/Hot，并 mirror 到 Host；`hisparse_invalidate_written_slots` 让刚写入的 slot 在 Hot 表中失效，避免后续读到旧行。
8. **跨 TP 同步。** 共享 Host 模式下 TP0 是唯一 writer；`_finish_previous_step` 先等 `host_write_event`，再在 TP 组内广播写完成，保证其他 rank 读 Host 前数据已落盘。

#### 13.3.3 写回与失效：Host 镜像不能过期

Host Source 是 miss 时的唯一数据源，所以新 KV 必须及时写回。这里有三道保护：

- **HostMirror 排序。** `HostMirrorConnector` 只在 decode-only、有 sync KV load、没有 prefill 的 forward 上走直接镜像；它把 Host 写回推迟到 draft 之后，通过 event 让输出流等待。条件不满足时回退内层连接器，不改变原有行为。
- **写入 slot 失效。** `hisparse_invalidate_written_slots` 把刚写入的 slot 在 Hot 表中标记失效，防止后续 resolver 命中旧行。
- **回收页失效。** Host 页被回收/改写时，`RecycledGroupInvalidator` 在 A5、JIT warmup、非 capture 条件下批量失效；否则回退 Core 的逐块失效。

#### 13.3.4 投机解码：所有 query 行一起看

投机解码会一次验证多个 draft token。如果逐个 token 做 resolver，可能出现“draft A 刚回填、draft B 驱逐、A 又回填”的抖动。HiSparse 的做法是：**同一请求所有 query token（包括 draft）的选中行先做并集，再统一驱逐**。`device_buffer_size` 必须能容纳这个去重后的并集，否则 Hot 容量不足。

`HostMirrorConnector` 还会检查 draft 层与 target 层的 Host 地址区间不重叠、draft 组的 index group 完整落在 draft 集合内，以及 Resident cache 是 `hot_backing` 上的合法页切片；任一条件不满足就放弃 direct 镜像，回退内层连接器。

#### 13.3.5 PCP：请求分片 decode

PCP > 1 时：

- 每个 worker 有**私有 Host 池**，`host_pool_gib` 要按 worker 预算。
- `PCPHiSparseConnector` 把 query 元数据、写请求、mirror staging 按 PCP rank 适配。
- gathered 行包含 padding，`hisparse_write_target` 不能直接用 Core 的 decode 行数上限截断。
- 写完成需要全局同步；PCP rank 的 write mask 决定哪些 rank 负责写。

#### 13.3.6 与 PD / AscendStore 组合

HiSparse 可以和 Mooncake V2、AscendStore 组合，但有严格顺序与角色约束：

- **HiSparse + Mooncake V2（MemFabric）**：HiSparse 必须排在 `MooncakeConnectorV2` 之前；否则 Pull 之前 Host Source 尚未绑定，启动期直接报错。
- **HiSparse + AscendStore**：单节点 colocated P/D，`kv_both`，只允许这两个子连接器；AscendStore 用 Memcache，`load_async=true`，`use_layerwise=false`，`discard_partial_chunks=true`，Memcache `protocol=host_tcp`。
- AscendStore 负责保存/恢复 Host Source 与 NPU Indexer 页；HiSparse 负责 Host Source、Resident、Hot 的管理。
- 该组合下 FULL graph 不支持；PCP>1 时用 request-sharded decode 配置。

### 13.4 代码实现

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| [connector.py](../vllm_ascend/hisparse/connector.py) | 连接器门面 | Scheduler 复用 Core；Worker 换成 Ascend 实现；要求 Host 池块数 |
| [worker.py](../vllm_ascend/hisparse/worker.py) | Ascend worker | `initialize`、`_init_dma`、`_restore_pages`、`_finish_previous_step` |
| [host_pool.py](../vllm_ascend/hisparse/host_pool.py) | Host 池与映射 | `MemFabricSharedHostRegion`、`MappedHostTensor`、`AscendHiSparseOffloadManager`、安装补丁 |
| [backend.py](../vllm_ascend/hisparse/backend.py) | Ascend 后端 | DMA、H2D 映射、workspace、C8 几何校验、`swap_blocks_batch` |
| [cache_ops.py](../vllm_ascend/hisparse/cache_ops.py) | 核心算子 | resolver、gather、invalidate、Triton/AscendC kernel |
| [binding.py](../vllm_ascend/hisparse/binding.py) | 视图与 C8 绑定 | 对齐 cache view、Indexer C8、物理索引 |
| [host_mirror.py](../vllm_ascend/hisparse/host_mirror.py) | Host 镜像排序 | decode-only、draft defer、draft/target 地址不重叠 |
| [pcp.py](../vllm_ascend/hisparse/pcp.py) | PCP 适配 | query 元数据、write mask、gathered staging |
| [c8.py](../vllm_ascend/hisparse/c8.py) | C8 布局 | 656B 行：512B NoPE + 128B RoPE + 16B scale |
| [recycled_invalidate.py](../vllm_ascend/hisparse/recycled_invalidate.py) | 回收失效 | A5 + JIT + 非 capture 时批量失效，否则回退 Core |

最值得对照的三段代码：

- **resolver**：`hisparse_resolve_residency` 先保护并集，再驱逐 LRU，最后输出 swap 计划；所有输入都有严格的 dtype/形状/stride/容量校验，避免原生 kernel 越界。
- **gather**：`hisparse_gather_compact` 按 `miss_counts` 取每行前 n 个缺失项；`hisparse_gather_plan` 用 `miss_mask` 指定位置；Host 地址通过 `MappedHostTensor.address_of` 换算。
- **invalidate**：小批量、非 950 用 batched kernel；大批量按代价模型选择直接扫描或排序 + 二分；Host 页回收则走 `RecycledGroupInvalidator`。

DMA 方面：`swap_blocks_batch` 的 direction 由 `host_to_device_dma` 上下文决定；单批描述符上限 `2047`，超限自动拆批；提交失败会保留张量引用并要求重启 worker，避免在不确定的部分提交后继续写错页。

### 13.5 配置与组合

**1）单实例 HiSparse**：`--attention-config` 打开 Core HiSparse，`--kv-transfer-config` 选择 HiSparseConnector。

```json
{
  "indexer_kv_dtype": "bf16",
  "hisparse_config": {
    "eager_host_mirror": true
  }
}
```

```json
{
  "kv_connector": "HiSparseConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "host_pool_gib": 4
  }
}
```

A2/A3 用 `kv_cache_dtype=int8`、`indexer_kv_dtype=int8`；950PR/950DT 可用 BF16 或 native C8（`fp8`）。A3 + HDK 25.5.1 需要 MemFabric 提供 AIV Host 映射，在 HiSparse child 的 extra config 里加 `"transfer_backend": "memfabric"`。

**2）HiSparse + AscendStore**：用 `MultiConnector` 组合，父与两个子连接器都用 `kv_both`。

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "host_pool_gib": 4
        }
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "backend": "memcache",
          "load_async": true,
          "use_layerwise": false,
          "discard_partial_chunks": true
        }
      }
    ]
  }
}
```

Memcache 侧还需要 `protocol=host_tcp`，`eager_host_mirror=true`，单节点 colocated P/D；PCP 只支持 1 或 request-sharded decode 配置，FULL graph 不支持。

| 参数 | 作用 | 注意 |
| --- | --- | --- |
| `hisparse_config` | 启用 Core HiSparse | 需要支持的稀疏 Attention 后端 |
| `eager_host_mirror` | Core 维护 Host KV 镜像 | 保持 `true`；AscendStore 组合也要开 |
| `host_pool_gib` | Host 池大小（GiB） | PCP>1 时按 worker 预算 |
| `device_buffer_size` | 每请求 Hot 行容量 | 必须容纳投机验证的去重并集 |
| `kv_cache_dtype` / `indexer_kv_dtype` | Main/Indexer KV 格式 | A2/A3 INT8 C8；950 BF16 或 E4M3FN C8 |
| `transfer_backend` | HiSparse Host 分配器 | A3 HDK 25.5.1 用 `memfabric`；否则原生 ACL |
| `use_layerwise`（Mooncake V2） | Pull / Push | 默认 `false` Pull；true 为逐层 Push |

### 13.6 性能与调优

官方文档没有给 HiSparse 的 benchmark 数字；下面只谈机制层面的收益与代价，不把机制当成实测结论。

| 机制 | 收益 | 代价 |
| --- | --- | --- |
| Host Source + Resident/Hot | HBM 只保留工作集，长上下文容量大幅下降 | Host 带宽/延迟成为 miss 路径瓶颈 |
| 行级 refill | 只搬 top-k 缺失行，比整块 offload 精细 | resolver/gather 每步都有开销 |
| 投机并集保护 | 避免 draft 之间互相驱逐 | `device_buffer_size` 必须足够大 |
| C8 | Host/Hot 行更小，miss 带宽更低 | 需要 C8 模型与对应算子 |
| PCP | 请求分片，长 prefill 更并行 | 每 worker 私有 Host 池，内存按 PCP 放大 |
| 批量失效 | 减少小失效 kernel 次数 | 仅 A5/JIT/非 capture 启用，其他路径回退 |

调优顺序建议：先看 `vllm:hisparse_cache_misses_total`，miss 高说明 Hot 太小或 top-k 工作集太大；再调 `device_buffer_size` 与 `host_pool_gib`；长上下文优先 C8；PCP 场景按 worker 预算 Host 池。与 AscendStore 组合时，同时看 `vllm:external_prefix_cache_hits_total` 与 `vllm:ascend_store_load_get_keys_total`。

### 13.7 边界与失败场景

| 场景 | 行为 / 处理 |
| --- | --- |
| Host 池初始化失败 `Try HalMemCreate failed ret:6` | 并发初始化争抢连续物理页；检查 2MB 空闲块，必要时 drop caches/compact |
| topk 不能被 128 整除 | 不满足 SFA 约束，启动/运行报错 |
| `device_buffer_size` 太小 | 装不下投机并集，resolver 输入超 workspace 或运行失败 |
| C4 / TurboQuant | 当前不支持，仅 BF16/C8 |
| DCP | 不支持 |
| HiSparse + `sparse_kv_offload_config.enabled` | 互斥，不能同时开 |
| MemFabric PD 顺序错误 | HiSparse 必须在 MooncakeConnectorV2 之前，否则启动期 `ValueError` |
| PCP>1 | 每 worker 私有 Host 池；按 worker 预算 `host_pool_gib` |
| AscendStore + HiSparse | 单节点、`kv_both`、Memcache、`load_async=true`、`use_layerwise=false`、`discard_partial_chunks=true`、`protocol=host_tcp` |
| FULL graph | 组合 AscendStore 时 unsupported |
| DMA 批次 > 2047 | 自动拆批；提交失败保留张量并要求重启 worker |
| Host 页回收 | `RecycledGroupInvalidator` 批量失效；不满足条件回退逐块失效 |
| draft/target 地址重叠 | 放弃 direct Host mirror，回退内层连接器 |

### 13.8 与其他 KV 方案的差异

| 方案 | 粒度 | 解决的问题 | 与 HiSparse 的关系 |
| --- | --- | --- | --- |
| 普通 Offload | block/chunk | HBM→CPU/SSD 分层 | HiSparse 是行级、稀疏感知的，不是整块搬 |
| SparseKVOffload（SFA/DSA） | 行/尾块 + Copy-SFA | 冷 KV 主机池 + 热行 | 与 HiSparse 互斥，不能同时开 |
| AscendStore | block | 跨请求前缀复用 | 可与 HiSparse 组合；AscendStore 管 Host Source/Indexer 的存取 |
| Mooncake V2 PD | block/layer | P→D KV 传输 | 可与 HiSparse 组合；HiSparse 必须排在前面 |
| KVPP | layer | 历史 KV 按层分散到多 rank | 解决的是层分布，不是 Host/Hot 行缓存 |

### 13.9 总结

> **一句话**
>
> HiSparse 把“稀疏注意力的 top-k 选择”变成了 KV 分层管理的调度信号：**Host 存全量、Resident 存最近、Hot 存当前工作集**，resolver 每步只把缺失行搬进 Hot，再用 HostMirror 保证 Host 镜像不过期。它的收益是长上下文 HBM 容量，代价是 Host 带宽、resolver/gather 开销、跨 TP 写同步与硬件/格式/PCP/PD 组合约束。

## 14 术语与心智模型

这份分析会频繁出现 vLLM、昇腾并行和存储侧的专有名词。先把它们变成直觉，后面的代码路径会好读很多。本章按 **部署与并行**、**缓存与布局**、**传输与存储**、**框架与机制** 四组整理，每条给出“一句话解释 + 出现位置”。正文中首次出现的术语也做了就地解释。本表放在文末；正文中每节首次出现的术语都可以点击跳转到对应条目。

> **一个类比先建立全局图景**
>
> 把大模型推理想成**开卷考试**：*Prefill（预填充）*是把整本参考书读一遍并做好笔记，*Decode（解码）*是照着笔记一个词一个词写答案。这份笔记就是 **KV Cache**。笔记越厚越占桌面（HBM），而 KV Connector 就是**笔记的搬运与共享系统**：可以直接递到邻桌（P2P）、放进共享图书馆（KV Pool），或者收进抽屉和仓库（DRAM / SSD Offload）。

### 部署与并行

<a id="term-pd"></a>**P / D / PD 分离**：P = Prefill 实例，只处理 prompt，算力密集；D = Decode 实例，逐 token 生成，访存密集。把两者拆到不同实例部署即 **PD 分离**（disaggregated prefill），可按各自瓶颈独立扩缩容。*04 章*

<a id="term-tp"></a>**TP（张量并行）**：把同一层的权重按 head 或维度切到多张卡，每张卡只算一部分，再通过集合通信拼回结果。KV Cache 也因此按 head 被切分到各卡。

<a id="term-pp"></a>**PP（流水并行）**：按层切段，不同卡负责不同层的连续区间，前一段算完把激活传给下一段。本文里 PP 主要影响“层在哪个 worker 上”的映射。

<a id="term-dp"></a>**DP（数据并行）**：多份完整副本，各自跑不同请求。每个 DP rank 有独立的调度器与端口段，因此端口计算里会出现 `data_parallel_index`。

<a id="term-pcp"></a>**PCP（Prefill 上下文并行）**：把超长 prompt 的 **token 维**再切开，多个 rank 各算一段上下文。代码里的 `pcp_rank / pcp_size` 就来自这里。

<a id="term-dcp"></a>**DCP（Decode 上下文并行）**：在 decode 侧把 **KV 的上下文维**切到多张卡，每卡只存一段历史 KV。跨 DCP 传数据时必须按段重算地址，这是很多地址计算分支的来源。

<a id="term-mla"></a>**MLA（多头潜在注意力）**：DeepSeek 系使用的低秩压缩注意力：K/V 被压成一份 latent 向量，不再按 head 分成独立的 K 和 V。因此 MLA 的 KV 只有一份，TP 切分逻辑与普通注意力不同。

<a id="term-gqa-mha"></a>**GQA / MHA**：常规多头注意力（GQA 是多个 query head 共享一组 KV head）。KV Cache 会有独立的 K 和 V 两份，按 KV head 数切分。本文用 `use_mla` 区分这两类布局。

<a id="term-sfa-dsa"></a>**SFA / DSA（稀疏注意力）**：Sparse Flash Attention / DeepSeek Sparse Attention：每一步只挑 **top-k** 个历史 block 参与计算，而不是回看全部历史。它让 KV 天然分出冷热，是稀疏 offload 的前提。*06.5 节*

<a id="term-indexer"></a>**indexer（索引器）**：稀疏注意力里给历史 block 打分的“检索器”，输出每步要用的 top-k block 下标。indexer 自身的缓存很小但每步都要用，所以通常留在 HBM。

<a id="term-mamba"></a>**Mamba / SSM**：状态空间模型。它的“KV”不是按 token 排列的历史，而是固定大小的 recurrent state（含 conv state），搬运时要按状态块而不是按 token 块处理。

<a id="term-hybrid"></a>**Hybrid 模型**：同时包含 attention 层与 Mamba / 滑窗层的模型。vLLM 用多个 **KV group** 描述它们，连接器必须逐 group 处理，而不是假设只有一种布局。

<a id="term-kvpp"></a>**KVPP（KV Pipeline Parallel）**：把历史 KV 按**层**摊到多个 rank 上，每个 rank 只常驻一部分层的历史 KV，用前一层预取后一层。它不是连接器，但会改变 KV 的注册与搬运方式。*06.6 节*

### 缓存与布局

<a id="term-kv-cache"></a>**KV Cache**：每个 token 在每层产生的 Key/Value（MLA 下是压缩后的 latent）。它是自回归生成能复用历史的原因，也是长上下文下最占显存的部分。

<a id="term-prefix-kv"></a>**前缀 KV**：请求开头、被多个请求共享的 token 段所对应的 KV Cache。系统提示、few-shot 示例、多轮历史、RAG 上下文都可能成为前缀；如果两个请求的前缀一致，后一个请求可以直接复用这段 KV，跳过对应 token 的 Prefill。KV Pool 按 `block hash` 存储和命中前缀 KV；PD 分离中 P 算完前缀 KV 后传给 D。注意：前缀复用要求 token 序列一致，且 key 中还包含模型、TP/DCP/PP、KV group 等并行维度；Mamba/滑窗/压缩缓存还要处理状态块或尾部边界。

<a id="term-block-page"></a>**block / page**：调度与存储的最小粒度，默认一块 16 个 token（`block_size`）。本文中 block、page、chunk 三个词都围绕它：block 是调度单位，page 是布局单位，chunk 是一次搬运的块组。

<a id="term-block-table"></a>**block_table**：请求的**逻辑块号 → 物理块号**映射表。因为 block 可以离散分配，逻辑连续不等于物理连续，所有地址计算都要先过这张表。

<a id="term-slot"></a>**slot**：逻辑位置。例如 `slot_mapping` 表示“第 i 个 token 应写进哪个物理 slot”，Copy-SFA 还会把 top-k 行复制到固定的热行 slot 上。

<a id="term-storage-tiers"></a>**HBM / DRAM / SSD**：三级存储：HBM 是加速器显存（最快最小最贵），DRAM 是主机内存，SSD 是本地盘（最慢最大最便宜）。Offload 的所有策略都是在这三层之间做取舍。

<a id="term-pinned"></a>**pinned（锁页）内存**：被 OS 固定在物理页上、不会被换出的主机内存。NPU 的 DMA 可以直接读写它；普通 pageable 内存则需要驱动先拷到中转缓冲，多一次开销。

<a id="term-mmap"></a>**mmap / 共享区**：把同一块文件或物理内存映射到多个进程。调度器和所有 worker 映射同一份字节，所以调度器看到的 CPU 池就是 worker 正在读写的那块内存，不需要再同步内容。

<a id="term-gva"></a>**GVA（全局虚拟地址）**：MemFabric 给共享内存分配的跨进程统一地址。拿到 GVA 就能直接发起远端读写，不必再交换指针。代码里 layerwise 的 `gva` 数据面即基于此。

<a id="term-hnd-nhd"></a>**HND / NHD**：KV 张量的维度顺序。`NHD = [block, head, head_dim]` 是 vLLM 默认；`HND = [head, block, head_dim]` 把 head 提到最外层。HND 下按 head 做 TP 切片时每片地址连续，跨卡传输不必重排。

<a id="term-canonical-layout"></a>**canonical layout（规范布局）**：把不同并行方式、不同注意力后端产生的 KV 统一成同一种字节排布（本文是 `[num_blocks, page_bytes]` 的二维 int8 视图），这样池化与 offload 只需面对一种格式。

<a id="term-stride"></a>**stride（步长）**：相邻两个 block 起点之间的字节距离。地址 = 基址 + block_id × stride；stride 可能大于实际块长（中间有 padding），所以“块长”和“步长”必须分开记。

<a id="term-page-mapping"></a>**page mapping**：描述“一个逻辑页由本地哪个视图、按什么偏移覆盖”。只有当单个视图完整覆盖整页时才可用，否则给每个分量套偏移会算错地址。

### 传输与存储

<a id="term-mooncake-te"></a>**Mooncake TE（TransferEngine）**：Mooncake 的点对点传输引擎，负责注册内存区间并执行批量 READ/WRITE。本文里 P2P 的数据面基本都由它（或 MemFabric）承担。

<a id="term-memfabric"></a>**MemFabric**：华为的共享内存 / 远端内存传输框架，支持按 GVA 直接读写。`transfer_backend=memfabric` 时会替换掉 Mooncake TE。

<a id="term-links"></a>**HCCS / RoCE / UBoE**：三种链路：HCCS 是昇腾片间高速互联，RoCE 是以太网上的 RDMA，UBoE 是 UB 网络承载。选择哪条链路只影响带宽和延迟，不影响连接器语义。

<a id="term-stores"></a>**Mooncake Store / Memcache / Yuanrong**：AscendStore 支持的三种池化后端。Mooncake 偏分布式 KV Store（支持 SSD offload），Memcache 基于 MemFabric（支持 GVA 与 layerwise），Yuanrong 面向 openEuler 多节点与 Remote H2D。

<a id="term-handshake"></a>**handshake（握手）**：传输前交换“我的地址表、端口、stride、拓扑”的过程。接收方拿到对方的 `MooncakeTransferMetadata` 后，才能把 block id 换算成远端地址。

<a id="term-lease"></a>**lease（租约）**：D 向 P 声明“我还在用这份 KV”的带期限承诺。D 周期续租，P 只在租约过期后才敢释放，避免“D 还在读、P 已经把 block 分给别人”。

<a id="term-metaserver"></a>**metaserver**：Push 模式下 D 侧暴露自身元数据的 HTTP 服务（`/v1/metaserver`）。P 通过它查询 D 的地址布局，再主动写过去。

<a id="term-done-recving"></a>**DONE_RECVING**：D 通知 P“这批 KV 已经接收完成，可以释放源 block”的控制消息。P 收到后把它转成 `finished_sending`，走 vLLM 的延迟释放流程。

<a id="term-chunk"></a>**chunk**：一次搬运的块组，由 `blocks_per_chunk` 决定。chunk 越大单次 I/O 效率越高，但占用和首字节延迟也越大。

<a id="term-quorum"></a>**quorum（完成确认）**：这里指“所有相关 worker 都确认写完”才释放 block，而不是多数派。少一个 rank 确认就提前释放，会出现读到半写数据的问题。

<a id="term-offload"></a>**offload / prefetch**：offload 是把暂时不用的 KV 下沉到更慢更大的层级；prefetch 是在真正用到之前提前取回，用重叠把延迟藏起来。两者通常成对出现。

<a id="term-d2h-h2d"></a>**D2H / H2D（设备↔主机）**：`D2H` = Device to Host（设备到主机）：把 NPU/HBM 上的数据拷到 CPU/DRAM。本文的 offload 路径里，D2H 就是“保存/下沉”——把暂时不用的 KV 从显存搬到主机内存。<br>`H2D` = Host to Device（主机到设备）：把 CPU/DRAM 上的数据拷回 NPU/HBM。对应“加载/回填/恢复”——命中后把 KV 从主机内存搬回显存。两者方向相反；`D2RH / RD2H` 这类名字是在它们基础上描述两跳搬运。

<a id="term-d2rh"></a>**D2RH / RD2H**：Device-to-Remote-Host / Remote-Device-to-Host，指“先进远端主机内存、再进本地显存”的两跳路径。D2RH 连接器利用它让 P 在第一跳完成后就能释放显存。

### 框架与机制

<a id="term-kvconnector-base"></a>**KVConnectorBase_V1**：vLLM V1 的连接器抽象基类。它把一次推理拆成 scheduler 侧与 worker 侧两组钩子，所有 Ascend 连接器都实现这套接口。

<a id="term-scheduler-worker"></a>**scheduler 侧 / worker 侧**：scheduler 侧运行在调度进程里，只做“查询命中、分配 block、生成元数据”，不碰 KV 数据；worker 侧运行在模型执行进程里，负责注册地址、发起 DMA、上报完成。

<a id="term-kv-role"></a>**kv_role**：连接器角色：`kv_producer` 只负责产出/发送 KV，`kv_consumer` 只负责接收，`kv_both` 两者都做。P 通常是 producer，D 是 consumer。

<a id="term-hma"></a>**HMA（Hybrid Memory Allocator）**：vLLM 针对混合注意力模型的多 KV group 内存管理。连接器实现 `SupportsHMA`，表示它能按 group 分别处理不同布局（如 attention 组 + Mamba 组）。

<a id="term-layerwise"></a>**layerwise（逐层）**：以“层”为搬运单位：算到第 i 层才需要第 i 层的 KV，因此可以边算边传、算完即用，把传输藏进计算里。相对的是整块（一次性搬完整个请求）。

<a id="term-router-dealer"></a>**ROUTER / DEALER**：ZeroMQ 的两种套接字模式。ROUTER 可以同时服务多个客户端并按身份回包，因此常用来做“元数据服务端”；DEALER 是客户端侧。本文的 metadata 线程就是 ROUTER。

<a id="term-multi-connector"></a>**MultiConnector**：vLLM 提供的组合器，把多个连接器按顺序串起来（例如同时做 PD 传输和池化）。Ascend 用 `AscendMultiConnector` 覆盖它，补上槽位释放与统计别名。

<a id="term-copy-sfa"></a>**Copy-SFA**：稀疏 decode 的落地技巧：把 top-k 选中的 KV 行复制到一组**固定槽位**上，让后续 kernel 能用固定形状读取，避免动态下标带来的开销。*06.5 节*

<a id="term-lim"></a>**LIM**：稀疏注意力里的索引合并步骤：把所有 query 的 top-k 选择合并成该请求独占的一行“热行”，后续 kernel 直接读这一行即可。与 Copy-SFA 融合执行以减少开销。

<a id="term-c8"></a>**C8**：一种紧凑打包布局：每行由 512B NoPE + 128B RoPE + 16B scale 组成（共 656B），用于 SFA 量化缓存的整块搬运（`hisparse/c8.py`）。

<a id="term-dspark"></a>**DSpark**：推测解码中的草稿（draft）模型通道。连接器需要为 draft 层额外准备 KV / 前缀缓存，因此会看到单独的 `dspark_*` 模块与描述符。

<a id="term-ucm"></a>**UCM**：Unified Cache Manager，外部统一缓存管理器。它自己做三层缓存（HBM → 本地 DRAM → 共享存储），vLLM-Ascend 里只是一个透传适配壳。

---

**代码索引与说明**

- 代码基线：`vllm-ascend` 仓库 `c8d1448dc`（2026-12-07）。
- 行号说明：代码链接中的行号基于上述基线；后续提交（如 `2de2d4a29` 的源码阅读注释）可能造成偏移，请以符号名为准。
- 核心目录：[vllm_ascend/distributed/kv_transfer](../vllm_ascend/distributed/kv_transfer)。
- 设计文档：[disaggregated_prefill.md](../docs/source/developer_guide/Design_Documents/disaggregated_prefill.md)、[KV_Cache_Pool_Guide.md](../docs/source/developer_guide/Design_Documents/KV_Cache_Pool_Guide.md)、[kvpp.md](../docs/source/user_guide/feature_guide/kvpp.md)。
