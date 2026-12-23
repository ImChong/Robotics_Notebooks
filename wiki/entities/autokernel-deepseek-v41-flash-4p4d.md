---
type: entity
project_id: autokernel-deepseek-v41-flash-4p4d
code: https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d
tags: [llm, inference, serving, open-source, gpu]
status: complete
updated: 2026-12-23
summary: "AutoKernel 将 DeepSeek-V4.1-Flash-1017 的 Prefill 与 Decode 拆成单机四卡加四卡，用 YoCo 紧凑边界传输和到达感知调度改善严格流式 SLO goodput；B200 与 Ascend 950DT 为两套专用实现。"
original:
  - ../../sources/repos/autokernel-deepseek-v41-flash-4p4d.md
sources:
  - ../../sources/repos/autokernel-deepseek-v41-flash-4p4d.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-model-compression.md
---

# AutoKernel DeepSeek-V4.1-Flash-4P4D｜单机异构平台预填充与解码分离

[GitHub 原仓库](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d) · [固定版本 README](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/README.zh-CN.md) · [一手资料核验归档](../../sources/repos/autokernel-deepseek-v41-flash-4p4d.md)

## 一句话定义

AutoKernel（智子芯元团队）在 DeepSeek DeepInfer 底座上，将八张同型号加速卡分成四张 Producer 与四张 Consumer，分别针对 NVIDIA B200 与华为 Ascend 950DT 实现单机 LLM 推理性能优化。不是将两种芯片混用，也不是机器人控制策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| P/D | Prefill / Decode | 处理完整输入上下文 / 逐步生成输出 |
| KV | Key-Value | 注意力历史缓存 |
| YoCo | You Only Cache Once | 此处用于跨层共享缓存及紧凑边界 |
| TTFT | Time To First Token | 从请求到达到首个输出 token 的时间 |
| TPOT | Time Per Output Token | 首 token 后输出的平均时间 |
| ITL | Inter-Token Latency | 相邻输出 token 间隔 |
| SLO | Service Level Objective | 流式请求延迟要求 |
| IPC | Inter-Process Communication | 进程间通信 |
| HCCL | Huawei Collective Communication Library | Ascend 设备间通信 |

## 为什么重要

长 prompt 的预填充吞吐和增量解码的延迟目标不同。把两段放在同一批次可能造成互相阻塞；将其分离后，调度器可根据真实到达时刻和消费者空闲 slot 分配请求，但也增加了 KV、边界激活传输及队列管理成本。作为 RUA 上层语言模型服务的容量规划案例有价值，不意味着能提高机器人关节控制频率。

## 核心原理

- 逻辑分组：卡 0–3 作 Producer、4–7 作 Consumer，各自采用 EP4；不跨节点。P 执行层 0–19 并在 YoCo 第 20 层先写完整所需的 KV；只给 D 传递末端 `min(140, p_len)` 个边界 token 的 hidden/residual 等紧凑数据及所需 KV。140 并非完整 KV 历史长度上限。
- D 运行层 20–39 的紧凑 tail prefill、采样首 token，再在每个 decode 步执行完整模型及适用的 speculative decode；结束后释放 slot。
- B200：跨进程 NVLink IPC 映射 Consumer staging 缓冲，专用流写入后同步，再发布元数据。D 将 staging 数据落实到本地 HBM cache。调度器 `plan_global_round` 考虑已到达请求、空闲容量和长短请求时延。
- 950DT：通过 `libhccl.so` 的 `HcclBatchSendRecv` 在四对设备之间传输。自适应调度控制短任务优先、扩展 lookahead 与长任务饥饿上限。Engram 采用共享 Host-DDR；189 GiB 的共享表避免在各 NPU 内重复驻留。
- 两套实现分别包含 CUDA/Ascend 专属内核、图执行、Engram 与推理调度优化，收益不能全部归因于 4P4D 或某一个 kernel。

### 流程总览

```mermaid
flowchart TD
  REQ["到达请求 / prompt"] --> SCH["调度器：到达时间与空闲 slot"]
  SCH --> PROD["四张 P 卡：层 0–19、YoCo 边界 KV"]
  PROD --> XFER["紧凑边界 hidden / residual 与所需 KV"]
  XFER --> BRIDGE{"平台专用通信"}
  BRIDGE -->|"B200 NVLink IPC"| CONS["四张 D 卡：tail prefill"]
  BRIDGE -->|"950DT HCCL P2P"| CONS
  CONS --> FIRST["首 token 与完整模型增量 decode"]
  FIRST --> KPI["输出与 TTFT / TPOT / ITL"]
  FIRST -->|"完成请求释放 slot"| SCH
```

## 源码运行时序图

下图为 B200 固定版本 `benchmarks/run_b200_bench.py` 和 `_b200_worker.py` 的 worker 主路径；950DT 的 bridge 与自适应调度为独立实现，不把 IPC 当作它的通信方式。

```mermaid
sequenceDiagram
  participant M as run_b200_bench.py
  participant P as Producer worker
  participant S as plan_global_round
  participant B as NvlinkAsyncIpcSender
  participant D as Consumer worker
  M->>P: spawn 四个 P rank
  M->>D: spawn 四个 D rank
  P->>S: 已到达请求和 free_slot_q
  S-->>P: 本轮分配
  P->>P: forward_producer_prefill
  P->>B: push_round
  B-->>D: 等待设备复制完成后 meta_q
  D->>D: materialize_and_gather
  D->>D: forward_consumer_tail
  D->>D: execute_sample / post_process
  loop 后续生成
    D->>D: execute_main_model / execute_sample
  end
  D-->>P: free_slot_q.put
```

## 工程实践

### 硬件与复现入口

| 平台 | 作者目标环境 | 入口 |
|---|---|---|
| NVIDIA | 8×B200（每卡 180 GB HBM，NVLink 5 / NVSwitch），Linux amd64；CUDA 13.2.1 / PyTorch 2.13.0 cu132 | `b200/benchmarks/run_b200_bench.py` |
| Ascend | 8×950DT（每卡 96 GiB 物理、91.75 GiB 可用），Linux arm64；CANN 9.2.1 / HCCL，充足 DDR 及共享内存 | `dt950/benchmarks/run_dt950_bench.py` |

先确认模型检查点、tokenizer、真实请求长度分布、生成上限、设备拓扑及驱动；官方容器不是 RTX 3070 8GB 即可运行的通用部署包。两个新容器镜像的八卡验证仍待完成。已实际执行的低风险 CPU 验证是 `python3 images/check_cpu.py`：B200 计划断言、950DT 六个自适应调度测试、两平台 dummy/dry-run CLI 均通过；未下载权重或运行 GPU/NPU 推理。

### 确认 benchmark 口径

严格在线流式 SLO：短输入（≤4096 tokens）TTFT ≤2 s，长输入 ≤4 s，TPOT ≤35 ms，p95 ITL ≤120 ms；三个条件同时满足的请求数 / 实际经过时间为 goodput，在线排队也计时，达标率阈值 90%。离线 closed-loop 的 dual-SLA 另按 P90 TTFT + 每请求 p50 decode 速度筛选，不能与在线 goodput 混用。

| 作者归档对比 | 基线 → 4P4D | 具体条件 |
|---|---|---|
| B200：最高达标输入负载 | 62 → 86 QPS（+38.7%） | 512 输出 tokens、短长混合、≥90% 请求严格达标 |
| B200：峰值 goodput | 54.13 → 68.28 req/s（+26.1%） | 各自峰值负载不同；不等于 86 QPS 实际 goodput |
| B200：离线单卡聚合吞吐 | 3161.05 → 4438.02 tokens/s（+40.4%） | dual-SLA 100 tok/s，最大并发 320→448；非单用户输出速度 |
| 950DT：最高达标负载及 goodput | 3.8→13 QPS；3.64→12.22 req/s（3.36×） | 输出 128 tokens，分别在最高 ≥90% 达标负载处比较 |
| 950DT：离线单卡聚合吞吐 | 149.21→188.30 tokens/s（+26.2%） | dual-SLA 55 tok/s，并发 23→39 |

950DT 在同样 10 QPS 下达标请求 609/1000→995/1000，但单请求解码中位速度 122.45→62.49 tokens/s：降低排队首 token 延迟与提升单路解码速度不是一回事。B200 的 greedy token parity（3000 请求、输出128）首 token 97.70%，前四 token 92.47%，不是逐 token 完全一致。B200 输出 128 的额外测试与表中 512 测试不能直接混比。950DT 4K 输入的 0.75 ms vs host-shm 22.43 ms 是 handoff microbenchmark，不是完整 TTFT。

## 局限与风险

- 所有加速数字均来自作者归档，同一设备的测试也包含多项联合优化；没有本次独立八卡性能复现。跨平台输出长度、SLA 和基线不同，不能宣布某平台胜出。
- 公开入口是专用 benchmark，未验证 OpenAI API 兼容服务器、模型质量等价或实际机器人任务成功率。软件仓库 Apache-2.0 不代表模型权重及第三方依赖均为同一许可。
- 面向机器人上层推理服务时，应增加真实请求形状、首 token 等待、队列取消、尾延迟及超时回退测试；硬实时闭环需要独立时序保障。

## 关联页面

- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：从 kernel、通信、排队到服务 SLO 分段测量。
- [AI 模型压缩与推理优化](../methods/ai-model-compression.md)：区分共享缓存、紧凑边界传输及模型量化；通过固定输入分布和配对质量测试验收推理优化，而不是将 4P4D 调度收益误当作模型压缩。

## 参考来源

- [固定提交的官方原仓库](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/tree/4aaa869f6602bab0a4d872414565f67b68a03255)
- [源仓核验记录、基准和源码入口](../../sources/repos/autokernel-deepseek-v41-flash-4p4d.md)

## 推荐继续阅读

- [B200 平台说明](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/README.md)
- [950DT 平台说明](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/README.md)
