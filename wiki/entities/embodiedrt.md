---
type: entity
project_id: embodiedrt
tags: [vla, wam, latency, deployment, inference, gpu]
status: complete
updated: 2026-12-25
project: https://github.com/wikieden/EmbodiedRT
code: https://github.com/wikieden/EmbodiedRT
original: ../../sources/repos/embodiedrt.md
sources:
  - ../../sources/repos/embodiedrt.md
related:
  - ../methods/action-chunking.md
  - ../methods/ai-model-serving-inference.md
  - ./paper-oneflow-action-generation.md
  - ../queries/robot-inference-deployment-profiling.md
summary: "EmbodiedRT 是 Rust-first 具身推理运行时，提供静态内存、动作队列/watchdog、模型注册和量化数值门控；Jetson Thor 五模型推理 benchmark，尚非完整机器人部署。"
---

# EmbodiedRT：具身模型 Rust 推理与控制执行运行时

原文：[官方仓库](https://github.com/wikieden/EmbodiedRT) · [公开 benchmark](https://github.com/wikieden/EmbodiedRT/blob/main/benchmarks/README.md)

## 一句话定义

一种将模型后端、队列执行、资源配置与 train-infer 数值检查组织为 Rust workspace 的基础设施，而不是新的 VLA/WAM 策略或通用 GPU 编译器。

## 英文缩写速查

|缩写|含义|
|---|---|
|RTC|Real-Time Chunking|
|SNR|Signal-to-Noise Ratio|
|KL|Kullback-Leibler divergence|
|MPS|Multi-Process Service|

## 为什么重要

机器人同时需要相机读取、推理、控制和其他服务；低平均模型延迟不能保障动作截止时间，也不能替代量化后的任务质量验证。

## 核心机制

- ModelRegistry 读取 config 匹配十个注册模型族，构造模型规格、量化策略和权重映射；注册、执行适配器、真实权重全链路测试是不同证据。
- 静态内存池、共享预处理、CUDA Graph、可插拔 cuBLASLt/TensorRT 等后端；streaming SafetensorsArchive 按张量 seek/read 降低主机权重驻留。
- 动作队列预分配，丢弃延迟过期前缀、线性混合剩余旧动作，检查 H≥ceil(L×Hz)+R+M。Watchdog primary/fallback 超时或空队列触发动作衰减。
- 层级 SNR、cosine 数值门；RL 同权重 rollout/trainer 默认 ratio 0.90–1.15，mean step KL<0.001。调度源码当前返回静态 placement，不能当作完整资源调度实现。

```mermaid
flowchart LR
  C["模型 config"] --> R["ModelRegistry / QuantPolicy"]
  R --> G["后端及静态内存"]
  O["观测"] --> G
  G --> Q["MultiDofRtcQueue"]
  Q --> A["本地执行接口"]
  G --> P["Parity gate"]
  W["Watchdog"] --> Q
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant P as 动作块生产者
  participant Q as MultiDofRtcQueue
  participant T as 控制 tick 调用方
  P->>Q: push_primary_chunk
  Q->>Q: 丢弃延迟前缀并混合边界
  T->>Q: pop_control_step(now_ms)
  alt primary 有效
    Q-->>T: 下一动作
  else fallback 有效
    Q-->>T: 队列动作及 fallback 状态
  else 队列空或 watchdog 过期
    Q->>Q: last_action 乘 damping_alpha
    Q-->>T: SafeDampedStop
  end
```

## 工程实践与实验

|Jetson Thor，维护者报告|EmbodiedRT 最优精度|TensorRT FP16|
|---|---:|---:|
|SmolVLA FP8 mixed|12.74 ms|12.75 ms|
|GR00T N1.7 FP8|25.35 ms|29.43 ms|
|π0.5 BF16|40.08 ms|56.34 ms|
|Cosmos-Policy FP8 mixed|54.47 ms|无对照|
|Motubrain MXFP8|73.05 ms|无对照|

120W 模式 CUDA13.2；不同精度对比、不是同精度 universal speedup。P0 SmolVLA 150 tick + P2 44209 GEMM 时 p99 14.34→14.57ms；未丢帧，作者报告。GR00T streaming 表为996mJ vs2066mJ（2.08× Hz/W），前版总览数据不同；不能混为单组。NVFP4 2.25× 为固定 GEMM microbenchmark。CPU-only demo 不验证 GPU 或模型。

## 局限与风险

50Hz 队列消费者并非硬实时认证，watchdog 衰减不能视作机器人功能安全保障；需实测端到端传感器→执行器、截止时间违例和停机。实际 ROS/NITROS、Zenoh 机器人桥、GR00T2 权重、完整 NVFP4 模型和连续硬件 CI 仍路线计划；不宣称已有真机成功率或独立复现。Apache-2.0，模型许可另查。

## 关联页面

- [动作分块](../methods/action-chunking.md)：执行窗与过期处理。
- [推理与服务](../methods/ai-model-serving-inference.md)：队列、后端和延迟。
- [OneFlow](./paper-oneflow-action-generation.md)：算法层的 warm NFE=1，不能与运行时优化混算。
- [机器人推理部署排障](../queries/robot-inference-deployment-profiling.md)：性能验收边界。

## 参考来源

- [官方源码与 benchmark 核读](../../sources/repos/embodiedrt.md)

## 推荐继续阅读

- [架构说明](https://github.com/wikieden/EmbodiedRT/blob/main/docs/ARCHITECTURE.md)
- [路线图](https://github.com/wikieden/EmbodiedRT/blob/main/docs/ROADMAP.md)
