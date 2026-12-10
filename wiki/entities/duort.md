---
type: entity
project_id: duort
project: https://github.com/duort-project/duort
code: https://github.com/duort-project/duort
status: complete
updated: 2026-12-04
tags: [open-source, vla, inference, action-chunking, scheduling, gpu]
summary: "DuoRT 是快慢双系统机器人策略的推理引擎，分别调度较慢的视觉语言上下文更新和较快的动作块生成，提供多流并发及已有策略权重接入。"
original:
  - ../../sources/repos/duort.md
sources:
  - ../../sources/repos/duort.md
related:
  - ../methods/action-chunking.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/robot-policy-learning.md
---

# DuoRT：快慢双系统机器人策略推理引擎 | Real-Time Serving for Dual-System Robot Policies

## 一句话定义

将视觉语言编码与动作块生成以不同频率调度，在多机器人请求之间复用上下文和批处理，并提供兼容 OpenPI 的 WebSocket 服务。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| KV | Key/Value | 快慢阶段传递的注意力缓存之一 |
| RTC | Real-Time Chunking | 滚动拼接已有动作前缀和后续预测 |
| P99 | 99th Percentile | 99% 样本不超过的时延 |

## 为什么重要

当视觉编码较慢、仿真目标持续移动时，整体成功率受观测年龄、动作前缀耗尽和尾时延共同影响。DuoRT 在模型之外处理调度、动作交接与并发，不是新训练出来的操作策略。

## 核心机制与流程

```mermaid
flowchart LR
    A["各机器人最新观测"] --> B["Slow 视觉语言阶段"]
    B --> C["按机器人分流的上下文缓存"]
    C --> D["Fast 动作块推理"]
    E["按截止时间批处理"] --> D
    D --> F["动作时间轴和 RTC 拼接"]
    F --> G["动作输出与队列监控"]
```

慢阶段可以丢弃已经过时的待处理观测；快阶段消费缓存的上下文。按时限收集批次、分段执行 CUDA Graph、冻结前缀拼接，目标是减少排队尾部阻塞。支持 pi05、GR00T、SmolVLA，12 月 3 日主仓合入 LingBot-VLA2 接入。

官方引用文件标注发布方为 DuoRT Team、v0.1.0 日期为 2026-11-29；这与仓库创建日期、LingBot-VLA2 合入日期不是同一事件。

## 源码运行时序图

以下为 OpenPI 兼容服务推理调用链：

```mermaid
sequenceDiagram
    participant U as WebSocket 客户端
    participant S as DuoRTPolicyServer
    participant M as 模型输入输出适配器
    participant E as Engine
    U->>S: 发送观测
    S->>S: 为连接分配 stream
    S->>M: preprocess_observation
    S->>S: 判断重置、提示变化或慢阶段刷新
    S->>E: infer_chunk，按需等待 Slow
    E-->>S: 动作块
    S->>M: postprocess_actions
    S-->>U: actions
```

## 实验与评测

- **RTX 5090、同一未为动态场景重训的 pi05、LIBERO-Dynamic 1,800 回合：** 维护者报告 DuoRT 60.9%（1,097/1,800）、平均 38.5 ms，OpenPI JAX Async 57.8%（1,041/1,800）、平均 60.0 ms。两套执行前缀分别为 5、4 个 20 Hz 控制步，不能当作仅替换 GPU 内核的严格控制变量对照。
- **LingBot-VLA2：** 官方另报告 RTX 4090 仿真结果，使用指定 6B 权重、FP8 和 120 个平衡回合。四路并发时，DuoRT 成功 18/120，批量同步对照为 16/120，等待动作导致的停顿比例由 65.9% 降至 0.5%。不是 5090 的 pi05 实验；不把单卡并发机器人实例当成真机数量。
- 仅在固定提交上核对源码、公开基准说明与日志入口；未启动 CUDA 服务、未下载权重、未跑仿真或真机。

## 工程实践

先固定硬件、模型权重、相机配置和控制频率，再把动作执行前缀、推理 P50/P99、观测年龄、队列耗尽、任务成功率和单位时间成功任务数一起记录。部署延迟还要计入相机、传输与执行器。

## 局限与风险

本仓库的 Apache-2.0 不替代模型权重许可。

## 关联页面

- [动作块](../methods/action-chunking.md)
- [AI 模型推理服务](../methods/ai-model-serving-inference.md)
- [机器人策略学习](../methods/robot-policy-learning.md)

## 参考来源

- [DuoRT 官方一手资料固定版本归档](../../sources/repos/duort.md)

## 推荐继续阅读

- [官方仿真基准细表](https://github.com/duort-project/duort/blob/41e234cf86e4cf1fb766496cbde446277389ead8/benchmarks/README.md)
