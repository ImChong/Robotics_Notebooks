---
type: entity
project_id: flashrua
tags: [paper, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "把慢规划器调用从每个局部动作移到队列起点或异常处，保留较频繁的完成和失败检查。"
arxiv: "2612.13580"
original: ../../sources/papers/paper-flashrua.md
sources:
  - ../../sources/papers/paper-flashrua.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# FlashRUA：低频排队，高频监视和抢占 | FlashRUA: Slow-Early, Fast-Late Robot-Use Agents via Amortized Action Queues, Quick Preemption, and Queue-Level RL

## 一句话定义

把慢规划器调用从每个局部动作移到队列起点或异常处，保留较频繁的完成和失败检查。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

把慢规划器调用从每个局部动作移到队列起点或异常处，保留较频繁的完成和失败检查。

## 核心原理

慢规划器编排动作队列 → 快监视器检查 → 继续、跳过或中止 → 必要时重规划。

```mermaid
flowchart LR
  N0["慢规划器编排动作队列"] --> N1
  N1["快监视器检查"] --> N2
  N2["继续、跳过或中止"] --> N3
  N3["必要时重规划。"]
```

## 评测

v3 表 1 的三盘汉诺塔（MuJoCo Franka）中，同步多帧设置从 82 次唤醒降到 5 次、1708.7 秒降到 304.9 秒。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

是特定配置的仿真墙钟，标题中的 physical 不是真机；正文所谓 0 ms 反射不等于实测硬件闭环材料。未核实公开实现。

## 结论

v3 表 1 的三盘汉诺塔（MuJoCo Franka）中，同步多帧设置从 82 次唤醒降到 5 次、1708.7 秒降到 304.9 秒。 是特定配置的仿真墙钟，标题中的 physical 不是真机；正文所谓 0 ms 反射不等于实测硬件闭环材料。未核实公开实现。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://arxiv.org/abs/2612.13580v3)
- [核对记录](../../sources/papers/paper-flashrua.md)

## 推荐继续阅读

先看[一手材料](https://arxiv.org/abs/2612.13580v3)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
