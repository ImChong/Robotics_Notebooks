---
type: entity
project_id: agentdexspan
tags: [paper, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "上层表达手部区域、物体接触点与方向，把逐手的关节求解留给后端。"
arxiv: "2612.10606"
original: ../../sources/papers/paper-agentdexspan.md
sources:
  - ../../sources/papers/paper-agentdexspan.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# AgentDexSpan：面向不同灵巧手的接触技能库 | AgentDexSpan: Spanning Dexterous Manipulation via Agent-Explored Skill Bases

## 一句话定义

上层表达手部区域、物体接触点与方向，把逐手的关节求解留给后端。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

上层表达手部区域、物体接触点与方向，把逐手的关节求解留给后端。

## 核心原理

任务语料 → 发现和编译技能 → 接触命令 → 指定手的优化求解 → 组合执行。

```mermaid
flowchart LR
  N0["任务语料"] --> N1
  N1["发现和编译技能"] --> N2
  N2["接触命令"] --> N3
  N3["指定手的优化求解"] --> N4
  N4["组合执行。"]
```

## 评测

表 II：RoboCasa GR-1 由 39.8% 到 61.7%；xArm7 + XHand 五种已编译技能各试十次，43/50。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

这些真机结果只对应被测技能和硬件；不能直接与逐任务编译的 PyRUA-Dex 分数横比。未核实公开实现。

## 结论

表 II：RoboCasa GR-1 由 39.8% 到 61.7%；xArm7 + XHand 五种已编译技能各试十次，43/50。 这些真机结果只对应被测技能和硬件；不能直接与逐任务编译的 PyRUA-Dex 分数横比。未核实公开实现。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://arxiv.org/abs/2612.10606v1)
- [核对记录](../../sources/papers/paper-agentdexspan.md)

## 推荐继续阅读

先看[一手材料](https://arxiv.org/abs/2612.10606v1)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
