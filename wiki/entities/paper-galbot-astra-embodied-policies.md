---
type: entity
project_id: galbot-astra-embodied-policies
tags: [paper, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "把直接控制与低层冻结策略辅助分开，观察模型在哪一层发挥作用。"
arxiv: "2609.38537"
project: https://galaxygeneralrobotics.github.io/astra-policy/
code: https://github.com/anonymous-report-421/GPT-as-Policy
repository_owner: anonymous-report-421
original: ../../sources/papers/paper-galbot-astra-embodied-policies.md
sources:
  - ../../sources/papers/paper-galbot-astra-embodied-policies.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# Galbot：GPT-6 Astra 作为具身策略的系统评测 | Systematically Exploring the Capabilities of GPT-6 Astra as Embodied Policies

## 一句话定义

把直接控制与低层冻结策略辅助分开，观察模型在哪一层发挥作用。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

把直接控制与低层冻结策略辅助分开，观察模型在哪一层发挥作用。

## 核心原理

任务观测 → Astra 决策 → 直接执行或交给既有策略 → 按六类任务记录结果。

```mermaid
flowchart LR
  N0["任务观测"] --> N1
  N1["Astra 决策"] --> N2
  N2["直接执行或交给既有策略"] --> N3
  N3["按六类任务记录结果。"]
```

## 评测

作者报告被测 RoboDojo 子集上 π0.5 混合控制为 48%；单条越障线路连续五次均未到达终点。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

子集成绩不是 RoboProbe 全榜；越障例子思考时暂停物理，不能说明实时性。仓库同时包含报告构建和运行资料，不把报告构建当作控制入口。

## 结论

作者报告被测 RoboDojo 子集上 π0.5 混合控制为 48%；单条越障线路连续五次均未到达终点。 子集成绩不是 RoboProbe 全榜；越障例子思考时暂停物理，不能说明实时性。仓库同时包含报告构建和运行资料，不把报告构建当作控制入口。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://arxiv.org/abs/2609.38537v1)
- [核对记录](../../sources/papers/paper-galbot-astra-embodied-policies.md)

## 推荐继续阅读

先看[一手材料](https://arxiv.org/abs/2609.38537v1)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
