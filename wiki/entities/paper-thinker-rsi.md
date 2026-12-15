---
type: entity
project_id: thinker-rsi
tags: [paper, robotics]
status: complete
updated: 2026-12-15
arxiv: "2612.18668"
summary: "分开积累可复用的任务编排经验和可用于更新底层策略的执行反馈。"
sources:
  - ../../sources/papers/thinker-rsi-arxiv-2612-18668.md
original:
  - ../../sources/papers/thinker-rsi-arxiv-2612-18668.md
related:
  - ../concepts/recursive-self-improvement.md
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/manipulation.md
---

# Thinker-RSI：可根据执行经验改进的人形机器人系统 | Thinker-RSI: A Self-Improving Agentic Harness for Humanoid Robot

## 一句话定义

分开积累可复用的任务编排经验和可用于更新底层策略的执行反馈。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RSI | Recursive Self-Improvement | 利用执行经验反过来改进系统 |

## 为什么重要

仅复盘轨迹不等于更新执行体系；此方法把修改任务编排和修改底层策略拆开。

## 核心原理

S2 推理组织子任务，S1 提供异构技能，S0 做实时控制。Harness RSI 调整编排、调用与恢复，Policy RSI 用执行反馈改善底层策略。

```mermaid
flowchart LR
  A["任务推理与技能选择"] --> B
  B["实时控制执行"] --> C
  C["积累经验或策略反馈"] --> D
  D["分别修订编排与策略"]
```

## 评测与证据

作者报告 RoboDojo、RoboColiseum、DexJoCo 仿真结果以及优必选人形真机任务；这些是不同实验环境和协议。

## 与其他工作对比

分别消融经验记录、编排修订和策略更新；保留版本、失败轨迹和留出布局，避免把一次成功当成持续改善。

## 工程实践

复核时固定基线配置与评测口径，并给关键成功指标保留原始计数。

本次为论文核对，未验证可运行实现。

## 局限与风险

论文中的局部改进不等于全部任务都在线自主再训练，真机演示也不直接证明长周期持续进步。

## 结论

分层记录两条反馈链有助于判断改进来自经验复用、调用策略还是底层技能更新。

## 关联页面

- [递归自我改进](../concepts/recursive-self-improvement.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/thinker-rsi-arxiv-2612-18668.md)

## 推荐继续阅读

- [论文正文](https://arxiv.org/html/2612.18668v1)
