---
type: method
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "策略迭代交替做策略评估和改进；价值迭代直接备份最大动作价值。两者都不同于用采样转移的 Q-learning。"
original:
  - ../../sources/notes/shenlan-course-dynamic-programming-value-policy-iteration-original.md
sources:
  - ../../sources/notes/shenlan-course-dynamic-programming-value-policy-iteration-original.md
related:
  - value-based-reinforcement-learning.md
  - ../formalizations/bellman-equation.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 价值迭代和策略迭代 / Value Iteration and Policy Iteration

## 一句话定义

策略迭代交替做策略评估和改进；价值迭代直接备份最大动作价值。两者都不同于用采样转移的 Q-learning。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| DP | Dynamic Programming | 用完全已知的模型做 Bellman 备份 |

## 为什么重要

Sutton 与 Barto 2e 第 4 章动态规划是本页的主要依据。

## 核心原理

策略迭代交替做策略评估和改进；价值迭代直接备份最大动作价值。两者都不同于用采样转移的 Q-learning。

## 主要方法路线


```mermaid
flowchart LR
  N0["已知转移与奖励"]
  N1["Bellman 期望或最优备份"]
  N2["更新值函数或交替改策略"]
  N3["提取策略"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

在小栅格固定 gamma、终止和奖励，画迭代残差并比较最终贪心策略。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

教材有限折扣设定不能直接推广到高维连续真机；转移或奖励模型错了，收敛结果也可能错。

## 关联页面

- [value-based-reinforcement-learning](value-based-reinforcement-learning.md)
- [bellman-equation](../formalizations/bellman-equation.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-dynamic-programming-value-policy-iteration-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
