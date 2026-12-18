---
type: method
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "表格更新以 r+gamma max Q 为目标，不要求行为策略执行这个 argmax；与 SARSA 使用真正采样的下一动作不同。"
original:
  - ../../sources/notes/shenlan-course-q-learning-original.md
sources:
  - ../../sources/notes/shenlan-course-q-learning-original.md
related:
  - value-based-reinforcement-learning.md
  - reinforcement-learning.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# Q-learning：离策时序差分 / Q-Learning: Off-Policy Temporal Difference Control

## 一句话定义

表格更新以 r+gamma max Q 为目标，不要求行为策略执行这个 argmax；与 SARSA 使用真正采样的下一动作不同。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| TD | Temporal Difference | 用已有值估计自举 |

## 为什么重要

Watkins 与 Dayan 的 Q-learning 论文定义、算法和收敛条件是本页的主要依据。

## 核心原理

表格更新以 r+gamma max Q 为目标，不要求行为策略执行这个 argmax；与 SARSA 使用真正采样的下一动作不同。

## 主要方法路线


```mermaid
flowchart LR
  N0["与环境交互得到转移"]
  N1["用下个状态最大 Q 构造目标"]
  N2["逐条更新"]
  N3["取贪心动作"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

先在小型表格环境验证终止态不自举，再将相同接口与 DQN 的目标网络和经验回放对照。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

有限表格状态动作、奖励有界、反复采样且每组步长满足和发散/平方和收敛时给出收敛论证；不折扣时原文仅扩展到最终吸收的情况。证明用 action-replay process 不等于实际训练的经验回放。

## 局限与风险

表格收敛假设不自动适用于深网；动作很多或连续时求 max 不再简单。

## 关联页面

- [贝尔曼方程](../formalizations/bellman-equation.md)
- [value-based-reinforcement-learning](value-based-reinforcement-learning.md)
- [reinforcement-learning](reinforcement-learning.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-q-learning-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
