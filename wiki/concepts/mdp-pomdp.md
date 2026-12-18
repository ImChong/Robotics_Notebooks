---
type: concept
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "MDP 要求状态给足决策信息；POMDP 中策略不能直接看见真实状态，可使用观测历史或 belief。把 RGB 命名成 state 不会自动恢复马尔可夫性。"
original:
  - ../../sources/notes/shenlan-course-mdp-pomdp-original.md
sources:
  - ../../sources/notes/shenlan-course-mdp-pomdp-original.md
related:
  - ../methods/reinforcement-learning.md
  - ../formalizations/bellman-equation.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 马尔可夫与部分可观测决策过程 / Markov and Partially Observable Markov Decision Processes

## 一句话定义

MDP 要求状态给足决策信息；POMDP 中策略不能直接看见真实状态，可使用观测历史或 belief。把 RGB 命名成 state 不会自动恢复马尔可夫性。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| MDP / POMDP | Markov / Partially Observable Markov Decision Process | 区分可用状态与传感观测 |

## 为什么重要

Kaelbling、Littman、Cassandra 原文关于有限 MDP/POMDP 与 belief 的定义是本页的主要依据。

## 核心原理


```mermaid
flowchart LR
  N0["状态或信念"]
  N1["策略选动作"]
  N2["动力学与奖励"]
  N3["更新状态或信念"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

遮挡下抓取同一外观两个物体时，把不可见质量看成隐状态，比较单帧、历史与显式信念估计。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

可复查的更新规则是先按当前动作传播状态分布，再乘新观测在候选状态下的似然，并作归一化。只记最可能状态会丢掉可影响探测策略的置信信息。

## 局限与风险

真实机器人只有近似的状态与跃迁模型；历史更长也未必观测到决定性变量。

## 关联页面

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [bellman-equation](../formalizations/bellman-equation.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-mdp-pomdp-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
