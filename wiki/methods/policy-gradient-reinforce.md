---
type: method
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "用回报加权 ∇log π；状态相关但不依赖所选动作的基线可在标准条件下不改变期望梯度。离策略采样需要区别行为策略与目标策略，重要性比例可能抬高方差。"
original:
  - ../../sources/notes/shenlan-course-policy-gradient-reinforce-original.md
sources:
  - ../../sources/notes/shenlan-course-policy-gradient-reinforce-original.md
related:
  - reinforcement-learning.md
  - gae.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 策略梯度与 REINFORCE / Policy Gradient and REINFORCE

## 一句话定义

用回报加权 ∇log π；状态相关但不依赖所选动作的基线可在标准条件下不改变期望梯度。离策略采样需要区别行为策略与目标策略，重要性比例可能抬高方差。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| PG | Policy Gradient | 直接更新参数化策略 |

## 为什么重要

Sutton 与 Barto 2e 第 13 章，REINFORCE、有基线与 actor–critic是本页的主要依据。

## 核心原理

用回报加权 ∇log π；状态相关但不依赖所选动作的基线可在标准条件下不改变期望梯度。离策略采样需要区别行为策略与目标策略，重要性比例可能抬高方差。

## 主要方法路线


```mermaid
flowchart LR
  N0["从当前策略采样轨迹"]
  N1["计算回报与基线"]
  N2["以对数策略梯度更新"]
  N0 --> N1 --> N2
```

## 工程实践

在同一 MDP 比较无基线、去均值回报和状态价值基线，用多种子验证方差，而不是只看某一条曲线。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

MC 回报方差大；连续控制与收敛速度还取决于参数化和探索。

## 关联页面

- [MDP / POMDP](../concepts/mdp-pomdp.md)
- [reinforcement-learning](reinforcement-learning.md)
- [gae](gae.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-policy-gradient-reinforce-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
