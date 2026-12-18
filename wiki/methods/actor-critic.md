---
type: method
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "Critic 估计 V 或 Q 供 Actor 更新；A3C 是异步 n 步实现，DDPG 是离策确定性分支，GAE 是优势估计方式不是整个算法。"
original:
  - ../../sources/notes/shenlan-course-actor-critic-original.md
sources:
  - ../../sources/notes/shenlan-course-actor-critic-original.md
related:
  - reinforcement-learning.md
  - gae.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# Actor–Critic：策略与价值分工 / Actor–Critic Methods

## 一句话定义

Critic 估计 V 或 Q 供 Actor 更新；A3C 是异步 n 步实现，DDPG 是离策确定性分支，GAE 是优势估计方式不是整个算法。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| GAE | Generalized Advantage Estimation | 用于降低优势估计方差的工具 |

## 为什么重要

Sutton 与 Barto 2e 第 13.5–13.6 节是本页的主要依据。

## 核心原理

Critic 估计 V 或 Q 供 Actor 更新；A3C 是异步 n 步实现，DDPG 是离策确定性分支，GAE 是优势估计方式不是整个算法。

## 主要方法路线


```mermaid
flowchart LR
  N0["Actor 采样动作"]
  N1["Critic 基于回报或自举估值"]
  N2["构造优势"]
  N3["更新策略与估值"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

调试时同时查 critic targets、优势尺度、训练采样策略和实际执行频率。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

Critic 的系统性偏差会传进 Actor；value loss 降低不保证生产任务成功率。

## 关联页面

- [贝尔曼方程](../formalizations/bellman-equation.md)
- [reinforcement-learning](reinforcement-learning.md)
- [gae](gae.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-actor-critic-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
