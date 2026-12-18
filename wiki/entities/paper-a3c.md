---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "不同 worker 采样降低相关性，不需要经验回放；A3C 以策略梯度和价值基线共同学习。"
project_id: a3c
arxiv: "1602.01783"
original:
  - ../../sources/papers/shenlan-course-a3c.md
sources:
  - ../../sources/papers/shenlan-course-a3c.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/value-based-reinforcement-learning.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# A3C：异步优势 Actor–Critic / Asynchronous Methods for Deep Reinforcement Learning

## 一句话定义

不同 worker 采样降低相关性，不需要经验回放；A3C 以策略梯度和价值基线共同学习。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| A3C | Asynchronous Advantage Actor–Critic | 异步并行的优势 Actor–Critic |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["并行独立环境滚动"]
  N1["n 步回报和优势梯度"]
  N2["异步更新共享策略与价值"]
  N0 --> N1 --> N2
```

## 工程实践

论文包括 Atari、连续控制及 3D 游戏等，比较墙钟训练效率时要核对线程与硬件。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

标准 n 步异步实现对非终止状态用 V 自举并提交共享梯度；MuJoCo 连续控制实验用整回合回报、不做该自举，且为 CPU 仿真。Atari 分数为归一回报，不是成功率。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

异步梯度可能滞后；与同步 A2C 的批更新节奏不同。

## 关联页面

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [value-based-reinforcement-learning](../methods/value-based-reinforcement-learning.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-a3c.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
