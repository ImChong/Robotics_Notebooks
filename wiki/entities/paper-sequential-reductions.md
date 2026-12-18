---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "Ross 和 Bagnell 区分固定专家状态上的监督误差与策略自身产生状态上的误差；论文给出高效模仿归约，连接后续 DAgger。"
project_id: sequential-reductions
venue: "AISTATS 2010"
original:
  - ../../sources/papers/shenlan-course-sequential-reductions.md
sources:
  - ../../sources/papers/shenlan-course-sequential-reductions.md
related:
  - ../methods/imitation-learning.md
  - ../methods/dagger.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
project: https://proceedings.mlr.press/v9/ross10a.html
---

# 顺序模仿的学习归约 / Efficient Reductions for Imitation Learning

## 一句话定义

Ross 和 Bagnell 区分固定专家状态上的监督误差与策略自身产生状态上的误差；论文给出高效模仿归约，连接后续 DAgger。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| (无特定缩写) | — | 本页以原论文或文档的全名为准 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["专家轨迹"]
  N1["以学习器到访分布重建训练问题"]
  N2["降低闭环误差累积"]
  N0 --> N1 --> N2
```

## 工程实践

看闭环损失与时域长度，不仅看独立帧的动作回归误差。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

Forward Training 按时间步训练不同子策略。SMILe 在训练期逐步撤走专家直接执行但仍向专家取标签，部署重归一化移除专家。行为克隆的二次时域界是最坏情形，近线性上界依赖恢复成本假设。实验是两个视频游戏，不是真机。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

依赖对专家、任务损失及训练分布的假设；归约不是简单丢弃历史。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [dagger](../methods/dagger.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-sequential-reductions.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
