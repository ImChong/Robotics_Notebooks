---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "在连续序列预测中把上一动作放入状态；在监督回归中加入平滑先验并迭代修正，区别于简单离线行为克隆。"
project_id: simile
venue: "ICML 2016"
original:
  - ../../sources/papers/shenlan-course-simile.md
sources:
  - ../../sources/papers/shenlan-course-simile.md
related:
  - ../methods/imitation-learning.md
  - ../methods/behavior-cloning.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
project: https://proceedings.mlr.press/v48/le16.html
---

# SIMILE：平滑的顺序模仿学习 / Smooth Imitation Learning for Online Sequence Prediction

## 一句话定义

在连续序列预测中把上一动作放入状态；在监督回归中加入平滑先验并迭代修正，区别于简单离线行为克隆。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| SIMILE | Smooth Imitation Learning | 连续序列中的平滑模仿 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["学习策略闭环滚动"]
  N1["构造平滑修正目标"]
  N2["训练并融合新策略"]
  N0 --> N1 --> N2
```

## 工程实践

论文评估自动相机控制等序列任务；平滑性与跟随误差须分开。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

虚拟训练标签混合相同时序上的预录专家动作与学习器动作，无需在线专家查询；输出插值为确定性连续动作，不是随机选策略。无时域长度依赖的界要求收缩条件；案例是广播摄像控制。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

不是任意机器人上的安全稳定性保证；过度平滑可能抹掉必要的快速修正。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [behavior-cloning](../methods/behavior-cloning.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-simile.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
