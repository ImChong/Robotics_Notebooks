---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "将批量价值迭代改写为一系列监督回归；论文用树集成处理连续状态与不同的回归设置。"
project_id: fitted-q
venue: "JMLR 2005"
original:
  - ../../sources/papers/shenlan-course-fitted-q.md
sources:
  - ../../sources/papers/shenlan-course-fitted-q.md
related:
  - ../methods/value-based-reinforcement-learning.md
  - ../methods/reinforcement-learning.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
project: https://jmlr.org/papers/v6/ernst05a.html
---

# Fitted Q Iteration：批量 Q 回归 / Tree-Based Batch Mode Reinforcement Learning

## 一句话定义

将批量价值迭代改写为一系列监督回归；论文用树集成处理连续状态与不同的回归设置。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| FQI | Fitted Q Iteration | 批数据上反复拟合贝尔曼目标 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["固定转移批"]
  N1["计算贝尔曼目标"]
  N2["拟合回归器"]
  N3["再算下一轮目标"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

以固定样本批比较回归器及策略性能；先核对数据支持的动作和终止定义。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

用同一批转移从零 Q 开始每轮重新生成贝尔曼监督标签。固定归一化回归核的结论是收敛到经验算子固定点，不等于有限数据上的真实最优。Totally Randomized Trees 冻结树形而非叶值，Extra-Trees 不共享该严格保证。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

不是 DQN 的神经网络与在线回放训练；分布外动作价值估计会误导取最大值。

## 关联页面

- [value-based-reinforcement-learning](../methods/value-based-reinforcement-learning.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-fitted-q.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
