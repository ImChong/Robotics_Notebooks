---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "视觉模型提供场景信息，语言模型提议与选择任务，低层机器人策略执行；调度任务与执行动作是两层。"
project_id: autort
arxiv: "2401.12963"
project: "https://auto-rt.github.io/"
original:
  - ../../sources/papers/shenlan-course-autort.md
sources:
  - ../../sources/papers/shenlan-course-autort.md
related:
  - ../methods/vla.md
  - ../methods/robotics-transformer-rt-series.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# AutoRT：基础模型编排机器人采数 / AutoRT: Embodied Foundation Models for Large Scale Orchestration of Robotic Agents

## 一句话定义

视觉模型提供场景信息，语言模型提议与选择任务，低层机器人策略执行；调度任务与执行动作是两层。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| VLM | Vision-Language Model | 提供视觉场景描述 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["图像及场景描述"]
  N1["候选可做任务"]
  N2["筛选约束"]
  N3["策略或遥操执行并收集"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

作者报告多楼宇、多机器人现场采集约 77,000 回合，含自主策略与人工遥操，不是 77,000 次成功。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

七个月跨四座楼覆盖 53 台、同时峰值超过 20 台。表 1 分别记录 73,293 次脚本尝试、3,060 次遥操和 936 次 RT-2 尝试；总量不能当成功数。模型筛选与人监控、急停和关节力停机是不同的防护层。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

不把大模型的文本约束当认证安全机制；训练数据规模不能代替成功率与干预率。

## 关联页面

- [vla](../methods/vla.md)
- [robotics-transformer-rt-series](../methods/robotics-transformer-rt-series.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-autort.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
