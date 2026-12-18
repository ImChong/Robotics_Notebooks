---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "把底盘速度与双臂关节动作放进统一控制，利用静态 ALOHA 数据帮助训练移动示范。"
project_id: mobile-aloha
arxiv: "2401.02117"
project: "https://mobile-aloha.github.io/"
original:
  - ../../sources/papers/shenlan-course-mobile-aloha.md
sources:
  - ../../sources/papers/shenlan-course-mobile-aloha.md
related:
  - ../methods/imitation-learning.md
  - ../methods/action-chunking.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# Mobile ALOHA：全身遥操双臂移动操作 / Mobile ALOHA: Learning Bimanual Mobile Manipulation with Low-Cost Whole-Body Teleoperation

## 一句话定义

把底盘速度与双臂关节动作放进统一控制，利用静态 ALOHA 数据帮助训练移动示范。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| ALOHA | A Low-cost Open-source Hardware System for Bimanual Teleoperation | 双臂遥操作平台 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["双臂与移动底盘遥操"]
  N1["记录相机和全身动作"]
  N2["合训静态示范"]
  N3["移动与双臂执行"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

论文在每个移动任务 50 条示范的口径比较是否合训；真实厨房与开门是作者平台实验。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

本体尺寸、双臂可达域、标定及相机布置会改变泛化；与社区复现仓分开记。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [action-chunking](../methods/action-chunking.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-mobile-aloha.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
