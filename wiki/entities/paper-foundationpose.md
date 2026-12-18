---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "共享渲染式比较、细化与评分结构；无 CAD 设定利用参考图像建立物体表示，并非无参考输入。跟踪从上一帧估计出发，初始化须比较多候选。"
project_id: foundationpose
arxiv: "2312.08344"
code: "https://github.com/NVlabs/FoundationPose"
original:
  - ../../sources/papers/shenlan-course-foundationpose.md
sources:
  - ../../sources/papers/shenlan-course-foundationpose.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/robot-visual-perception.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# FoundationPose：新物体 6D 初始化与追踪 / FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects

## 一句话定义

共享渲染式比较、细化与评分结构；无 CAD 设定利用参考图像建立物体表示，并非无参考输入。跟踪从上一帧估计出发，初始化须比较多候选。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| CAD | Computer-Aided Design | 已知物体几何的一种来源 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["物体网格或参考视图 + RGB-D"]
  N1["渲染候选"]
  N2["位姿细化与排序"]
  N3["后续帧跟踪"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

论文分别测 model-based 与 model-free，以及检测和追踪；不同模式的频率不能互换。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

遮挡丢跟踪时需重定位；运行前要校准深度、内参和物体系，不是开箱即用的抓取控制器。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-foundationpose.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
