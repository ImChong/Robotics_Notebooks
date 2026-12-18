---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "网格输出投影关键点而非直接回归欧拉角；已知模型的三维角点与相机内参交给 PnP。"
project_id: yolo6d
arxiv: "1711.08848"
code: "https://github.com/Microsoft/singleshotpose"
original:
  - ../../sources/papers/shenlan-course-yolo6d.md
sources:
  - ../../sources/papers/shenlan-course-yolo6d.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/robot-visual-perception.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# YOLO 6D：单次检测加 PnP / Real-Time Seamless Single Shot 6D Object Pose Prediction

## 一句话定义

网格输出投影关键点而非直接回归欧拉角；已知模型的三维角点与相机内参交给 PnP。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| PnP | Perspective-n-Point | 用三维点及二维投影求相机/物体相对位姿 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["单帧 RGB"]
  N1["回归三维包围盒顶点的二维投影及中心"]
  N2["PnP"]
  N3["R、t"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

作者在 LINEMOD/Occluded LINEMOD 报告位姿误差，文中 Titan X Pascal 上约 50 FPS 的口径不是机器人闭环频率。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

需要已知实例的几何和有效对应，极度遮挡或对称物体会影响解的辨识。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-yolo6d.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
