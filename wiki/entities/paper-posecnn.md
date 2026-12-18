---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "每像素预测指向中心的单位方向并投票，再估中心深度；旋转分支对物体区域回归四元数。ShapeMatch-Loss 不因对称等价姿态误罚。"
project_id: posecnn
arxiv: "1711.00199"
original:
  - ../../sources/papers/shenlan-course-posecnn.md
sources:
  - ../../sources/papers/shenlan-course-posecnn.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/robot-visual-perception.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# PoseCNN：遮挡场景中的物体位姿 / PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation in Cluttered Scenes

## 一句话定义

每像素预测指向中心的单位方向并投票，再估中心深度；旋转分支对物体区域回归四元数。ShapeMatch-Loss 不因对称等价姿态误罚。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| ICP | Iterative Closest Point | 用几何近邻迭代细化位姿 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["RGB"]
  N1["实例掩码与中心投票"]
  N2["平移、旋转"]
  N3["可选深度 ICP"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

YCB-Video 和 OccludedLINEMOD；RGB 主干结果与使用深度 ICP 的结果分别比较。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

语义头输出每像素类别，实例是在同类方向投票后用中心峰和 NMS 分开，不是独立实例掩码分支。表 II 的全类 ADD／ADD-S AUC 从 RGB 的 53.7／75.9 提升到加入深度 ICP 的 79.3／93.0；AUC 距离上限为 10 cm。

## 局限与风险

部署时应记录相机内参、目标资产版本以及是否启用深度后处理。

## 结论

已知实例设定：不要把对已知网格的评测写成对未见物体的泛化；物体坐标系和对称性随数据集定义。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-posecnn.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
