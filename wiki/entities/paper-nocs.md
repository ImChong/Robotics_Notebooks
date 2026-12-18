---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "用类别规范坐标建立实例间共享的几何对应；推理不要求测试实例 CAD，深度为对齐提供尺度。"
project_id: nocs
arxiv: "1901.02970"
code: "https://github.com/hughw19/NOCS_CVPR2019"
original:
  - ../../sources/papers/shenlan-course-nocs.md
sources:
  - ../../sources/papers/shenlan-course-nocs.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/robot-visual-perception.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# NOCS：类别级物体位姿与尺寸 / Normalized Object Coordinate Space for Category-Level 6D Object Pose and Size Estimation

## 一句话定义

用类别规范坐标建立实例间共享的几何对应；推理不要求测试实例 CAD，深度为对齐提供尺度。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| NOCS | Normalized Object Coordinate Space | 共享的规范物体坐标空间 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["RGB-D"]
  N1["分割与逐像素归一坐标"]
  N2["与度量深度点对齐"]
  N3["旋转、平移和尺寸"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

CAMERA 真实背景合成场景与 REAL 数据分开评测；观察 3D IoU 和旋转、平移阈值。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

网络用 RGB 预测规范坐标与掩码；测得的深度在后段做 Umeyama/RANSAC 相似变换并恢复度量尺度。CAMERA 用真实背景合成前景；REAL275 是 2,750 张真实帧而不是抓取回合。类别已见不等于开放类别。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

类别已知不等于开放类别；对称类和遮挡需求显式处理；与实例级 YOLO 6D 的资产假设不同。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-nocs.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
