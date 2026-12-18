---
type: concept
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "用内参把像素和有效深度反投影到深度传感器坐标系；不同光心要先用刚体外参再投到彩色像素，不能简单按相同下标拼接。"
original:
  - ../../sources/notes/shenlan-course-rgbd-camera-model-original.md
sources:
  - ../../sources/notes/shenlan-course-rgbd-camera-model-original.md
related:
  - ../methods/robot-visual-perception.md
  - hand-eye-calibration.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# RGB-D 相机投影与深度对齐 / RGB-D Camera Projection and Depth Alignment

## 一句话定义

用内参把像素和有效深度反投影到深度传感器坐标系；不同光心要先用刚体外参再投到彩色像素，不能简单按相同下标拼接。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RGB-D | Red, Green, Blue and Depth | 已对齐或待对齐的彩色与深度 |

## 为什么重要

RealSense 官方投影、反投影、外参与深度单位文档是本页的主要依据。

## 核心原理


```mermaid
flowchart LR
  N0["内参和深度尺度"]
  N1["像素反投影"]
  N2["深度到 RGB 外参"]
  N3["RGB 对齐点云"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

用棋盘边缘或开阔平面验证对齐误差，用近远两点检查毫米米单位、空洞与边缘遮挡。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

双目或主动深度有反光和遮挡空洞；时间同步误差与几何标定误差应拆开。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [hand-eye-calibration](hand-eye-calibration.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-rgbd-camera-model-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
