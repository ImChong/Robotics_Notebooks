---
type: method
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "目标是刚体旋转和度量平移；已知实例、类别尺寸估计和未见物体追踪的输入契约不同。BOP 划分可使用 MSSD、MSPD 和 VSD 处理对称性或可见面。"
original:
  - ../../sources/notes/shenlan-course-object-6d-pose-estimation-original.md
sources:
  - ../../sources/notes/shenlan-course-object-6d-pose-estimation-original.md
related:
  - grasp-pose-estimation.md
  - robot-visual-perception.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 物体 6D 位姿估计与对称性评测 / 6D Object Pose Estimation and Symmetry-Aware Evaluation

## 一句话定义

目标是刚体旋转和度量平移；已知实例、类别尺寸估计和未见物体追踪的输入契约不同。BOP 划分可使用 MSSD、MSPD 和 VSD 处理对称性或可见面。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| BOP | Benchmark for 6D Object Pose Estimation | 统一位姿估计协议 |
| MSSD | Maximum Symmetry-Aware Surface Distance | 考虑物体对称性，衡量三维表面偏差 |
| MSPD | Maximum Symmetry-Aware Projection Distance | 考虑物体对称性，衡量图像投影偏差 |
| VSD | Visible Surface Discrepancy | 按可见表面衡量位姿误差 |

## 为什么重要

BOP 官方任务定义与 6D pose localization 指标说明是本页的主要依据。

## 核心原理

目标是刚体旋转和度量平移；已知实例、类别尺寸估计和未见物体追踪的输入契约不同。BOP 划分可使用 MSSD、MSPD 和 VSD 处理对称性或可见面。

## 主要方法路线


```mermaid
flowchart LR
  N0["RGB 或 RGB-D"]
  N1["实例定位与对应"]
  N2["求物体到相机坐标变换"]
  N3["对称性校验与评分"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

保存内参、深度单位、物体模型、变换方向和时间戳；转到机器人基座验证，并与抓取姿态分别报告。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

同一外观可能存在多个对称等价位姿；分数不代表可达性、碰撞或夹持稳定。

## 关联页面

- [SE(3) 表示](../formalizations/se3-representation.md)
- [grasp-pose-estimation](grasp-pose-estimation.md)
- [抓取方案选型](../queries/grasp-policy-selection.md) — 将已知物体的位姿估计结果接入离线抓取候选和运动规划。
- [robot-visual-perception](robot-visual-perception.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-object-6d-pose-estimation-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
