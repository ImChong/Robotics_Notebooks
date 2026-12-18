---
type: method
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "平面抓取常以像素、夹爪矩形、角度和宽度表示并假定进给方向；空间抓取给 SE(3) 夹爪位姿，另检查进给路径与手指扫掠。"
original:
  - ../../sources/notes/shenlan-course-planar-vs-spatial-grasp-detection-original.md
sources:
  - ../../sources/notes/shenlan-course-planar-vs-spatial-grasp-detection-original.md
related:
  - grasp-pose-estimation.md
  - robot-visual-perception.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 平面与 6DoF 抓取检测 / Planar and 6DoF Grasp Detection

## 一句话定义

平面抓取常以像素、夹爪矩形、角度和宽度表示并假定进给方向；空间抓取给 SE(3) 夹爪位姿，另检查进给路径与手指扫掠。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| 6DoF | Six Degrees of Freedom | 对位置和朝向建模 |

## 为什么重要

Mousavian 等 6-DOF GraspNet 的表示、候选与评测设置；对照同批 GG-CNN 原文是本页的主要依据。

## 核心原理

平面抓取常以像素、夹爪矩形、角度和宽度表示并假定进给方向；空间抓取给 SE(3) 夹爪位姿，另检查进给路径与手指扫掠。

## 主要方法路线


```mermaid
flowchart LR
  N0["图像与深度或局部点云"]
  N1["生成候选抓取"]
  N2["可达与碰撞排查"]
  N3["执行并独立计分"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

在同一目标上比较矩形匹配、点云候选有效率、挑选成功率和真机 lift 成功率，禁止混用分母。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

平面抓取中的像素角度和宽度匹配，不等于三维候选的可达/碰撞检查；两篇的真机成功指标按各自对象组、夹爪和 lift 判据单独引用。

## 局限与风险

检测到目标实例不等于生成安全抓取，场景中的其他物体依然可挡路径。

## 关联页面

- [抓取力封闭](../concepts/force-closure.md)
- [grasp-pose-estimation](grasp-pose-estimation.md)
- [robot-visual-perception](robot-visual-perception.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-planar-vs-spatial-grasp-detection-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
