---
type: method
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "先做时间对齐和失效检测，再用 Kalman 或适合 SO(3) 的状态估计抑制抖动；末端轨迹转换成关节参考前要处理支路、速度限制及奇异。"
original:
  - ../../sources/notes/shenlan-course-timestamped-target-pose-tracking-original.md
sources:
  - ../../sources/notes/shenlan-course-timestamped-target-pose-tracking-original.md
related:
  - ../formalizations/kalman-filter.md
  - ../formalizations/inverse-kinematics.md
  - action-chunking.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 目标位姿滤波与轨迹跟踪 / Timestamped Target Pose Filtering and Trajectory Tracking

## 一句话定义

先做时间对齐和失效检测，再用 Kalman 或适合 SO(3) 的状态估计抑制抖动；末端轨迹转换成关节参考前要处理支路、速度限制及奇异。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| IK | Inverse Kinematics | 从目标位姿求关节参考 |

## 为什么重要

Modern Robotics 第 11 章任务空间运动控制；滤波补充参见站内 Kalman 形式化是本页的主要依据。

## 核心原理

先做时间对齐和失效检测，再用 Kalman 或适合 SO(3) 的状态估计抑制抖动；末端轨迹转换成关节参考前要处理支路、速度限制及奇异。

## 主要方法路线


```mermaid
flowchart LR
  N0["带采样时刻的目标位姿"]
  N1["门控与滤波"]
  N2["坐标转换和插补"]
  N3["IK 与控制器跟踪"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

用阶跃、匀速和接触三段验证延迟、峰值误差、抖动和丢帧保护；动作块时间集成主要做参考平滑，闭环控制仍需反馈。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

先把参考扭量用伴随变换转到实际末端系，再叠加李代数误差的反馈，并经雅可比（伪）逆转成关节速度。时间戳门控与滤波属于该控制器的上游；滤过的参考不代表闭环已跟住。

## 局限与风险

不能对四元数四个分量直接当独立欧式量平均；插补和平滑可能拖慢扰动回退。

## 关联页面

- [kalman-filter](../formalizations/kalman-filter.md)
- [inverse-kinematics](../formalizations/inverse-kinematics.md)
- [action-chunking](action-chunking.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-timestamped-target-pose-tracking-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
