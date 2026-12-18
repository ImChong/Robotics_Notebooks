---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "将同一物体的多个有效抓取视为多峰分布，生成器从潜空间采样，再用独立评价器筛查与优化。"
project_id: 6dof-graspnet
arxiv: "1905.10520"
code: "https://github.com/NVlabs/6dof-graspnet"
original:
  - ../../sources/papers/shenlan-course-6dof-graspnet.md
sources:
  - ../../sources/papers/shenlan-course-6dof-graspnet.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/trajectory-optimization.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 6-DOF GraspNet：生成空间抓取候选 / 6-DOF GraspNet: Variational Grasp Generation for Object Manipulation

## 一句话定义

将同一物体的多个有效抓取视为多峰分布，生成器从潜空间采样，再用独立评价器筛查与优化。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| 6DoF | Six Degrees of Freedom | 三维平移加旋转 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["对象局部点云"]
  N1["条件 VAE 采样 SE(3) 抓取"]
  N2["评价器打分与细化"]
  N0 --> N1 --> N2
```

## 工程实践

论文分别测覆盖率、候选质量与真机抓取；不是后续 GraspNet-1Billion 数据集。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

真机 Franka Panda 与 D415，17 物体 × 三种稳定姿势共 51 次，抬高 10 cm 未掉落为通过；方法 45/51、GPD 24/51。表 1 的 90% 是按物体类别宏平均，不是全回合的 88%。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

只渲染常见视点不足以替代对未观测几何的验证；演示依赖对象点云与实际机器臂执行。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-6dof-graspnet.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
