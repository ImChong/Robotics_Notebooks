---
type: concept
tags: [robotics, curriculum, manipulation, contact]
status: complete
updated: 2026-12-19
summary: "把摩擦切向力和力矩转到同一个物体系，以接触原子扳手的正包络是否覆盖空间判定。在离散锥近似下可用正生成或原点内点测试。"
original:
  - ../../sources/notes/shenlan-course-force-closure-original.md
sources:
  - ../../sources/notes/shenlan-course-force-closure-original.md
related:
  - ../methods/grasp-pose-estimation.md
  - form-closure.md
  - ../queries/contact-wrench-closed-loop.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 抓取力封闭 / Force Closure in Grasping

## 一句话定义

把摩擦切向力和力矩转到同一个物体系，以接触原子扳手的正包络是否覆盖空间判定。在离散锥近似下可用正生成或原点内点测试。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| DoF | Degrees of Freedom | 扳手须覆盖的力与力矩维度 |

## 为什么重要

Lynch 与 Park 的 12.2.3 公开教材说明与图例是本页的主要依据。

## 核心原理


```mermaid
flowchart LR
  N0["接触几何与摩擦"]
  N1["接触力锥"]
  N2["抓取扳手空间"]
  N3["判定能否抵消任意方向扰动"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

给平行夹爪设定保守摩擦系数，再检查外部扳手、实际夹力和执行器限制。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

数学条件下可抵消任意方向的扳手不等于有限夹力可抵消任意幅值，也不等于动态鲁棒。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [form-closure](form-closure.md)
- [接触力旋量闭环知识链](../queries/contact-wrench-closed-loop.md)：将接触力锥与抓取扳手空间衔接至接触估计与力位闭环控制

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-force-closure-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
