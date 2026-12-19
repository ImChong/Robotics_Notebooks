---
type: concept
tags: [robotics, curriculum, manipulation, contact]
status: complete
updated: 2026-12-19
summary: "形封闭是几何约束，不借助摩擦。对一阶判定使用接触法向的约束；不通过一阶测试不等于任何几何下都没有更高阶限制。"
original:
  - ../../sources/notes/shenlan-course-form-closure-original.md
sources:
  - ../../sources/notes/shenlan-course-form-closure-original.md
related:
  - ../methods/grasp-pose-estimation.md
  - force-closure.md
  - ../queries/contact-wrench-closed-loop.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 抓取形封闭 / Form Closure in Grasping

## 一句话定义

形封闭是几何约束，不借助摩擦。对一阶判定使用接触法向的约束；不通过一阶测试不等于任何几何下都没有更高阶限制。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| DoF | Degrees of Freedom | 物体可独立变化的自由度 |

## 为什么重要

Lynch 与 Park 的 12.1.7 公开教材说明与图例是本页的主要依据。

## 核心原理


```mermaid
flowchart LR
  N0["刚体与接触法向"]
  N1["构造允许的瞬时运动"]
  N2["检验是否排除非零扭量"]
  N0 --> N1 --> N2
```

## 工程实践

用平面零件和几种挡块布局，画出可行的微小位移与转动，再用接触法向比较。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

制造间隙、物体柔顺和三维逃逸不在理想二维判定内。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [force-closure](force-closure.md)
- [接触力旋量闭环知识链](../queries/contact-wrench-closed-loop.md)：与无摩擦法向几何约束互补，衔接接触力旋量表示与力控闭环

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-form-closure-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
