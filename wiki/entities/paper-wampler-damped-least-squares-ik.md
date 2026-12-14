---
type: entity
project_id: wampler-damped-least-squares-ik
doi: "10.1109/TSMC.1986.289285"
venue: "IEEE Transactions on Systems, Man, and Cybernetics (1986)"
tags: [paper, robotics, kinematics, manipulation]
status: draft
updated: 2026-12-14
related:
  - ../methods/robotic-manipulation-systems.md
  - ../methods/newtons-method.md
  - ../formalizations/inverse-kinematics.md
original:
  - ../../sources/papers/wampler-damped-least-squares-ik.md
sources:
  - ../../sources/papers/wampler-damped-least-squares-ik.md
summary: "阻尼最小二乘在末端误差和关节修正幅度之间取折中。"
---

# 基于向量表达与阻尼最小二乘的机械臂逆运动学 | Manipulator Inverse Kinematic Solutions Based on Vector Formulations and Damped Least-Squares Methods

## 一句话定义

阻尼最小二乘在末端误差和关节修正幅度之间取折中。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| IK | Inverse Kinematics | 从任务目标求关节配置或局部运动 |
| FK | Forward Kinematics | 用当前关节配置计算位姿 |

## 为什么重要

先区分求解器输出、关节控制参考与完整的闭环执行；它们的误差和实时性不能用一个指标替代。

## 核心机制与方法

在线性化问题中，减小末端残差并惩罚关节增量范数。阻尼使小奇异值方向不再被直接按其倒数放大，但也会减小可跟踪的任务分量。该解释对应标准 DLS 目标，不把现代实现的参数约定倒推给原文。

图为阅读框架，不代表原文发布了可运行实现。

```mermaid
flowchart LR
    A["构造位姿误差"] --> B
    B["线性化关节到任务映射"] --> C
    C["求阻尼最小二乘增量"] --> D
    D["更新并复核残差"]
```

## 评测与对比

阻尼是软惩罚而不是硬限位，也不保证碰撞可行。正文未读完，未把其他论文的试验结果计入本文。

## 工程实践

在同一初值和步长上扫阻尼，分别记录残差、增量范数和迭代数；用独立约束或连续检查处理限位。

## 局限与风险

本页按归档注明的核对范围收录；不把相邻工作或现代代码版本的验证归给原文。

## 结论

阻尼最小二乘在末端误差和关节修正幅度之间取折中。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [牛顿法](../methods/newtons-method.md)
- [相关技术条目](../formalizations/inverse-kinematics.md)

## 参考来源

- [书目与核对范围](../../sources/papers/wampler-damped-least-squares-ik.md)

## 推荐继续阅读

- [逆运动学：解析、雅可比与冗余](../formalizations/inverse-kinematics.md)
