---
type: entity
project_id: siciliano-1990-closed-loop-ik
doi: "10.1017/S0263574700000096"
venue: "Robotica (1990)"
tags: [paper, robotics, kinematics, manipulation]
status: draft
updated: 2026-12-14
related:
  - ../methods/robotic-manipulation-systems.md
  - ../methods/newtons-method.md
  - ../formalizations/inverse-kinematics.md
original:
  - ../../sources/papers/siciliano-1990-closed-loop-ik.md
sources:
  - ../../sources/papers/siciliano-1990-closed-loop-ik.md
summary: "二阶闭环逆运动学用末端跟踪误差产生关节参考位置、速度和加速度。"
---

# 面向在线关节控制的闭环逆运动学 | A Closed-Loop Inverse Kinematic Scheme for On-Line Joint-Based Robot Control

## 一句话定义

二阶闭环逆运动学用末端跟踪误差产生关节参考位置、速度和加速度。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| IK | Inverse Kinematics | 从任务目标求关节配置或局部运动 |
| FK | Forward Kinematics | 用当前关节配置计算位姿 |

## 为什么重要

先区分求解器输出、关节控制参考与完整的闭环执行；它们的误差和实时性不能用一个指标替代。

## 核心机制与方法

这不是把一个当前位置求解器当作整机控制器：在运动学层闭合误差回路，输出供计算力矩等关节控制使用的参考。作者比较基于逆雅可比的方案与避免矩阵求逆的转置方案；简化转置方案牺牲精确跟踪，换取有界误差。

图为阅读框架，不代表原文发布了可运行实现。

```mermaid
flowchart LR
    A["末端参考与实际位姿"] --> B
    B["构造二阶跟踪误差"] --> C
    C["求关节加速度参考"] --> D
    D["积分得到速度与位置参考"]
```

## 评测与对比

原文验证是六自由度 PUMA 类机械臂仿真。肩/腕初始奇异案例的误差和加速度会先增大，不能据此声称普适脱离奇异或真机稳定。

## 工程实践

在仿真中分别记录任务空间误差、参考加速度峰值与关节实际跟踪误差，不把运动学收敛当成整机闭环验证。

## 局限与风险

本页按归档注明的核对范围收录；不把相邻工作或现代代码版本的验证归给原文。

## 结论

二阶闭环逆运动学用末端跟踪误差产生关节参考位置、速度和加速度。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [牛顿法](../methods/newtons-method.md)
- [相关技术条目](../formalizations/inverse-kinematics.md)

## 参考来源

- [书目与核对范围](../../sources/papers/siciliano-1990-closed-loop-ik.md)

## 推荐继续阅读

- [逆运动学：解析、雅可比与冗余](../formalizations/inverse-kinematics.md)
