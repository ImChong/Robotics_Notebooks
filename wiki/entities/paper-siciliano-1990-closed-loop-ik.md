---
type: entity
project_id: siciliano-1990-closed-loop-ik
doi: "10.1017/S0263574700000096"
venue: "Robotica (1990)"
tags: [paper, robotics, kinematics, manipulation]
status: complete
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

§II–III 将末端位姿和速度误差反馈到关节加速度，积分得到速度与位置参考。命题 1 在雅可比满秩等条件下给出二阶误差动力学；其姿态误差在相对转角 180° 时不能区分目标与错误姿态。命题 2 用滑动误差与雅可比转置，依赖雅可比乘其转置一致正定来推出收敛；秩亏时，落在转置零空间中的误差可能让该步停滞。式 (23) 去掉引起加速度抖动的项，时变轨迹要区分最终有界与静止目标下的渐近行为。

图为阅读框架，不代表原文发布了可运行实现。

```mermaid
flowchart LR
    A["末端参考与实际位姿"] --> B
    B["构造二阶跟踪误差"] --> C
    C["求关节加速度参考"] --> D
    D["积分得到速度与位置参考"]
```

## 评测与对比

§IV 用六自由度、零偏置的 PUMA 类模型，以相同求解频率比较各方案，数值上用 Simpson 积分。图 2–8 比较开环漂移、逆雅可比的误差校正、完整转置方案的加速度抖动与简化方案的折中；图 9–10 的初值同时落在肩和腕奇异处，选定轨迹下误差和加速度先升高、误差随后下降。1 kHz 是论文给定的数值比较口径，不是真机测量。

## 工程实践

在仿真中分别记录任务空间误差、参考加速度峰值与关节实际跟踪误差，不把运动学收敛当成整机闭环验证。

## 局限与风险

图 1 的反馈来自求解器计算的关节参考，不是机器人传感器读数。§V 将冗余内运动、约束和任务优先级列作后续问题；本文没有给出离散时间增益上界，也没有证明任意初值或任意奇异构型都能稳定通过。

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
