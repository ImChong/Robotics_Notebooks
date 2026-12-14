---
type: entity
project_id: wampler-damped-least-squares-ik
doi: "10.1109/TSMC.1986.289285"
venue: "IEEE Transactions on Systems, Man, and Cybernetics (1986)"
tags: [paper, robotics, kinematics, manipulation]
status: complete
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

pp. 94–96 以末端线速度与角速度组成部分速度矩阵，避免把角速度直接当作欧拉角导数；先在各连杆坐标系求列向量，再在统一坐标系组装。pp. 97–99 区分冗余零空间与秩亏，并在式 (34)–(41) 用残差平方加关节速度平方惩罚。奇异分量的增益为 σ/(σ²+α²)，不会在 σ 接近零时爆炸；式 (38)–(39) 还给出偏好速度与加权惩罚的变式。

图为阅读框架，不代表原文发布了可运行实现。

```mermaid
flowchart LR
    A["构造位姿误差"] --> B
    B["线性化关节到任务映射"] --> C
    C["求阻尼最小二乘增量"] --> D
    D["更新并复核残差"]
```

## 评测与对比

图 3 用单位长度单连杆对比阈值伪逆与三种阻尼：阻尼得到连续速度，代价是无法精确跟踪奇异附近的水平速度指令。p. 100 给出的 Stanford Arm 乘加次数是算法代价比较，不是实测时延；球腕拆分的近似结论依赖论文所用的长度归一化和阻尼。

## 工程实践

在同一初值和步长上扫阻尼，分别记录残差、增量范数和迭代数；用独立约束或连续检查处理限位。

## 局限与风险

原文比较正规方程的 Cholesky 与增广系统的 QR，并将逆加速度归约到同类求解。阻尼不会恢复不可达方向，也不是关节速度、关节限位或碰撞的硬约束。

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
