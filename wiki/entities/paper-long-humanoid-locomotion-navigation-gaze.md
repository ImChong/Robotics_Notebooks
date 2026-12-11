---
type: entity
project_id: long-humanoid-locomotion-navigation-gaze
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-11
arxiv: "2612.15247"
original:
  - ../../sources/papers/long-humanoid-locomotion-navigation-gaze.md
sources:
  - ../../sources/papers/long-humanoid-locomotion-navigation-gaze.md
related:
  - ../methods/pie-perceptive-locomotion.md
  - ../tasks/humanoid-locomotion.md
summary: "用一个策略和一个训练阶段同时学习人形机器人的身体移动和主动看路。"
---

# 统一学习人形机器人行走、导航与视线 / LoNG: Learning Unified Humanoid Locomotion, Navigation, and Gaze

## 一句话定义

用一个策略和一个训练阶段同时学习人形机器人的身体移动和主动看路。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| LoNG | Locomotion, Navigation, and Gaze | 统一行走、导航与视线控制 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 苏黎世联邦理工学院 Robotic Systems Lab、Flexion Robotics |
| 作者或维护者 | Fan Yang、David Hoeller、Mitja Alge、Dylan Vogel、Julian Nubert、Nikita Rudin、Cesar Cadena、Marco Hutter |

用一个策略和一个训练阶段同时学习人形机器人的身体移动和主动看路。

## 核心原理

深度帧按照头部姿态重投影为机器人坐标下的高度网格。短时程稳定和长时程到达由各自 critic 优化，回看先验鼓励头部关注之后将经过的区域，不需要参考人体动作或教师策略。

```mermaid
flowchart LR
  S0["深度帧跟随头部变化"] --> S1
  S1["重投影机器人中心高度网格"] --> S2
  S2["分别优化稳定与导航"] --> S3
  S3["同一策略输出步态与视线"]
```

## 评测与证据

障碍与迷宫仿真中，目标到达率为 80.9%；同奖励、共用时间尺度的对照最高 20.2%。真机是改装带两自由度颈部的 G1，演示含楼梯、避障以及超过 20 米的导航；表 S9 在三处场景记录了 77/85 次目标位姿到达，四次停滞、四次急停。

## 工程实践

策略和地形重投影在 Jetson Thor 上以 50 Hz 运行。复现前确认颈部自由度、深度外参、底盘状态估计和更新节拍。论文以深度为地形输入，但真机位姿与速度由包含激光雷达的估计器提供。

### 源码运行时序图

**不适用**：已核对 arXiv:2612.15247 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 局限与风险

真机表 S9 无仿真采用的统一时限，77/85 不能与仿真到达率直接横比；标准头部固定的 G1 不具备相同的硬件接口。没有核实独立官方可运行代码。

## 关联页面

- [方法入口：pie-perceptive-locomotion](../methods/pie-perceptive-locomotion.md)
- [交叉阅读：humanoid-locomotion](../tasks/humanoid-locomotion.md)

## 参考来源

- [论文原文归档](../../sources/papers/long-humanoid-locomotion-navigation-gaze.md)

## 推荐继续阅读

- [LoNG: Learning Unified Humanoid Locomotion, Navigation, and Gaze（arXiv HTML）](https://arxiv.org/html/2612.15247v1)
