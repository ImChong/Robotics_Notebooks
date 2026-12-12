---
type: entity
project_id: long-humanoid-locomotion-navigation-gaze
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-12
arxiv: "2612.15247"
project: https://long-humanoid.github.io/
original:
  - ../../sources/papers/long-humanoid-locomotion-navigation-gaze.md
sources:
  - ../../sources/papers/long-humanoid-locomotion-navigation-gaze.md
  - ../../sources/sites/long-humanoid-project.md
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
| PPO | Proximal Policy Optimization | 单阶段联合训练使用的强化学习方法 |
| DoF | Degree of Freedom | 真机颈部与身体的关节自由度 |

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

障碍与迷宫仿真中，目标到达率为 80.9%；同奖励、共用时间尺度的对照最高 20.2%。真机是改装带两自由度颈部的 G1，演示含楼梯、避障以及超过 20 米的导航；表 S9 在三处场景记录了 77/85 次目标位姿到达，四次停滞、四次急停。分场景为校园楼梯 26/28、障碍场 17/23、办公室 34/34；分母是目标位姿到达尝试，不是视频片段数。

## 工程实践

策略和地形重投影在 Jetson Thor 上以 50 Hz 运行，策略输出包含颈部的全身关节位置目标，不是导航路点，也不是 50 Hz 的电机力矩环频率。复现前确认颈部自由度、深度外参、底盘状态估计和更新节拍。论文以深度为地形输入，但真机位姿与速度由包含激光雷达的估计器提供。

### 源码运行时序图

**不适用**：[官方项目页](https://long-humanoid.github.io/) 已发布。其固定版本仓库仅提供静态站点和视频素材，不是 LoNG 的训练或部署源码；未见官方可运行实现或检查点。

## 结论

一个循环策略同时学会行走、找路和转头；训练目标使用两套时间尺度，并非部署时接上两层控制器。

- 确认真机感知依赖，不能把只有深度地形输入误读为位姿估计不用激光雷达。
- 对比主动视线时保留固定视线对照：同为高度网格输入时，论文报告 80.9% 和 80.8%，不支持主动视线带来明显的总体到达率提升。
- 住宅片段是官方仿真成功回放，与楼梯等真机记录分开。

## 与其他工作对比

分层方法常把导航输出交给先训好的行走控制器；LoNG 将两个时间尺度保留在训练目标中，部署则由同一个策略输出关节目标。与 [InstantTrack 真机论文](./paper-instanttrack-real-robot.md) 不同，这里没有需要逐帧复现的人体动作参考，两者的真机结果不可按成功率排名。

## 局限与风险

真机表 S9 无仿真采用的统一时限，77/85 不能与仿真到达率直接横比；标准头部固定的 G1 不具备相同的硬件接口。没有核实独立官方可运行代码。

## 关联页面

- [方法入口：pie-perceptive-locomotion](../methods/pie-perceptive-locomotion.md)
- [交叉阅读：humanoid-locomotion](../tasks/humanoid-locomotion.md)

## 参考来源

- [论文原文归档](../../sources/papers/long-humanoid-locomotion-navigation-gaze.md)

- [官方项目页与影片核对](../../sources/sites/long-humanoid-project.md)

## 推荐继续阅读

- [LoNG: Learning Unified Humanoid Locomotion, Navigation, and Gaze（arXiv HTML）](https://arxiv.org/html/2612.15247v1)
