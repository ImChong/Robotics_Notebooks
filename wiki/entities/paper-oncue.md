---
type: entity
project_id: oncue
tags: [paper, humanoid, whole-body-control, manipulation]
status: complete
updated: 2026-12-15
arxiv: "2612.16075"
project: https://sii-k7.github.io/OnCue/
summary: "冻结人形全身策略，在反馈端减去独立手臂命令引起的预测关节变化，同时保留物理 IMU，避免身体策略与外接控制器互相抵消。"
original: ../../sources/papers/oncue-arxiv-2612-16075.md
sources:
  - ../../sources/papers/oncue-arxiv-2612-16075.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
  - ./unitree-g1.md
  - ./paper-poolbot.md
---

# OnCue：复用人形全身策略做精细操作 | OnCue: Reusing a Humanoid Whole-Body Policy for Precision Manipulation

## 一句话定义

外接手臂执行精细任务，用因果响应模型从编码器反馈中减去该外接命令预计引起的运动，让冻结的全身策略继续响应真实的身体扰动。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| WBC | Whole-Body Control | 管全身姿态和稳定性 |
| IMU | Inertial Measurement Unit | 原样送入基座策略的实际惯性反馈 |
| FK | Forward Kinematics | 用关节状态估计机身和末端几何 |
| RMS | Root Mean Square | 论文用来统计部分误差，不等于任务成功率 |

## 为什么重要

直接覆盖手臂动作，冻结策略可能把编码器变化当成失稳，再用躯干和腿反向补偿。OnCue 不隐藏一切手臂反馈，而是估计外接命令可解释的那部分，保留真实误差和 IMU 供原策略响应。

## 核心原理

独立手臂控制器下发目标；因果模型根据命令历史预测关节位置和速度响应，在原策略的编码器输入分支扣除预测变化。实际惯性反馈不做这项处理。可选躯干支撑与反馈校正分别作用，部署前用局部稳定性筛查发现响应时间选择不当的情况。

```mermaid
flowchart LR
  A["精细任务目标"] --> B["外接手臂控制器"]
  B --> C["关节目标与历史"]
  C --> D["预测命令诱发的关节响应"]
  E["编码器实际反馈"] --> F["实际反馈减预测响应"]
  D --> F
  F --> G["冻结的全身策略"]
  H["真实 IMU"] --> G
  G --> I["身体控制"]
```

## 实验与评测

- **真机（§5、图 5）**：Unitree G1 用头部 RGB-D、编码器、IMU 和 ArUco 标记完成长切球，进球 18/24。外部高速视频用于测量出球角度，不是在线动作输入。该结果不是整局清台成功率。
- **仿真（表 1）**：台球每模式 400 试次，按各自起点完成 OnCue 389、直接覆盖 28；按共同起点的完成集合另报。绘图、到达、保持另做迁移试验，任务数和统计条件不同。

## 与其他工作对比

直接覆盖不改变原策略的观测；只据信号置零或冻结手臂反馈会牺牲真实反馈。OnCue 试图区分命令响应与其余误差，在部署时接入任务控制，不是重新学习双臂或全身策略。[全身运动跟踪](../methods/whole-body-motion-tracking.md)是其复用的下层能力，而非对应台球任务本身。

## 工程实践

检查控制命令与编码器时间戳、估计延迟和执行器响应是否匹配。把关节跟踪、躯干扰动、失稳和任务成功分别记录；局部稳定筛查不替代硬件安全限制或独立低风险验证。

## 局限与风险

筛查是局部的，不能保证任意动作和起始状态稳定。真机验证集中在指定台球任务；其他任务来自仿真。官方站点的 Code 按钮仍标 soon，未核实公开实现，未执行实验。

## 结论

OnCue 的贡献是反馈解耦，不是台球专用动作生成。是否成功复用冻结控制器取决于命令响应模型和原策略的稳定余量。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [移动操作](../tasks/loco-manipulation.md)
- [Unitree G1](./unitree-g1.md)

## 参考来源

- [arXiv v2](https://arxiv.org/abs/2612.16075v2)
- [官方项目](https://sii-k7.github.io/OnCue/)
- [全文核对记录](../../sources/papers/oncue-arxiv-2612-16075.md)

## 推荐继续阅读

先看原文反馈架构，再读表 1 和真机图 5，把身体稳定与进球分开判断。
