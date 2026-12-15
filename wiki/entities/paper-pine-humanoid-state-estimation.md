---
type: entity
project_id: pine-humanoid-state-estimation
tags: [paper, robotics]
status: complete
updated: 2026-12-15
arxiv: "2612.18951"
summary: "不用实录运动轨迹训练，用模型抽样状态和物理约束学习 IMU 传播后的校正。"
sources:
  - ../../sources/papers/pine-humanoid-state-estimation-arxiv-2612-18951.md
original:
  - ../../sources/papers/pine-humanoid-state-estimation-arxiv-2612-18951.md
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/robot-state-estimation-workflow.md
---

# PINE：不依赖实录轨迹的人形状态估计 | PINE: Learning Humanoid State Estimation from Collocation Points under Physical Constraints

## 一句话定义

不用实录运动轨迹训练，用模型抽样状态和物理约束学习 IMU 传播后的校正。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| IMU | Inertial Measurement Unit | 递推用惯性传感器 |

## 为什么重要

纯惯性积分会累积漂移；依赖录制轨迹的学习方法还需要采数据。配点把训练信号改为模型和约束。

## 核心原理

从机器人模型生成相互独立的配点，使用惯性运动学一致性及接触约束学习校正；部署用 IMU 和关节测量，解析传播与学习校正组成递推。

```mermaid
flowchart LR
  A["机器人模型采样状态"] --> B
  B["物理一致性训练校正器"] --> C
  C["IMU 和关节测量递推"] --> D
  D["输出位姿与速度"]
```

## 评测与证据

26 条 G1 真机记录中平均绝对轨迹误差 1.09 m、旋转误差 3.6°；轨迹误差比本评测最强对照低 49%。另外三项未见仿真任务报告位置 0.083 m、速度 0.056 m/s。

## 与其他工作对比

对照解析传播、接触校正和学习校正，按运动类型报告漂移；不要混算真机轨迹误差与仿真状态误差。

## 工程实践

复核时固定基线配置与评测口径，并给关键成功指标保留原始计数。

本次为论文核对，未验证可运行实现。

## 局限与风险

不使用实录训练轨迹不等于不需要设备模型或真实评测；不是可直接迁移到任意人形机器人的结论。

## 结论

训练不依赖实录动作，但真正的工程价值仍需通过接触变化下的实机漂移量判断。

## 关联页面

- [人形机器人运动](../tasks/humanoid-locomotion.md)
- [机器人状态估计流程](../methods/robot-state-estimation-workflow.md)

## 参考来源

- [一手资料归档](../../sources/papers/pine-humanoid-state-estimation-arxiv-2612-18951.md)

## 推荐继续阅读

- [论文正文](https://arxiv.org/pdf/2612.18951v1)
