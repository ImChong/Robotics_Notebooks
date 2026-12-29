---
type: entity
project_id: unitree-dex5s-pen-spin
code: https://github.com/unitreerobotics/unitree_dex5s_pen_spin
repository_owner: unitreerobotics
tags: [repo, unitree, dexterous-hand, manipulation, reinforcement-learning, teleoperation]
status: complete
updated: 2026-12-29
summary: "22 自由度 Dex5-S 以 SuperMimic 式可微世界模型预测运动与手笔接触，训练仿真转笔策略；公开训练、评测与 checkpoint，真机部署代码尚未发布。"
original:
  - ../../sources/repos/unitree-dex5s-pen-spin.md
sources:
  - ../../sources/repos/unitree-dex5s-pen-spin.md
related:
  - ./paper-supermimic.md
  - ./unitree-dexterous-hand-services.md
  - ../methods/model-based-rl.md
  - ../methods/reinforcement-learning.md
  - ../tasks/manipulation.md
---

# Unitree Dex5-S Pen Spin：可微世界模型转笔

## 一句话定义

22 自由度 Dex5-S 以 SuperMimic 式可微世界模型预测运动与手笔接触，训练仿真转笔策略；公开训练、评测与 checkpoint，真机部署代码尚未发布。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DoF | Degrees of Freedom | 灵巧手自由度 |
| RL | Reinforcement Learning | 强化学习 |
| IK | Inverse Kinematics | 从关键点约束到关节位置 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 宇树科技（Unitree Robotics） |
| 版本与许可 | 22-DoF Dex5-S；Isaac Lab 3.0 / Newton / MuJoCo Warp，Python 3.12、CUDA 13.0；BSD-3-Clause，第三方许可另计。 |
| 代码 | [固定提交](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/0f39c6abad551d3d796b335b89b9449cfda1da9d) |

## 为什么重要

面向灵巧手实际研发，运动参考或视觉关键点和目标关节之间，需要区分几何重定向、控制优化及物理回放验证。

## 核心机制与流程

从 10 段参考动作和 27 个实测起始姿态构建跟踪任务；GPU 仿真采集状态、动作、接触、力矩和终止标签到 buffer；世界模型训练窗口 8 步、每轮 10 个 batch，预测状态差分和接触 logits，起始接触用仿真观测、后续 sigmoid 预测保持可微。前 500 iter 只拟合世界模型，随后 actor/critic 在 imagined rollout 优化，最大 horizon 32，actor EMA 用于评测。默认 8192 环境、20000 iter；200 Hz 物理步/decimation 4 = 50 Hz 策略，motion tracking 的 22 维关节输出经过动作处理；不等于真机电机伺服频率。

```mermaid
flowchart LR
  N0["参考动作与随机起始"] --> N1["Newton 仿真 rollout"]
  N1["Newton 仿真 rollout"] --> N2["Replay buffer"]
  N2["Replay buffer"] --> N3["可微状态与接触世界模型"]
  N3["可微状态与接触世界模型"] --> N4["Actor/critic 解析梯度更新"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant T as train.py
  participant R as Runner
  participant E as Newton env
  participant W as World Model
  T->>R: 启动训练
  loop GPU rollout
    R->>E: actor 动作
    E-->>R: 状态 接触 奖励
  end
  R->>W: buffer 拟合多步状态及接触
  W-->>R: 可微 rollout
  R->>R: policy_update 与 checkpoint
```

## 工程实践

官方仓库含 10 条 .npz、仿真源码和 ref_model.pt 入口；先使用 --smoke（64 env×2 iter）核对本地栈，再评测 checkpoint；无真实硬件部署入口，不能称全链路开源。

## 验证与评测

作者报告 10 条训练动作各 128 条试验、seed42；nominal（仍有物理随机化和观测噪声）1195/1280=93.36%，额外扰动1105/1280=86.33%，存活比例95.0%/90.7%；每回合首帧保持 1 秒，仅计首次 episode；丢笔或位置/倾角超 5.5cm/65° 失败，无数值异常剔除。真机 D435+SAM3+FoundationPose 仅演示，未公布等量真机成功率。独立核对 per-clip 总和与频率、30 个选取 Python 文件 AST 解析通过；没有重训或闭环运行。

## 局限与风险

世界模型 imitation 质量取决于数据、标定、接触与扰动覆盖。训练集成功率不能外推新动作或真机。SAM3 与 FoundationPose、IsaacLab 等依赖单独核对许可；真机应核对硬件限制与安全。

## 关联页面

- [paper-supermimic](./paper-supermimic.md)
- [unitree-dexterous-hand-services](./unitree-dexterous-hand-services.md)
- [model-based-rl](../methods/model-based-rl.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [manipulation](../tasks/manipulation.md)

- [运动重定向纵深路线](../../roadmap/depth-motion-retargeting.md)

## 参考来源

- [官方源码和评测归档](../../sources/repos/unitree-dex5s-pen-spin.md)
- [官方 README](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/0f39c6abad551d3d796b335b89b9449cfda1da9d/README.md)

## 推荐继续阅读

- [独立 365 字节接落笔与自由转笔实验](./beating-neural-nets-with-code.md)：不同仿真目标（随机落笔、一次观察、60 s 有效净圈），不是官方 motion tracking 基准。
- [部署前 Sim2Real 验证](../concepts/sim2real.md)
