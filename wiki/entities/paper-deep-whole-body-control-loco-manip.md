---
type: entity
tags: ["paper", "loco-manipulation", "rl", "quadruped", "hmi-papers"]
status: complete
updated: 2026-12-12
arxiv: "2210.10044"
venue: "CoRL · 2022"
summary: "Deep Whole-Body Control（HMI P042）：用 Advantage Mixing 平衡移动与操作梯度，并配合在线适应估计环境变化，使统一策略在共享身体上协调两类行为。"
related:
  - ../tasks/loco-manipulation.md
  - ./paper-visual-whole-body-control-vbc.md
  - ../concepts/whole-body-control.md
  - ../methods/reinforcement-learning.md
  - ../entities/humanoid-motion-intelligence.md
code: https://github.com/MarkFzp/Deep-Whole-Body-Control
original:
  - ../../sources/papers/fu-deep-wbc-2210-10044v1.md
sources:
  - ../../sources/papers/fu-deep-wbc-2210-10044v1.md
  - ../../sources/papers/hmi_p042_deep-whole-body-control-loco-manip.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# 移动操作的深度全身控制 / Deep Whole-Body Control

## 一句话定义

同一个策略接收底座速度与末端位姿目标，同时输出 Go1 四足和 WidowX 机械臂的关节目标，训练时逐步让腿臂互相参与对方的任务。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的含义 |
| --- | --- | --- |
| EE | End Effector | 末端目标与误差 |
| PPO | Proximal Policy Optimization | 训练统一策略 |
| RMA | Rapid Motor Adaptation | 仿真到真实的适配对照 |
| MPC | Model Predictive Control | 与 IK 组合的真机抓取对照 |
| IK | Inverse Kinematics | 对照方法的逆运动学 |

## 为什么重要

固定腿臂分工使机械臂只能使用有限工作空间。统一策略可让支撑腿、机身和机械臂协同，但如果一开始就把所有回报平等分给全部动作，策略不容易学清楚谁造成了误差。

## 核心原理

- §2.1 将操作和移动各自的优势用于对应的手臂、腿部动作，交叉项的权重从 0 递增到 1；这是训练时的信用分配课程，不是部署时切换两套策略。
- §2.2 同时学习仿真特权编码器和历史适配器：前者的潜变量通过正则项靠向后者能预测的空间，后者也在线追踪该编码。部署只用机载历史适配，不读取仿真特权参数。
- 策略读本体状态、上次动作与任务指令，输出 12 个腿部、6 个手臂关节位置目标，再由 PD 换算。真机视觉抓取例的 AprilTag 和位置反馈属于上游指令接口，不是 RGB 端到端动作学习。

```mermaid
flowchart LR
    C["底座及末端指令"] --> P["统一策略"]
    O["本体历史"] --> A["在线适配潜变量"]
    A --> P
    P --> B["腿与臂位置目标"]
    B --> H["PD 与全身反馈"]
    H --> O
    R["训练时移动和操作优势"] --> P
```

## 工程实践

要检查优势混合、历史适配和视觉上游三条边界。仅更换底座指令生成器不等于重新训练控制策略；忽略命令坐标系、控制周期和历史窗口也不能复用实验结果。

### 源码运行时序图

固定作者仓库的 Isaac Gym 仿真训练路径，非真机节点时序。

```mermaid
sequenceDiagram
    participant T as train.py / widowGo1
    participant R as OnPolicyRunner
    participant E as WidowGo1 仿真环境
    participant A as PPO 与历史适配
    T->>R: 注册任务、建立环境并启动学习
    R->>A: 根据迭代选择是否使用历史编码
    A-->>R: 腿臂动作
    R->>E: 执行动作
    E-->>R: 观测、移动和操作奖励、终止状态
    R->>A: 历史编码轮更新适配器，其余轮做 PPO 更新
    R->>R: 保存检查点
```

## 实验评测与对比

- 仿真表 4：分离腿臂策略和统一策略的 EE 误差分别为 **0.92**、**0.63**；表 6 的正则化在线适配和 RMA 分别为 **0.21**、**0.26**。两张表的实验条件不同，数值不可混排。
- 真机表 7：AprilTag 抓取容易/困难组的成功率各 **0.8**，MPC+IK 对照分别 **0.3**、**0.1**；每组指标基于 10 次真机试验。作者报告标签与杯子实际位置不一致是主要失误之一。平均任务时间不是控制环延迟。

## 局限与风险

真机抓取依赖可见标签与人为设定的上游位置反馈；开环示范回放也不等于自主闭环。所测机体、物体和目标有限，不应把这套训练直接当作通用移动操作策略。

## 结论

这是统一腿臂关节控制的实例；与通过独立手臂 IK 实现精确末端控制的 VBC 比较时，应先区分训练与执行层的接口。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md) · [强化学习](../methods/reinforcement-learning.md) · [全身控制](../concepts/whole-body-control.md)
- [视觉全身控制 VBC](./paper-visual-whole-body-control-vbc.md)

## 参考来源

- [一手论文与源码归档](../../sources/papers/fu-deep-wbc-2210-10044v1.md)
- [HMI P042 策展笔记](../../sources/papers/hmi_p042_deep-whole-body-control-loco-manip.md)

## 推荐继续阅读

用 §2.1 和 §2.2 分开读训练中的动作信用分配与部署中的历史适配，再复核 §3.3 的三类真机接口。
