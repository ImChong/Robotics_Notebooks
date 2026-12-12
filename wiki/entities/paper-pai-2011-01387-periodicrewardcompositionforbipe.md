---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-12
arxiv: "2011.01387"
summary: "用概率相位掩码调节足部接触力与摆动足速度的惩罚。为左右腿发送相位偏移和时间参数，同一个条件策略能描述不同步态，不用跟踪固定关节示范。"
related:
  - ../methods/reinforcement-learning.md
  - ../methods/sim2real-transfer-workflow.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/primary_pai_2011_01387.md
  - ../../sources/papers/pai_awesome_2011_01387_periodic-reward-composition-for-bipe.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/primary_pai_2011_01387.md
---

# Periodic Reward Composition for Bipedal Gaits · 周期奖励组合：同一个策略生成多种 Cassie 步态

## 一句话定义

用概率相位掩码调节足部接触力与摆动足速度的惩罚。为左右腿发送相位偏移和时间参数，同一个条件策略能描述不同步态，不用跟踪固定关节示范。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| PPO | Proximal Policy Optimization，近端策略优化 |
| GRF | Ground Reaction Force，地面反作用力 |

## 为什么重要

把步态定义放在足间相位和物理接触上，不必为每个目标速度重新采集参考关节轨迹。

## 流程总览

```mermaid
flowchart TD
    SPEC["步态规格<br/>每个脚的相位序列（swing / stance 等）<br/>相位起止时间 (a_i, b_i, κ)、左右脚周期偏移 θ_left, θ_right"] --> RC
    RC["周期奖励组合<br/>R(s, φ) = β + Σ c_i · I_i(φ) · q_i(s)<br/>相位系数 c_i × 相位指示 I_i（Von Mises 分布）× 相位量测 q_i（脚力 / 脚速范数）"] --> EXP["取期望奖励 E[R(s, φ)]<br/>叠加指令奖励（速度/朝向）与平滑项等辅助代价"]
    SPEC --> ST["状态编码：周期时钟 φ（含 θ 偏移）<br/>+ 各相位占比 r_j<br/>+ 骨盆姿态/角速度、关节位置/速度、速度指令"]
    ST --> POL["LSTM 策略（2 层 × 128）<br/>输出 30 维：10 个关节目标位置 + 10 组 PD 增益<br/>策略 40 Hz"]
    POL --> PD["PD 控制器（2000 Hz）"]
    PD --> SIM["cassie-mujoco-sim 仿真 + 动力学随机化<br/>（执行频率 / 质量 / 阻尼 / 摩擦 / 坡度 / 编码器噪声）"]
    SIM --> ST
    EXP --> PPO["PPO（循环版，轨迹批采样）+ mirror loss"]
    SIM --> PPO
    PPO --> POL
    PPO --> HW["sim-to-real：部署到 Cassie 真机"]
    EXP -.-> TP["多步态训练：变化相位占比，另加 transition penalties"]
```

图依据：周期奖励定义、Cassie 实验、步态相位表与讨论。这是论文方法图，不是源码运行时序图。

## 评测与指标

仿真展示多步态及相位条件切换，真实 Cassie 演示了若干所学动作；不要把所有模拟评测结论外推到不同地形或机型。

## 工程实践

先核对接触定义、足速度单位和左右相位方向；画出实测足力与步相叠图，比较同速度下的迈步周期和滑足，而不只看姿态视频。

## 局限与复现状态

论文引用的 cassie-mujoco-sim 是基础机器人模拟器，不等于论文完整训练入口；未声称已复跑。

## 与其他工作对比

不同于逐帧模仿跟踪，周期奖励按相位塑造接触和速度，不要求复制完整参考动作。

## 结论

相位提供可解释的步态先验，但不能推出不同地形或步态的泛化。

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Locomotion](../tasks/locomotion.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/2011.01387v2)
- [原文核对记录](../../sources/papers/primary_pai_2011_01387.md)
- [pai_awesome_2011_01387_periodic-reward-composition-for-bipe.md](../../sources/papers/pai_awesome_2011_01387_periodic-reward-composition-for-bipe.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/2011.01387v2)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
