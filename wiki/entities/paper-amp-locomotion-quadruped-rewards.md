---
type: entity
tags: ["paper", "amp", "quadruped", "locomotion", "imitation", "hmi-papers"]
status: complete
updated: 2026-12-12
arxiv: "2203.15103"
venue: "ICRA · 2022"
summary: "AMP Locomotion（HMI P023）：在四足上证明：保留速度任务奖励、用短段犬类动作 AMP 即可替代大量手工步态塑形项，并部署到 Unitree A1。"
related:
  - ./paper-amp-survey-01-amp.md
  - ../methods/amp-reward.md
  - ../methods/ase.md
  - ../tasks/locomotion.md
  - ../overview/humanoid-amp-motion-prior-survey.md
code: https://github.com/escontra/AMP_for_hardware
original:
  - ../../sources/papers/escontrela-amp-quadruped-2203-15103v1.md
sources:
  - ../../sources/papers/escontrela-amp-quadruped-2203-15103v1.md
  - ../../sources/papers/hmi_p023_amp-locomotion-quadruped-rewards.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# 四足运动的对抗式运动先验 / Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions

## 一句话定义

保留四足速度跟踪任务，用重定向后的德牧动作转移训练判别器，将学到的风格奖励作为 A1 策略训练的塑形信号。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的含义 |
| --- | --- | --- |
| AMP | Adversarial Motion Priors | 通过判别参考与策略转移得到运动风格 |
| PPO | Proximal Policy Optimization | 用合成奖励更新策略 |
| COT | Cost of Transport | 无量纲机械运输成本，按体重与速度归一 |
| PD | Proportional–Derivative | 把策略关节目标变成力矩的下层控制 |

## 为什么重要

只追踪速度可让仿真策略通过快速抖腿和高冲量接触走出正确速度，但运动未必能部署。AMP 保留任务目标，将「如何走」从多项手工奖惩改为参考转移分布约束；它并不要求每一步跟踪某条指定参考轨迹。

## 核心原理

1. §III-C：约 4.5 秒德牧动作包含侧对步、小跑、慢跑式步态和原地转向；用逆运动学重定向到 A1，正运动学和差分补出末端位置及速度信息。
2. §III-B：判别器区分连续参考状态对与策略状态对，目标使用最小二乘和专家样本上的梯度惩罚。PPO 消费速度任务奖励与有下界截断的风格奖惩，判别器只在训练中使用。
3. §III-D/F：论文策略以 30 Hz 产生目标关节角，后接 PD；论文训练使用 Isaac Gym 的 5,280 个并行环境，并随机化摩擦、质量、增益和速度扰动。短参考时长不是策略训练时长，作者报告约 40 亿仿真步、单 V100 约 16 小时。

```mermaid
flowchart LR
    D["犬类参考动作"] --> R["重定向到 Unitree A1"]
    R --> X["参考状态转移"]
    E["仿真策略执行"] --> Y["策略状态转移"]
    X --> A["AMP 判别器"]
    Y --> A
    A --> S["风格奖励"]
    Y --> T["速度任务奖励"]
    S --> U["PPO 更新策略"]
    T --> U
    U --> E
```

## 工程实践

对照实验应固定速度命令和域随机化，把速度误差、步态与运输成本分别记录。机械 COT 使用正向机械功率而非电池侧耗电，不宜直接解释为续航提升。

### 源码运行时序图

[官方代码固定提交](https://github.com/escontra/AMP_for_hardware/tree/bfb0dbdcf32bdf83a916790bddf193fffc7e79b8)；只有静态调用链核对。公开配置与论文实验参数并非必然一一对应。

```mermaid
sequenceDiagram
    participant T as train.py / a1_amp
    participant R as AMPOnPolicyRunner
    participant E as Isaac Gym LeggedRobot
    participant A as AMPPPO / AMPDiscriminator
    T->>R: 注册配置、构造环境和 runner
    R->>E: 执行动作并读取转移、奖励和终止状态
    R->>A: 替换终止转移的后状态，计算混合奖励
    R->>A: 存储样本，计算回报与更新
    A->>A: 合并策略样本与参考加载器样本，优化 PPO 与判别器
    R-->>T: 迭代保存检查点
```

## 实验评测与对比

- §IV-A 表 II：0.8 m/s 指令时，AMP 实测速均值 0.77 m/s、机械 COT 0.93；13 项手工对照分别为 0.88 m/s 和 1.37，只有任务奖励为 0.82 m/s 和 8.00。低 COT 不等于每档速度误差都最低。
- 真机图 2 示范指令从 1 切到 2 m/s 时，策略由侧对步切换到含腾空的 canter。只有任务奖励的策略动作抖动过强，作者没有将该对照部署到真机。

## 局限与风险

参考数据覆盖有限；对抗式风格不是稳定性或接触安全保证。保留任务奖励、域随机化和实际硬件接口验证，不能把四足结果直接等同于人形或其他平台结果。

## 结论

在该 A1 速度跟踪设置中，学习的风格奖励能替代大量手工风格塑形，同时仍允许偏离示范命令；验证对象是特定训练、对照和硬件设置，并非任意奖励可省。

## 关联页面

- [AMP 奖励](../methods/amp-reward.md) · [ASE](../methods/ase.md) · [移动任务](../tasks/locomotion.md)
- [原始通用 AMP 论文](./paper-amp-survey-01-amp.md) · [运动先验技术图](../overview/humanoid-amp-motion-prior-survey.md)

## 参考来源

- [本文全文与官方代码核对](../../sources/papers/escontrela-amp-quadruped-2203-15103v1.md)
- [HMI P023 策展笔记](../../sources/papers/hmi_p023_amp-locomotion-quadruped-rewards.md)

## 推荐继续阅读

先从式 (2)–(4) 区分任务、风格和判别器损失，再看表 II 与实机图 2 的不同对照条件。
