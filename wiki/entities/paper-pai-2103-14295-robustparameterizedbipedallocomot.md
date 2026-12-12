---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-12
arxiv: "2103.14295"
summary: "从以速度和高度等条件查询的参考步态构造训练目标；随机化动力学后学习输出完整关节位置目标，交由底层 PD 执行，不是只输出参考上叠加的残差。"
related:
  - ../methods/policy-optimization.md
  - ../methods/sim2real-transfer-workflow.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/primary_pai_2103_14295.md
  - ../../sources/papers/pai_awesome_2103_14295_robust-parameterized-bipedal-locomot.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/primary_pai_2103_14295.md
---

# Robust Parameterized Bipedal Locomotion (Cassie) · 鲁棒参数化双足步行：速度与高度命令到 Cassie 关节目标

## 一句话定义

从以速度和高度等条件查询的参考步态构造训练目标；随机化动力学后学习输出完整关节位置目标，交由底层 PD 执行，不是只输出参考上叠加的残差。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| RL | Reinforcement Learning，强化学习 |
| PD | Proportional-Derivative control，比例微分控制 |

## 为什么重要

参考步态给出可用的训练目标，但不限制部署动作只能在参考附近做残差修正。

## 流程总览

```mermaid
flowchart LR
    GL["HZD 步态库（CFROST 离线优化）<br/>5 阶 Bézier 曲线，参数 p = 前进速度 / 侧向速度 / 行走高度<br/>共 11×11×11 = 1331 个步态"] --> REF["按期望步态参数 p_d 插值<br/>得到参考步态 g^r"]
    CMD["用户指令 c = [p_d, 转向偏航速度]"] --> GOAL
    REF --> GOAL["目标 g_t：当前指令 + g^r 在 t, t+1, t+4, t+7 的参考电机位置/速度"]
    OBS["状态 s_t：t-4 到 t 的观测 q_o、q̇_o<br/>+ 过去 4 步动作"] --> PI
    GOAL --> PI["策略网络 π（PPO 训练）<br/>2×512 tanh，高斯动作，30 Hz"]
    PI --> A["动作 a_t = 10 个电机目标位置"]
    A --> LPF["低通滤波 LPF"]
    LPF --> PD["关节级 PD 控制器（2000 Hz）"]
    PD --> ENV["MuJoCo 仿真训练 / SimMechanics 高保真测试 / Cassie 真机"]
    ENV --> OBS
    DR["动力学随机化（课程式退火）<br/>质量 / 阻尼 / 摩擦 / 传感噪声 / 通信延迟"] -.-> ENV
    ENV -.-> RW["奖励：跟踪参考电机、骨盆位置/速度/旋转，<br/>并惩罚力矩与地面反力<br/>价值网络额外接收真值状态与随机化参数"]
    RW -.-> PI
```

图依据：运动训练框架、机器人控制与真机实验各节及可视材料。这是论文方法图，不是源码运行时序图。

## 评测与指标

论文在真实 Cassie 演示变速、变高度及干扰下恢复；这些是论文规定配置的验证，不是任意范围速度和高度同时可达的保证。

## 工程实践

复现时单独记录参考生成、RL 策略与 PD 的更新频率、限位和观测坐标。对命令区间边缘分桶测失败和跌倒，而不是只汇总平均。

## 局限与复现状态

论文列出的 cassie-mujoco-sim 是基础模拟环境；没有把它冒作论文的训练栈或真实控制发布包。

## 与其他工作对比

不同于为一个速度指令分别训练控制器，条件策略把步态参数纳入训练与评测。

## 结论

实际速度、地形和姿态范围仍由论文的硬件与评测覆盖决定。

## 关联页面

- [Policy Optimization](../methods/policy-optimization.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Locomotion](../tasks/locomotion.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/2103.14295v1)
- [原文核对记录](../../sources/papers/primary_pai_2103_14295.md)
- [pai_awesome_2103_14295_robust-parameterized-bipedal-locomot.md](../../sources/papers/pai_awesome_2103_14295_robust-parameterized-bipedal-locomot.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/2103.14295v1)
- [Policy Optimization](../methods/policy-optimization.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
