---
type: entity
tags: [quadruped, anymal, reinforcement-learning, isaac-gym, legged-gym, sim2real, eth]
status: complete
summary: "ANYmal：单机 GPU 上千并行环境与课程式地形，在分钟级训练出行走策略；开源 legged_gym，成为 RL+PD 配置与消融的教科书入口。"
updated: 2027-01-02
arxiv: "2109.11978"
related:
  - ../entities/legged-gym.md
  - ../entities/anymal.md
  - ../queries/legged-humanoid-rl-pd-gain-setting.md
  - ../tasks/locomotion.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
sources:
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/papers/rl_pd_action_interface_locomotion.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
original: ../../sources/papers/rl_pd_action_interface_locomotion.md
authors:
  - "Nikita Rudin"
  - "David Hoeller"
  - "Philipp Reist"
  - "Marco Hutter"
---

# Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning

**一句话定义**：用 **Isaac Gym 大规模并行** 与 **游戏式课程地形**，在 **数分钟（平地）/ 约二十分钟（粗糙地形）** 内为 ANYmal 训出可迁移策略，并开源 **legged_gym** 作为可复现工程栈。

> 署名核对（2027-01-02）：[arXiv:2109.11978v3 作者元数据](https://arxiv.org/abs/2109.11978v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning**：ANYmal：单机 GPU 上千并行环境与课程式地形，在分钟级训练出行走策略；开源 legged_gym，成为 RL+PD 配置与消融的教科书入口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| ANYmal | ANYbotics Quadruped | ANYbotics 的四足机器人研究平台 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| legged_gym | Legged Gym | 足式机器人 RL 训练的常用开源框架 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| PD | Proportional–Derivative | 关节位置/阻抗底层控制，策略输出常为其 setpoint |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |
| Kp | Proportional Gain | PD 控制的位置误差增益，影响刚度与响应 |
| Kd | Derivative Gain | PD 控制的速度误差增益，抑制振荡 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |

## 为什么重要

- 把 **「并行度 × 课程 × 网络结构」** 对样本效率的影响拆给读者看，是后续大量 **legged_gym 系论文与仓库** 的共同起点。
- 与 **Kp/Kd** 直接相关：`legged_gym` 中 `control.stiffness` / `control.damping` 与 `decimation` 的默认组合，应与此文 **同一假设族** 对照阅读。

## 核心机制（提炼）

- **Massively parallel**：单工作站 GPU 上并行数千环境，极大缩短 wall-clock。
- **Curriculum**：按表现升降地形难度，稳定早期探索。

```mermaid
flowchart TB
  N["N 个并行环境"]
  C["课程调度器"]
  P["PPO 更新"]
  N --> P
  C --> N
  P -->|周期性地| N
  cfg["配置 stiffness damping<br/>decimation torque limit"]
  cfg -.-> N
```

## 与 Kp / Kd 设置的关系

- 扫增益与消融时，固定 **随机种子、地形课程阶段、decimation**，只改 `stiffness`/`damping` 分组，才能对齐论文 **ablation 精神**。
- **易混文献号**：本文 arXiv 为 **[2109.11978](https://arxiv.org/abs/2109.11978)**；**2212.03238** 对应的是 [Walk These Ways](./paper-walk-these-ways-quadruped-mob.md)。

## 实验与评测

- 量化指标、消融与 sim2real / 实机结果见 **原文 PDF** 与 [参考来源](#参考来源)；本页正文侧重方法结构与知识库交叉引用。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 结论

**这篇的真正遗产不是「分钟级学会走路」这个数字，而是把并行度 × 课程 × 网络结构对样本效率的影响拆开给读者看，并以 legged_gym 固化成可复现工程栈——后续大量足式 RL 工作的共同起点。**

- 起作用的两件事很朴素：单工作站 GPU 上并行数千环境压缩 wall-clock，课程按表现升降地形难度稳住早期探索，于是平地数分钟、粗糙地形约二十分钟。
- 使用边界在配置耦合上：`legged_gym` 的 `control.stiffness` / `control.damping` / `decimation` 默认组合与本文属同一假设族，扫增益或做消融时必须固定随机种子、地形课程阶段与 decimation，只改增益分组，才对得上原文 ablation 精神。
- 本页是清单索引：量化指标、消融与 sim2real / 实机结果以原文 PDF 与参考来源为准；引用时注意本文 arXiv 是 **2109.11978**，**2212.03238** 属于 [Walk These Ways](./paper-walk-these-ways-quadruped-mob.md)。

## 与其他工作对比

- 正文已给出与相邻路线 / baseline 的 **定性对照**；定量表格与 ablation 见原文（[参考来源](#参考来源)）。

## 参考来源

- [RL+PD 动作接口与增益设计论文索引](../../sources/papers/rl_pd_action_interface_locomotion.md)
- Rudin et al., *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning*, [arXiv:2109.11978](https://arxiv.org/abs/2109.11978)

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [legged_gym](./legged-gym.md)
- [ANYmal](./anymal.md)
- [Legged / Humanoid RL 中 Kp/Kd 设置](../queries/legged-humanoid-rl-pd-gain-setting.md)
- [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md)
- [PPO（Proximal Policy Optimization）](../methods/ppo.md) — 并行环境与地形课程提供样本，PPO 负责策略更新；需同时检查 rollout 长度与批大小。
- [Locomotion](../tasks/locomotion.md) — 分钟级训练的目标是足式行走，评测仍要覆盖地形、扰动及真机迁移。

## 推荐继续阅读

- [机器人论文阅读笔记：Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/05_Locomotion/Learning_to_Walk_in_Minutes/Learning_to_Walk_in_Minutes.html)
- [legged_gym 项目页](https://leggedrobotics.github.io/legged_gym/)
