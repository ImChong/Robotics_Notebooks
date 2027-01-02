---
type: entity
tags: [biped, cassie, reinforcement-learning, sim2real, pd-control, domain-randomization, berkeley]
status: complete
summary: "Cassie 双足：双历史 I/O 架构 + 任务随机化，统一多种动态技能；文中给出策略/PD 分频与 PD 增益缩放随机化等工程细节。"
updated: 2027-01-02
arxiv: "2401.16889"
related:
  - ../queries/legged-humanoid-rl-pd-gain-setting.md
  - ../queries/domain-randomization-guide.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/rl_pd_action_interface_locomotion.md
original: ../../sources/papers/rl_pd_action_interface_locomotion.md
authors:
  - "Zhongyu Li"
  - "Xue Bin Peng"
  - "Pieter Abbeel"
  - "Sergey Levine"
  - "Glen Berseth"
  - "Koushil Sreenath"
---

# Reinforcement Learning for Versatile, Dynamic, and Robust Bipedal Locomotion Control（Cassie）

**一句话定义**：在 Cassie 上，用 **长/短双历史** 的观测–动作序列输入统一表达周期与非周期运动，再配合 **任务层随机化**，在仿真中学会多技能并 **直接 sim2real** 到硬件。

> 署名核对（2027-01-02）：[arXiv:2401.16889v2 作者元数据](https://arxiv.org/abs/2401.16889v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**Reinforcement Learning for Versatile, Dynamic, and Robust Bipedal Locomotion Control**：Cassie 双足：双历史 I/O 架构 + 任务随机化，统一多种动态技能；文中给出策略/PD 分频与 PD 增益缩放随机化等工程细节。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| PD | Proportional–Derivative | 关节位置/阻抗底层控制，策略输出常为其 setpoint |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| Kp | Proportional Gain | PD 控制的位置误差增益，影响刚度与响应 |
| Kd | Derivative Gain | PD 控制的速度误差增益，抑制振荡 |
| DR | Domain Randomization | 训练时随机化仿真参数以提升跨域鲁棒迁移 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |

## 为什么重要

- 把「**策略多慢、PD 多快、增益要不要随机化**」写成可对照的 **公开工程细节**：文中报告 **策略约 33 Hz**、**关节 PD 内环约 2 kHz**；训练中对名义 PD 增益做 **约 0.7–1.3 倍缩放随机化**。
- 与仓库内 [Domain Randomization 指南](../queries/domain-randomization-guide.md) 的刚度缩放示例可 **并排阅读**：一文偏 **通用 checklist**，一文偏 **双足 Cassie 实测区间**。

## 核心机制（提炼）

- **Dual-history**：长 horizon 捕获步态周期与地形缓变；短 horizon 强化触地瞬态与快扰动响应。
- **技能统一**：行走、跑步、跳跃等共享同一策略族，通过 **命令与随机化** 切换行为先验。

```mermaid
flowchart TB
  subgraph obs["观测历史"]
    L["长历史分支"]
    S["短历史分支"]
  end
  pol["策略网络<br/>约 33 Hz"]
  tgt["关节目标<br/>q_des 或等价接口"]
  pd["PD 内环<br/>约 2 kHz"]
  L --> pol
  S --> pol
  pol --> tgt --> pd
  dr["训练期 PD 增益<br/>0.7 to 1.3 x 名义"]
  dr -.-> pd
```

## 与 Kp / Kd 设置的关系

- **分频优先**：先锁「策略一步内 PD 子步数 / 真机控制循环」，再调名义 `Kp/Kd`；否则 DR 区间会对不上真实带宽。
- **随机化是结构化假设**：0.7–1.3 是 **缩放名义表** 的窄区间实践，与「±30% 标称」类宽随机化并不矛盾，服务于 **不同保守程度** 的 sim2real。

## 实验与评测

- 量化指标、消融与 sim2real / 实机结果见 **原文 PDF** 与 [参考来源](#参考来源)；本页正文侧重方法结构与知识库交叉引用。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 结论

**这篇对工程读者的价值，在于把「策略多慢、PD 多快、增益要不要随机化」这些通常被藏起来的接口细节写成公开数字；多技能统一是这套观测–接口设计的结果，而不是另加的技巧。**

- 起作用的机制是 **双历史**：长 horizon 捕获步态周期与地形缓变，短 horizon 强化触地瞬态与快扰动响应；行走、跑步、跳跃共享同一策略族，靠命令与随机化切换行为先验。
- 可直接复用的是三个数：策略约 **33 Hz**、关节 PD 内环约 **2 kHz**、训练期名义 PD 增益做 **0.7–1.3 倍** 缩放随机化。
- 调参顺序有讲究：先锁「策略一步内的 PD 子步数 / 真机控制循环」，再调名义 `Kp/Kd`，否则 DR 区间会与真实带宽对不上。
- 0.7–1.3 应理解为 **缩放名义表** 的窄区间实践，与「±30% 标称」类宽随机化不矛盾，二者服务不同保守程度的 sim2real；与 [Domain Randomization 指南](../queries/domain-randomization-guide.md) 并排读最有效（一边通用 checklist，一边双足实测区间）。
- 本页正文侧重方法结构与知识库交叉引用；量化指标、消融与 sim2real / 实机结果以原文 PDF 为准。

## 与其他工作对比

- 正文已给出与相邻路线 / baseline 的 **定性对照**；定量表格与 ablation 见原文（[参考来源](#参考来源)）。

## 参考来源

- [RL+PD 动作接口与增益设计论文索引](../../sources/papers/rl_pd_action_interface_locomotion.md)
- *Reinforcement Learning for Versatile, Dynamic, and Robust Bipedal Locomotion Control*, [arXiv:2401.16889](https://arxiv.org/abs/2401.16889)

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [Legged / Humanoid RL 中 Kp/Kd 设置](../queries/legged-humanoid-rl-pd-gain-setting.md)
- [Domain Randomization 指南](../queries/domain-randomization-guide.md)
- [Sim2Real](../concepts/sim2real.md)
- [Cassie 迭代式 sim2real  locomotion](./paper-cassie-iterative-locomotion-sim2real.md)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 双历史观测与任务随机化属于策略训练设计，需与奖励和动作接口一起阅读。
- [Locomotion](../tasks/locomotion.md) — 行走、跑步与跳跃属于动态双足运动任务，不能只凭单一步态评价通用性。

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2401.16889.pdf)
