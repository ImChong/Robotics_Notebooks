---
type: entity
tags: [cassie, reinforcement-learning, sim2real, reward-design, legged, berkeley]
status: complete
summary: "Cassie 行走：记录 reward / observation / action 接口多轮迭代的 sim2real 设计史，含 DASS 等跨迭代经验复用。"
updated: 2026-12-10
arxiv: "1903.09537"
venue: "CORL 2019"
related:
  - ../queries/legged-humanoid-rl-pd-gain-setting.md
  - ../entities/paper-cassie-feedback-control-drl.md
  - ../entities/paper-cassie-biped-versatile-locomotion-rl.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rl_pd_action_interface_locomotion.md
original: ../../sources/papers/rl_pd_action_interface_locomotion.md
---

# Learning Locomotion Skills for Cassie: Iterative Design and Sim-to-Real

**一句话定义**：把 Cassie 行走 RL 从「一次性写 reward」还原成 **多轮迭代**：反复调整 **奖励、观测与动作语义**，并用 **DASS 等机制** 在奖励重写时复用旧策略数据，最终无动力学随机化也完成迁移。

## 一句话定义

**Learning Locomotion Skills for Cassie: Iterative Design and Sim-to-Real**：Cassie 行走：记录 reward / observation / action 接口多轮迭代的 sim2real 设计史，含 DASS 等跨迭代经验复用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Kp | Proportional Gain | PD 控制的位置误差增益，影响刚度与响应 |
| Kd | Derivative Gain | PD 控制的速度误差增益，抑制振荡 |
| PD | Proportional–Derivative | 关节位置/阻抗底层控制，策略输出常为其 setpoint |

## 为什么重要

- 对工程读者的价值 **高于** 许多只展示最终效果的论文：它明确写出 **接口与 reward 共同演化** 才是 sim2real 主战场。
- 与 **Kp/Kd** 的关系是间接但关键：当你改 `q_des` 缩放、默认姿态或接触奖励时，**同一组 PD 增益** 会呈现完全不同的有效动力学；不调表而只调 reward 往往白忙。

## 核心机制（提炼）

- **迭代闭环**：诊断失败模式 → 改观测/动作/奖励 → 再训练 → 再上机。
- **DASS（Deterministic Action Stochastic State tuples）**：在策略随机性下抽取确定性片段，支持 **跨版本奖励** 的迁移学习（细节以原文为准）。

```mermaid
flowchart TB
  R1["奖励 v1"]
  T1["训练策略 v1"]
  X1["上机评估"]
  R1 --> T1 --> X1
  X1 -->|失败归因| D["诊断 gap"]
  D --> R2["奖励 v2"]
  R2 --> T2["训练策略 v2<br/>可复用 DASS"]
  T1 -.-> T2
  T2 --> X2["再上机"]
```

## 与 Kp / Kd 设置的关系

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 观测、动作与奖励随部署诊断迭代，跨版本经验复用需要记录接口与奖励变化。
- [Locomotion](../tasks/locomotion.md) — 每次 sim2real 修改都应回到行走、接触和扰动恢复验证，单次仿真回报不能代表整轮设计成功。

- 若出现「仿真走得漂亮、真机抖/摔」，先检查 **动作接口是否与 PD 表同一版本文档化**，再进入增益扫描；本文是这一纪律的 **案例教材**。

## 实验与评测

- 量化指标、消融与 sim2real / 实机结果见 **原文 PDF** 与 [参考来源](#参考来源)；本页正文侧重方法结构与知识库交叉引用。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 结论

**这篇论文真正的研究对象不是某个策略，而是 sim2real 的开发流程本身：它把「写好 reward」还原成奖励、观测与动作语义的多轮共同演化。**

- 起作用的机制是**迭代闭环 + 数据复用**：诊断失败模式 → 改观测/动作/奖励 → 再训练 → 再上机；**DASS** 在策略随机性下抽取确定性片段，使奖励重写后旧策略数据仍可迁移。
- 结果的分量在于**无动力学随机化也完成了迁移**——说明接口与奖励的共同设计能顶掉一部分域随机化的活。
- 最可迁移的工程教训：改 `q_des` 缩放、默认姿态或接触奖励会改变**同一组 Kp/Kd 的有效动力学**；出现「仿真漂亮、真机抖/摔」时先核对动作接口与 PD 表是否同版本文档化，再进增益扫描。
- 边界：本页正文侧重方法结构与交叉引用，量化指标、消融与实机结果需回到原文 PDF。

## 与其他工作对比

- 与同期 **baseline、PD 内环、纯模仿或纯 RL** 等路线的差异见原文实验章节；知识库内相关概念页见 **关联页面**。

## 参考来源

- [RL+PD 动作接口与增益设计论文索引](../../sources/papers/rl_pd_action_interface_locomotion.md)
- Xie et al., *Learning Locomotion Skills for Cassie: Iterative Design and Sim-to-Real*, [arXiv:1903.09537](https://arxiv.org/abs/1903.09537)

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [Legged / Humanoid RL 中 Kp/Kd 设置](../queries/legged-humanoid-rl-pd-gain-setting.md)
- [Cassie 反馈控制 DRL](./paper-cassie-feedback-control-drl.md)
- [Cassie 双足多技能 RL](./paper-cassie-biped-versatile-locomotion-rl.md)
- [Sim2Real](../concepts/sim2real.md)

## 推荐继续阅读

- [PMLR CoRL 2019 页](http://proceedings.mlr.press/v100/xie20a.html)
