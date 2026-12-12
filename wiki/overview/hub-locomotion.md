---
type: overview
tags: [hub, hub-locomotion, gait, bipedal, walking, humanoid]
status: complete
updated: 2026-12-12
summary: "Locomotion 步态知识链汇总：双足/人形/四足在不同地形上的稳定移动，覆盖步态生成、ZMP/LIP、MPC 与 RL 路线及感知式越障。"
sources:
  - ../../sources/papers/inbound-next200-063-hub-locomotion.md
original: ../../sources/papers/inbound-next200-063-hub-locomotion.md
---

# Locomotion 步态（知识链汇总）

> **知识链汇总**：本页是相关概念/方法的统一入口；对应策展纵深见图谱 [路线视图](../../docs/graph.html?depth=rl-locomotion) 与 [路线页](../../roadmap/depth-rl-locomotion.md)。

## 一句话定义

**Locomotion** 研究腿式与人形机器人如何在 **平地、楼梯与复杂地形** 上稳定、高效地移动，是运动控制最基础也最难的任务之一。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco | Locomotion | 移动/行走能力 |
| ZMP | Zero Moment Point | 经典稳定性判据 |
| LIP | Linear Inverted Pendulum | 简化质心动力学模型 |
| DCM | Divergent Component of Motion | 与捕获点相关的稳定性量 |
| MPC | Model Predictive Control | 预测式步态/质心规划 |

## 为什么重要

- **人形首要能力**：不能稳定走，上层 loco-manip 无从谈起。
- **方法谱系广**：从 ZMP 经典控制到 RL 端到端，再到 MPC+WBC 混合。
- **Sim2Real 高发区**：接触与地形随机性导致迁移难度高。

## 本知识链覆盖什么

| 层次 | 典型问题 | 站内入口 |
|------|----------|----------|
| 任务 | Locomotion 总览 | [Locomotion](../tasks/locomotion.md) |
| 步态 | 相位与生成 | [Gait Generation](../concepts/gait-generation.md) |
| 模型 | LIP / ZMP / 捕获点 | [LIP-ZMP](../concepts/lip-zmp.md)、[Capture Point / DCM](../concepts/capture-point-dcm.md) |
| 规划 | 落足与地形 | [Footstep Planning](../concepts/footstep-planning.md)、[Terrain Adaptation](../concepts/terrain-adaptation.md) |
| 越障 | 楼梯/跑酷索引 | [Stair & Obstacle Locomotion](../tasks/stair-obstacle-perceptive-locomotion.md) |

## 专题文章

- [《具身智能从入门到精通 Day 2：运动控制与运动先验》独立文章节点](./humanoid-motion-intelligence-day2-locomotion-motion-priors.md)：按本体估计、感知行走、运动先验与技能调用，提供 34 篇论文的逐篇详情入口。

## 架构与路线图

```mermaid
flowchart TD
    Root["Locomotion 步态控制谱系"]
    Classic["经典动力学与规划 (LIP / ZMP / Capture Point DCM / MPC)"]
    RL["端到端 RL / 混合 MPC+WBC"]
    Plan["步态与地形适应 (Gait Generation · Footstep Planning · 楼梯/跑酷越障)"]
    Deps["支撑链路 (状态估计 · Contact Dynamics · WBC · Sim2Real)"]

    Root --> Classic
    Root --> RL
    Classic --> Plan
    RL --> Plan
    Plan --> Deps
```

## 与其他知识链的关系

- **[WBC](./hub-wbc.md)**：执行层协调全身满足行走约束。
- **[Sim2Real](./hub-sim2real.md)**：行走策略迁移是典型难题。
- **[状态估计](./hub-state-estimation.md)**：感知式 locomotion 依赖里程计/地形估计。

## 核心原理

Rudin 等 §4.1 在约 4,000 台前观察到训练时间近线性下降，选 4,096 并行、批量约 98,304；再加环境会把每个环境的时间片段缩短，可能伤害训练。

## 工程实践

用这个原文复查并行训练分支，再沿本页落足规划和状态估计链接补齐物理控制前提；记录策略更新和控制周期，不只报 GPU 吞吐。

## 局限与风险

某四足训练设置的速度不代表人形真机部署的收敛时长或安全能力；经典步行路线属于本页并列索引。

## 一手资料复核

Rudin 等 §4.1 在约 4,000 台前观察到训练时间近线性下降，选 4,096 并行、批量约 98,304；再加环境会把每个环境的时间片段缩短，可能伤害训练。

某四足训练设置的速度不代表人形真机部署的收敛时长或安全能力；经典步行路线属于本页并列索引。

## 关联页面

- [Model Predictive Control](../methods/model-predictive-control.md)
- [MPC vs RL](../comparisons/mpc-vs-rl.md)
- [Contact Dynamics](../concepts/contact-dynamics.md)

## 参考来源


- [固定一手资料与原文核对](../../sources/papers/inbound-next200-063-hub-locomotion.md)
- 本库归纳自 [Locomotion 任务页](../tasks/locomotion.md) 及相关概念/方法页
- 知识链定义：[docs/depth-filters.js](../../docs/depth-filters.js)（`locomotion` 命中规则）
- 上游原始资料（本链概念页共同的 ingest 来源）：[模型预测控制（MPC）理论与机器人应用](../../sources/papers/mpc.md)、[步态规划与平衡恢复核心论文（ZMP / Capture Point / DCM）](../../sources/papers/footstep_and_balance.md)、[腿足 / 人形 RL 的「位置目标 + 底层 PD」动作接口](../../sources/papers/rl_pd_action_interface_locomotion.md)

## 推荐继续阅读

- [一手原文](https://arxiv.org/pdf/2109.11978v3)
