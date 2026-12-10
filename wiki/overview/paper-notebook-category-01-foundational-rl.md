---
type: overview
tags: [humanoid-paper-notebooks, paper-index, overview]
status: complete
updated: 2026-12-10
related:
  - ./humanoid-paper-notebooks-index.md
original:
  - ../../sources/sites/humanoid-robot-learning-paper-notebooks.md
summary: "Paper Notebooks 分类 01：基础强化学习（15 篇深读笔记索引）。"
---

# Paper Notebooks · Foundational RL

**Foundational RL**（`01_Foundational_RL`）是 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 主页面的第 **01** 类。Foundational RL theory and classic algorithms — essential prerequisites for understanding subsequent research

## 一句话定义

本页索引 `Robot Learning Paper Notebooks` 中 `01_Foundational_RL` 的 15 篇前置经典与角色物理运动先验深读笔记，串联算法基础、运动先验与 Sim2Real 平滑三大分支。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要与本类论文索引

- [ADD](../methods/add.md) — 见 wiki 实体页
- [AMP](../entities/paper-amp-survey-01-amp.md) — 见 wiki 实体页
- [ASE](../methods/ase.md) — 见 wiki 实体页
- [Advantage Weighted Regression](../methods/awr.md) — 见 wiki 实体页
- [BeyondMimic](../methods/beyondmimic.md) — 见 wiki 实体页
- [CALM](../entities/paper-bfm-19-calm.md) — 见 wiki 实体页
- [DeepMimic](../methods/deepmimic.md) — 见 wiki 实体页
- [Diffusion Policy](../entities/oculust-quest-teleop.md) — 见 wiki 实体页
- [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](../entities/paper-notebook-domain-randomization-for-transferring-deep-neura.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/Domain_Randomization_for_Transferring_Deep_Neural_Networks_from_Simulation_to_the_Real_World/Domain_Randomization_for_Transferring_Deep_Neural_Networks_from_Simulation_to_the_Real_World.html)
- [Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies](../entities/paper-notebook-lcp-sim-to-real-action-smoothing.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/LCP_Sim-to-Real_Action_Smoothing/LCP_Sim-to-Real_Action_Smoothing.html)
- [MimicKit](../entities/mimickit.md) — 见 wiki 实体页
- [PHC](../entities/phc.md) — 见 wiki 实体页
- [PULSE](../entities/zhengyi-luo.md) — 见 wiki 实体页
- [Proximal Policy Optimization Algorithms](../methods/reinforcement-learning.md) — 见 wiki 实体页
- [Understanding Domain Randomization for Sim-to-real Transfer](../entities/paper-notebook-domain-randomization-understanding-sim-to-real-t.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/Domain_Randomization_Understanding_Sim-to-Real_Transfer/Domain_Randomization_Understanding_Sim-to-Real_Transfer.html)

## 核心原理与架构路线图

```mermaid
flowchart LR
    PRE["Foundational RL 前置基础 (15 篇深读索引)"]
    ALG["基础 RL 与模仿策略 (PPO / AWR / DeepMimic / Diffusion Policy)"]
    PRIOR["物理角色运动先验与隐空间 (AMP / ASE / CALM / PHC / PULSE / ADD / MimicKit / BeyondMimic)"]
    SIM["Sim2Real 与动作平滑工程 (Domain Randomization / Understanding DR / LCP Action Smoothing)"]
    NEXT["支撑后续人形控制与机器人学习研究"]

    PRE --> ALG
    PRE --> PRIOR
    PRE --> SIM
    ALG --> NEXT
    PRIOR --> NEXT
    SIM --> NEXT
```

## 工程实践与局限与风险

- **阅读顺序：** 先补齐 PPO / AWR 与 DeepMimic / AMP 等先验原语，再衔接 LCP 动作平滑与域随机化，便于后续精读人形控制论文时分清先验来源与正则边界。
- **局限：** 本页仅做跨主题目录导航；各篇核心公式与完整消融实验均保留在对应 `wiki/entities/` 节点与外部深读笔记站点，不在此重复展开。

## 关联页面与与其他页面的关系

- 总索引：[humanoid-paper-notebooks-index.md](./humanoid-paper-notebooks-index.md)
- 笔记主页：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html>

## 参考来源

- [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)
- 站点来源归档：[humanoid-robot-learning-paper-notebooks](../../sources/sites/humanoid-robot-learning-paper-notebooks.md)
- 本类论文来源笔记（节选）：[CALM：可指挥虚拟角色的条件对抗隐变量模型](../../sources/papers/bfm_awesome_calm_siggraph_2024.md)、[人形 AMP 运动先验 19 篇综述](../../sources/raw/wechat_humanoid_amp_19_survey_2026-05-26.md)、[Jason Peng：更灵活的运动技能学习](../../sources/blogs/wechat_human_five_jason_peng_flexible_motion_skills.md)

## 推荐继续阅读

- [机器人论文阅读笔记总站](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)
