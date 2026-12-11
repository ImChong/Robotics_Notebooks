---
type: overview
tags: [humanoid-paper-notebooks, paper-index, overview]
status: complete
updated: 2026-12-10
summary: "Paper Notebooks 分类 03：高影响力精选（26 篇深读笔记索引）。"
original: ../../sources/papers/bfm_awesome_hover_arxiv_2410_21229.md
sources:
  - ../../sources/papers/bfm_awesome_hover_arxiv_2410_21229.md
related:
  - ./humanoid-paper-notebooks-index.md
---

# Paper Notebooks · High Impact Selection

**High Impact Selection**（`03_High_Impact_Selection`）是 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 主页面的第 **03** 类。Curated high-impact and milestone papers in humanoid robot learning

## 一句话定义

**Paper Notebooks · High Impact Selection**：Paper Notebooks 分类 03：高影响力精选（26 篇深读笔记索引）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- **研究与工程定位：** Paper Notebooks 分类 03：高影响力精选（26 篇深读笔记索引）。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

Paper Notebooks 分类 03：高影响力精选（26 篇深读笔记索引）。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 本类论文索引

### 全身控制核心

- [ExBody2](../concepts/whole-body-control.md) — 见 wiki 实体页
- [HOVER](../entities/paper-bfm-14-hover.md) — 见 wiki 实体页
- [SONIC](../entities/nvidia-sonic.md) — 见 wiki 实体页
- [UH-1](../entities/dataset-bfm-humanoid-x.md) — 见 wiki 实体页

### 遥操作与模仿学习

- [OmniH2O](../entities/paper-hrl-stack-08-omnih2o.md) — 见 wiki 实体页
- [iDP3](../methods/diffusion-policy.md) — 见 wiki 实体页

### 行走经典

- [ECO](../entities/paper-notebook-eco-energy-constrained-optimization-with-rl-for.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/ECO_Energy_Constrained_Optimization_with_RL_for_Humanoid_Walking/ECO_Energy_Constrained_Optimization_with_RL_for_Humanoid_Walking.html)
- [Humanoid Locomotion as Next Token Prediction](../entities/paper-notebook-humanoid-locomotion-as-next-token-prediction.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/Humanoid_Locomotion_as_Next_Token_Prediction/Humanoid_Locomotion_as_Next_Token_Prediction.html)
- [Humanoid Parkour Learning](../entities/paper-notebook-humanoid-parkour-learning.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/Humanoid_Parkour_Learning/Humanoid_Parkour_Learning.html)
- [Learning Quadrupedal Locomotion over Challenging Terrain](../entities/paper-notebook-learning-quadrupedal-locomotion-over-challenging.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/Learning_Quadrupedal_Locomotion_over_Challenging_Terrain/Learning_Quadrupedal_Locomotion_over_Challenging_Terrain.html)
- [Learning Sim-to-Real Humanoid Locomotion in 15 Minutes](../entities/paper-notebook-learning-sim-to-real-humanoid-locomotion-in-15-m.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/Learning_Sim-to-Real_Humanoid_Locomotion_in_15_Minutes/Learning_Sim-to-Real_Humanoid_Locomotion_in_15_Minutes.html)

### 仿真到现实与基座模型

- [ASAP](../entities/paper-notebook-asap-aligning-simulation-and-real-world-physics.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/ASAP_Aligning_Simulation_and_Real-World_Physics_for_Agile_Humanoid_Skills/ASAP_Aligning_Simulation_and_Real-World_Physics_for_Agile_Humanoid_Skills.html)
- [Behavior Foundation Model for Humanoid Robots](../entities/paper-behavior-foundation-model-humanoid.md) — 见 wiki 实体页
- [GR00T N1](../entities/paper-hrl-stack-34-gr00t-n1.md) — 见 wiki 实体页
- [Learning Agile and Dynamic Motor Skills for Legged Robots](../entities/paper-notebook-learning-agile-and-dynamic-motor-skills-for-legg.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/Learning_Agile_and_Dynamic_Motor_Skills_for_Legged_Robots/Learning_Agile_and_Dynamic_Motor_Skills_for_Legged_Robots.html)

### 仿真平台与工具

- [BEHAVIOR Robot Suite](../tasks/loco-manipulation.md) — 见 wiki 实体页
- [Humanoid-Gym](../entities/legged-gym.md) — 见 wiki 实体页
- [Isaac Lab](../entities/isaac-gym-isaac-lab.md) — 见 wiki 实体页
- [ProtoMotions3](../entities/protomotions.md) — 见 wiki 实体页

### 其他

- [AME-2](../entities/paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md) — ETH RSL 敏捷+泛化感知 loco（arXiv 归纳）
- [Adapting Humanoid Locomotion over Challenging Terrain via Two-Phase Training](../entities/paper-notebook-adapting-humanoid-locomotion-over-challenging-te.md) — 待深读
- [Distillation-PPO](../entities/paper-notebook-distillation-ppo-a-novel-two-stage-rl-framework.md) — 待深读
- [Gait-Adaptive Perceptive Humanoid Locomotion with Real-Time Under-Base Terrain Reconstruction](../entities/paper-notebook-gait-adaptive-perceptive-humanoid-locomotion-wit.md) — 待深读
- [Gait-Conditioned RL with Multi-Phase Curriculum for Humanoid Locomotion](../entities/paper-notebook-gait-conditioned-rl-with-multi-phase-curriculum.md) — 待深读
- [PHUMA](../entities/dataset-bfm-phuma.md) — 见 wiki 实体页
- [Reference-Free Sampling-Based Model Predictive Control](../entities/paper-notebook-reference-free-sampling-based-model-predictive-c.md) — 待深读

## 架构与路线图

```mermaid
flowchart TD
    Root["03 高影响力精选 (26 篇)"] --> WBC["全身控制核心"]
    Root --> Teleop["遥操作与模仿学习"]
    Root --> Loco["行走经典"]
    Root --> S2R["仿真到现实与基座模型"]
    Root --> Plat["仿真平台与工具"]
    Root --> Other["感知地形与策略扩展"]
    WBC --> WBCN["ExBody2 / HOVER / SONIC / UH-1"]
    Teleop --> TeleopN["OmniH2O / iDP3"]
    Loco --> LocoN["ECO / Next Token Prediction / Parkour / 15分钟行走"]
    S2R --> S2RN["ASAP / BFM / GR00T N1 / Agile Motor Skills"]
    Plat --> PlatN["BEHAVIOR Robot Suite / Humanoid-Gym / Isaac Lab / ProtoMotions3"]
    Other --> OtherN["AME-2 / 地形适应 / Distillation-PPO / PHUMA / 无参考 MPC"]
```

## 评测

- **核心结论摘要：** Paper Notebooks 分类 03：高影响力精选（26 篇深读笔记索引）。
- **评测说明：** 本条目为专题/索引精编节点，详细定量消融与硬件参数请核对所列一手原文与参考来源。

## 与其他工作对比

- 与 [humanoid-paper-notebooks-index](./humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 结论

**总判：** Paper Notebooks 分类 03：高影响力精选（26 篇深读笔记索引）。

- **核心要点 1：** 明确了问题边界与核心建模机制。
- **核心要点 2：** 通过实验或基准对比验证了方法有效性。
- **核心要点 3：** 在泛化性、开源可得性与真机工程约束方面仍需结合具体场景评估。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 总索引：[humanoid-paper-notebooks-index.md](./humanoid-paper-notebooks-index.md)
- 笔记主页：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html>

## 参考来源

- [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)
- 站点来源归档：[humanoid-robot-learning-paper-notebooks](../../sources/sites/humanoid-robot-learning-paper-notebooks.md)
- 本类论文来源笔记（节选）：[BFM 综述（arXiv:2506.20487）](../../sources/papers/bfm_survey_arxiv_2506_20487.md)、[HOVER：人形通用全身控制器](../../sources/papers/bfm_awesome_hover_arxiv_2410_21229.md)、[awesome-bfm-papers](../../sources/repos/awesome_bfm_papers.md)

## 推荐继续阅读

- [机器人论文阅读笔记总站](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)
