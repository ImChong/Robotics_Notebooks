---
type: overview
tags: [humanoid-paper-notebooks, paper-index, overview]
status: complete
updated: 2026-12-10
summary: "Paper Notebooks 分类 10：仿真到现实（10 篇深读笔记索引）。"
original: ../../sources/papers/humanoid_pnb_diffcotune.md
sources:
  - ../../sources/papers/humanoid_pnb_diffcotune.md
related:
  - ./humanoid-paper-notebooks-index.md
---

# Paper Notebooks · Sim-to-Real

**Sim-to-Real**（`10_Sim-to-Real`）是 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 主页面的第 **10** 类。Core theory and algorithms are under 01 Foundational RL (Domain Randomization, LCP). This category will host Sim-to-Real-specific works (Real-to-Sim, ADR, Privileged Learning, etc.).

## 一句话定义

**Paper Notebooks · Sim-to-Real**：Paper Notebooks 分类 10：仿真到现实（10 篇深读笔记索引）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- **研究与工程定位：** Paper Notebooks 分类 10：仿真到现实（10 篇深读笔记索引）。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

Paper Notebooks 分类 10：仿真到现实（10 篇深读笔记索引）。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 本类论文索引

- [Bridging the Sim-to-Real Gap for Athletic Loco-Manipulation](../entities/paper-notebook-bridging-the-sim-to-real-gap-for-athletic-loco-m.md) — 待深读
- [Contrastive Representation Learning for Robust Sim-to-Real Transfer of Adaptive Humanoid Locomotion](../entities/paper-notebook-contrastive-representation-learning-for-adaptive.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/Contrastive_Representation_Learning_for_Adaptive_Humanoid_Locomotion/Contrastive_Representation_Learning_for_Adaptive_Humanoid_Locomotion.html)
- [DiffCoTune](../entities/paper-notebook-diffcotune-differentiable-co-tuning-for-cross-do.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/DiffCoTune__Differentiable_Co-Tuning_for_Cross-domain_Robot_Control/DiffCoTune__Differentiable_Co-Tuning_for_Cross-domain_Robot_Control.html)
- [HALO](../entities/paper-notebook-halo-closing-sim-to-real-gap-for-heavy-loaded-hu.md) — 待深读
- [LIFT](../entities/lift-humanoid.md) — 见 wiki 实体页
- [PolySim](../concepts/sim2real.md) — 见 wiki 实体页
- [Robot Trains Robot](../entities/paper-notebook-robot-trains-robot-automatic-real-world-policy-a.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/Robot_Trains_Robot_Automatic_Real-World_Policy_Adaptation_and_Learning/Robot_Trains_Robot_Automatic_Real-World_Policy_Adaptation_and_Learning.html)
- [SPI-Active（采样式 SysID + 主动探索）](../entities/paper-notebook-sampling-based-system-identification-with-active.md) — CoRL 2025 Oral；[深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/SPI-Active__Sampling-Based_System_Identification_with_Active_Exploration/SPI-Active__Sampling-Based_System_Identification_with_Active_Exploration.html) · [代码](https://github.com/LeCAR-Lab/SPI-Active)
- [Sim-to-Real of Humanoid Locomotion Policies via Joint Torque Space Perturbation Injection](../entities/paper-notebook-sim-to-real-of-humanoid-locomotion-policies-via.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/Sim-to-Real_Humanoid_Locomotion_via_Joint_Torque_Space_Perturbation_Injection/Sim-to-Real_Humanoid_Locomotion_via_Joint_Torque_Space_Perturbation_Injection.html)
- [Simulator Adaptation for Sim-to-Real Learning of Legged Locomotion via Proprioceptive Distribution Matching](../entities/paper-notebook-simulator-adaptation-via-proprioceptive-distribu.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/Simulator_Adaptation_via_Proprioceptive_Distribution_Matching/Simulator_Adaptation_via_Proprioceptive_Distribution_Matching.html)

## 架构与路线图

```mermaid
flowchart TD
    Root["10 Sim-to-Real (10 篇)"] --> SysID["系统辨识与仿真对齐"]
    Root --> Rep["表征学习与扰动注入"]
    Root --> Adapt["真机自适应与可微协同"]
    SysID --> SysIDN["SPI-Active (采样式 SysID) / Simulator Adaptation (分布匹配) / PolySim"]
    Rep --> RepN["对比表征学习 / 关节力矩空间扰动注入 / HALO"]
    Adapt --> AdaptN["DiffCoTune (可微协同调参) / Robot Trains Robot / LIFT / 敏捷运动操作迁移"]
```

## 评测

- **核心结论摘要：** Paper Notebooks 分类 10：仿真到现实（10 篇深读笔记索引）。
- **评测说明：** 本条目为专题/索引精编节点，详细定量消融与硬件参数请核对所列一手原文与参考来源。

## 与其他工作对比

- 与 [humanoid-paper-notebooks-index](./humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 结论

**总判：** Paper Notebooks 分类 10：仿真到现实（10 篇深读笔记索引）。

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
- 本类论文来源笔记（节选）：[SPI-Active（LeCAR-Lab）](../../sources/repos/spi-active.md)、[HALO：可微仿真闭合重载人形敏捷动作 sim2real 差距](../../sources/papers/humanoid_pnb_halo-closing-sim-to-real-gap-for-heavy-loaded-hu.md)、[DiffCoTune：跨域机器人控制的可微协同调参](../../sources/papers/humanoid_pnb_diffcotune.md)

## 推荐继续阅读

- [机器人论文阅读笔记总站](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)
