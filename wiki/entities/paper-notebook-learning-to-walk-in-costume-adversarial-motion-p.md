---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2509.05581"
summary: "Learning to Walk in Costume：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_learning-to-walk-in-costume-adversarial-motion-p.md
sources:
  - ../../sources/papers/humanoid_pnb_learning-to-walk-in-costume-adversarial-motion-p.md
related:
  - ../overview/paper-notebook-category-05-locomotion.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Learning to Walk in Costume

**Learning to Walk in Costume: Adversarial Motion Priors for Aesthetically Constrained Humanoids** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：05_Locomotion）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Learning to Walk in Costume 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口，不给方法结论。

## 流程总览

```mermaid
flowchart TD
    MOCAP["CMU Mocap 人类动作"] --> RT["Blender + Rokoko 插件重定向到 Cosmo 动画 rig"]
    WBC["Cosmo 上 HQP 逆动力学全身控制器的实验动作数据（含连续速度指令）"] --> REF
    RT --> REF["参考动作集 M"]
    REF --> DISC["AMP 判别器 D_φ：区分参考动作与策略状态"]
    OBS["观测 s：本体感觉 + 指令 c_cmd（base 速度由不变 EKF 估计）"] --> POL["策略 π_θ（Isaac Gym 大规模并行训练）"]
    POL -->|目标关节位置| ENVSIM["仿真环境（域随机化 + 外部推力）"]
    ENVSIM --> POL
    ENVSIM --> DISC
    DISC -->|风格奖励 r_AMP| RW["总奖励 = 风格奖励 + 任务 / 运动质量 / 安全奖励"]
    RW --> POL
    POL --> S2S["Isaac Sim sim-to-sim 验证"]
    S2S --> HW["真机：PD 控制 τ = Kp(q_target − q) + Kd(q̇_target − q̇)"]
```

图依据：论文 §III-A、§III-B、§III-D、§III-E / Fig. 3、Fig. 5、式 (1)–(2)。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 05_Locomotion |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/05_Locomotion/learning-to-walk-in-costume-adversarial-motion-p` |
| arXiv | <https://arxiv.org/abs/2509.05581> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**这条目指向一个少见的问题设定——人形穿着戏服行走，把「美学约束」写成硬约束而不是装饰；但本页仍是待读，方法效果无从判断。**

- 可确认信息：分类 05_Locomotion、arXiv 2509.05581、深读状态「待撰写」；副标题给出的机制线索是用对抗式运动先验（Adversarial Motion Priors）应对受美学约束的人形。
- 值得记的是问题定位而非结果：外观/造型约束被显式写进标题，说明它在本工作中属于设计目标的一部分，而不是事后补的评价维度。
- 边界：本页「实验与评测」已声明量化与实机指标待笔记补充，任何关于稳定性、步态自然度或真机表现的判断都不能引用本页。

## 与其他工作对比

- 与 [paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [逆动力学控制](../methods/inverse-dynamics-control.md) — 延伸阅读，了解动力学与力矩计算。
- [对抗运动先验](../methods/amp-reward.md) — 延伸阅读，了解运动先验奖励。

## 关联页面

- 分类页：[paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_learning-to-walk-in-costume-adversarial-motion-p.md](../../sources/papers/humanoid_pnb_learning-to-walk-in-costume-adversarial-motion-p.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2509.05581>
- [arXiv PDF](https://arxiv.org/pdf/2509.05581)：已通读方法部分（实验与附录以略读为准）：§III Methods（A–E）

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
