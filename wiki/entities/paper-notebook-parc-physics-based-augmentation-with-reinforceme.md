---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
venue: "2025 SIGGRAPH"
summary: "PARC：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_parc-physics-based-augmentation-with-reinforceme.md
sources:
  - ../../sources/papers/humanoid_pnb_parc-physics-based-augmentation-with-reinforceme.md
  - ../../sources/courses/jason_peng_synthetic_motion_humanoid_youtube.md
  - ../../sources/blogs/wechat_human_five_jason_peng_flexible_motion_skills.md
related:
  - ../overview/paper-notebook-category-13-physics-based-animation.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ../overview/jason-peng-flexible-motion-skill-learning.md
  - ../entities/paper-gentrack.md
---

# PARC

**[PARC: Physics-based Augmentation with Reinforcement Learning for Character Controllers](https://michaelx.io/parc/index.html)** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：13_Physics-Based_Animation）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

[human five 对 Jason Peng 分享的归纳](../../sources/blogs/wechat_human_five_jason_peng_flexible_motion_skills.md) 与 [NUS 研讨会讲者视频](../../sources/courses/jason_peng_synthetic_motion_humanoid_youtube.md) 均概括其核心为 **生成器—跟踪器迭代数据增强**：14 分钟初始移动数据经多轮仿真反馈扩至 900+ 分钟，并涌现原数据集中不存在的攀爬策略；机制总览见 [灵活运动技能学习技术地图](../overview/jason-peng-flexible-motion-skill-learning.md)。

## 一句话定义

PARC 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口，不给方法结论。

## 核心机制

PARC：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 13_Physics-Based_Animation |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/13_Physics-Based_Animation/parc-physics-based-augmentation-with-reinforceme` |

```mermaid
flowchart LR
  INIT["14 分钟初始移动数据<br/>(待深读条目)"] --> GEN["生成器产生新运动片段"]
  GEN --> TRK["物理仿真跟踪器反馈筛选"]
  TRK -->|"迭代数据增强"| GEN
  TRK --> DATA["扩增至 900+ 分钟物理可行数据<br/>(涌现攀爬等新技能)"]
```

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**PARC 的关键不是某个新网络，而是「生成器—跟踪器」互相喂数据的迭代闭环：让极少量初始运动数据在物理仿真反馈中自我扩张，直到长出原数据集里没有的技能。**

- 真正起作用的机制是 **迭代数据增强**：14 分钟初始移动数据经多轮仿真反馈扩至 900+ 分钟，并涌现原数据集中不存在的攀爬策略。
- 定位在物理动画（13_Physics-Based_Animation）：它回答的是「运动数据从哪来」，而不是直接交付一个可上真机的控制器。
- 本页仍是 **待读条目**：深读笔记未撰写，量化 benchmark、消融与实机指标暂缺，引用数字请回到讲者视频与 human five 归纳的原文核对。
- 机制总览可对照 [灵活运动技能学习技术地图](../overview/jason-peng-flexible-motion-skill-learning.md)。
- 人形 robot-native、语言条件、测零样本 tracker 覆盖的对照：[GenTrack](./paper-gentrack.md)。

## 与其他工作对比

- 与 [paper-notebook-category-13-physics-based-animation](../overview/paper-notebook-category-13-physics-based-animation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md)、[jason-peng-flexible-motion-skill-learning](../overview/jason-peng-flexible-motion-skill-learning.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-13-physics-based-animation](../overview/paper-notebook-category-13-physics-based-animation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- 人形后训练对照：[GenTrack](./paper-gentrack.md)

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)：了解基于奖励的策略学习。
- [策略优化](../methods/policy-optimization.md)：了解策略训练与优化。

## 参考来源

- [humanoid_pnb_parc-physics-based-augmentation-with-reinforceme.md](../../sources/papers/humanoid_pnb_parc-physics-based-augmentation-with-reinforceme.md)
- [jason_peng_synthetic_motion_humanoid_youtube.md](../../sources/courses/jason_peng_synthetic_motion_humanoid_youtube.md) — Peng 讲者原声演示 PARC 数字与 G1 案例（<https://www.youtube.com/watch?v=2looxieN53o>）
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- [wechat_human_five_jason_peng_flexible_motion_skills](../../sources/blogs/wechat_human_five_jason_peng_flexible_motion_skills.md)

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
