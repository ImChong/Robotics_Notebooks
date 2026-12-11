---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2505.19463"
venue: "2025.05"
summary: "SMAP：列入 Paper Notebooks progress 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_smap.md
sources:
  - ../../sources/papers/humanoid_pnb_smap.md
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# SMAP

**SMAP: Self-supervised Motion Adaptation for Physically Plausible Humanoid Whole-body Control** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **progress 待深读** 清单（分类：04_Loco-Manipulation_and_WBC）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

SMAP 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口；方法流程见「流程总览」（依据论文方法部分），不给实验结论。

## 流程总览

```mermaid
flowchart LR
    HM["人体动作数据（CMU MoCap）"]
    RM["人形机器人动作数据：目标条件 RL 策略在仿真中录制"]
    ADA["Humanoid-Adapter：两个 VQ-PAE 共享 codebook，学习共享相位流形"]
    ADAPTED["物理可行的人形机器人动作"]
    TEACH["教师策略（PPO，特权信息；先用适配后动作、再逐步引入重定向人体动作的课程）"]
    DIST["DAgger 蒸馏：学生策略模仿教师动作"]
    STUDENT["学生策略（sim-to-real 本体观测历史）"]
    REAL["PD 控制器 → Unitree H1 真机"]
    REWARD["解耦奖励：上身高权重（精度），下身低权重（平衡）"]
    HM --> ADA
    RM --> ADA
    ADA --> ADAPTED --> TEACH
    REWARD -.-> TEACH
    TEACH --> DIST --> STUDENT --> REAL
```

图依据：论文 §3、§4.1、§4.2（Fig.3 / Fig.4）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 04_Loco-Manipulation_and_WBC |
| 深读状态 | 待撰写（[progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)） |
| 计划文件夹 | `papers/04_Loco-Manipulation_and_WBC/SMAP__Self-supervised_Motion_Adaptation_for_Physically_Plausible_Humanoid_Whole-` |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是 SMAP 的待读条目：标题把自监督、动作适配与「物理可行的全身控制」三件事绑在一起，但本库尚未核验它们是如何被串起来的。**

- 归类为 04_Loco-Manipulation_and_WBC，说明本库把它读作全身控制侧的方法，而非纯动作生成方法。
- 深读笔记尚未撰写、「实验与评测」留空，核心信息表也未列 arXiv 行，深读状态以 progress.json 为准。
- 本页仅作待读与路由：上溯 [04_Loco-Manipulation_and_WBC 分类页](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md) 与 [总索引](../overview/humanoid-paper-notebooks-index.md)，指标与实现一律以原文为准。

## 与其他工作对比

- 与 [paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)：了解基于奖励的策略学习。
- [策略优化](../methods/policy-optimization.md)：了解策略训练与优化。

## 参考来源

- [humanoid_pnb_smap.md](../../sources/papers/humanoid_pnb_smap.md)
- [Robot Learning Paper Notebooks · progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)
- [arXiv PDF](https://arxiv.org/pdf/2505.19463)：已通读方法部分（实验与附录以略读为准）：§3 预备知识、§4（方法）、§5.1 实现细节与 §5.2 数据集（实验与附录略读）

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
