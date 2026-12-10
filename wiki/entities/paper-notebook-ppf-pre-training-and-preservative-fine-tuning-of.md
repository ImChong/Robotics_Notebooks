---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2504.09833"
summary: "PPF：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_ppf-pre-training-and-preservative-fine-tuning-of.md
sources:
  - ../../sources/papers/humanoid_pnb_ppf-pre-training-and-preservative-fine-tuning-of.md
related:
  - ../overview/paper-notebook-category-05-locomotion.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# PPF

**PPF: Pre-training and Preservative Fine-tuning of Humanoid Locomotion** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：05_Locomotion）。本页 **还没有深读笔记**：除分类位置与原文入口外，仅给出依据论文方法部分的「流程总览」图，方法细节与数据请直接看原文。

## 一句话定义

PPF 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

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
    MBC["模型基控制器 MBC<br/>ALIP 落脚点控制 + 被动性全身逆动力学"]
    DAG["阶段一：预训练<br/>DAgger 行为克隆，最小化 ‖a_E − μθ(s)‖²"]
    PI["可学习预训练策略 μθ<br/>（RL 阶段作为高斯策略均值）"]
    RL["阶段二：PPO 微调<br/>任务奖励 + Lipschitz 连续性惩罚"]
    MAR["MAR 权重 w(s) = w0·exp(−ż²/δ)<br/>以基座竖直速度 ż 衡量模型假设违反程度"]
    REG["正则项 w(s)‖a_E − μθ(s)‖²<br/>假设成立时保留 MBC 动作风格"]
    LOSS["L_PPF = L_PPO + 加权正则项"]
    OUT["微调后策略 π（下肢目标关节位置与速度）"]
    MBC --> DAG --> PI --> RL
    MBC -->|专家动作 a_E| REG
    MAR --> REG
    RL --> LOSS
    REG --> LOSS
    LOSS --> OUT
```

图依据：论文 §III–§V（Fig. 3、Eq. 4–9）

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 05_Locomotion |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/05_Locomotion/ppf-pre-training-and-preservative-fine-tuning-of` |
| arXiv | <https://arxiv.org/abs/2504.09833> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页的价值不在讲清 PPF 的方法，而在登记这一条：它是「待深读」待读条目，任何方法性结论目前都没有本地依据。**

- 页面已确定的只有三件事：论文归入 05_Locomotion、已进入 Paper Notebooks 的 PROGRESS.md 待深读清单、arXiv 编号 2504.09833。
- 「实验与评测」一节明确留空，因此本页不应被引用为任何量化指标、消融或实机结论的出处。
- 当前正确用法是当路由节点：上溯 [05_Locomotion 分类页](../overview/paper-notebook-category-05-locomotion.md) 与 [总索引](../overview/humanoid-paper-notebooks-index.md)，细节直接走 arXiv 原文；深读笔记完成后本页会重写。

## 与其他工作对比

- 与 [paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)：了解基于奖励的策略学习。
- [策略优化](../methods/policy-optimization.md)：了解策略训练与优化。

## 参考来源

- [humanoid_pnb_ppf-pre-training-and-preservative-fine-tuning-of.md](../../sources/papers/humanoid_pnb_ppf-pre-training-and-preservative-fine-tuning-of.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2504.09833>
- [arXiv PDF](https://arxiv.org/pdf/2504.09833)：已通读方法部分（实验与附录以略读为准）：§III 模型基控制器背景、§IV DAgger 预训练与微调、§V PPF（含 MAR 与实现细节）；§VI 实验仅略读

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
