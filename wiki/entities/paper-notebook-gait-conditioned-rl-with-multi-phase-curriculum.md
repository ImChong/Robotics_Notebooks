---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2505.20619"
summary: "Gait-Conditioned RL with Multi-Phase Curriculum for Humanoid Locomotion：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_gait-conditioned-rl-with-multi-phase-curriculum.md
sources:
  - ../../sources/papers/humanoid_pnb_gait-conditioned-rl-with-multi-phase-curriculum.md
related:
  - ../overview/paper-notebook-category-03-high-impact-selection.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Gait-Conditioned RL with Multi-Phase Curriculum for Humanoid Locomotion

**Gait-Conditioned RL with Multi-Phase Curriculum for Humanoid Locomotion** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：03_High_Impact_Selection）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Gait-Conditioned RL with Multi-Phase Curriculum for Humanoid Locomotion 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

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
flowchart TD
    CMD["速度指令 + 机器人状态"]
    GID["推断步态 ID 并 one-hot 编码：Stand / Walk / W2S / Run / R2W"]
    ACTOR["Actor：LSTM + MLP，输入本体观测 + 步态编码"]
    CRITIC["Critic：LSTM + MLP，额外输入特权信息"]
    PD["23 维关节位置偏移 → PD 控制器 → G1 仿真"]
    MASK["步态掩码：只激活当前步态相关的奖励项"]
    REW["共享奖励（任务跟踪、正则）+ 步态专属奖励"]
    CUR["三阶段课程：Walk → +Stand/W2S → +Run/R2W；指令速度逐步扩大"]
    CMD --> GID --> ACTOR
    GID --> CRITIC
    ACTOR --> PD
    PD --> REW
    GID --> MASK --> REW
    REW --> CRITIC
    REW -.->|"策略优化"| ACTOR
    CUR -.->|"控制步态模式与速度范围"| GID
```

图依据：论文 §III-B / C / D、Fig.2 / Fig.3。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 03_High_Impact_Selection |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/03_High_Impact_Selection/gait-conditioned-rl-with-multi-phase-curriculum` |
| arXiv | <https://arxiv.org/abs/2505.20619> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**Gait-Conditioned RL with Multi-Phase Curriculum for Humanoid Locomotion 目前还没读：本页只登记了它的分类位置与原文入口，给不出可直接引用的方法结论。**

- 本页能确认的只有索引层信息——arXiv 2505.20619、分类 03_High_Impact_Selection、计划中的笔记文件夹；论文的方法机制、评测口径与实机结果在本页一概未展开。
- 适用边界：适合经[分类页](../overview/paper-notebook-category-03-high-impact-selection.md)与[机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md)做检索与交叉定位，不适合作为技术选型或方法对比的依据。
- 主要风险是把待读条目误读成已消化的结论：量化 benchmark、消融与实机指标本页全部缺失，深读状态须回到 progress.json 跟踪，结论以论文原文为准。

## 与其他工作对比

- 与 [paper-notebook-category-03-high-impact-selection](../overview/paper-notebook-category-03-high-impact-selection.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，对照腿足移动任务。

## 关联页面

- 分类页：[paper-notebook-category-03-high-impact-selection](../overview/paper-notebook-category-03-high-impact-selection.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_gait-conditioned-rl-with-multi-phase-curriculum.md](../../sources/papers/humanoid_pnb_gait-conditioned-rl-with-multi-phase-curriculum.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2505.20619>
- [arXiv PDF](https://arxiv.org/pdf/2505.20619)：已通读方法部分（实验与附录以略读为准）：§III（方法：策略结构、奖励路由、课程、奖励设计）与 §IV 开头（实验结果略读）

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
