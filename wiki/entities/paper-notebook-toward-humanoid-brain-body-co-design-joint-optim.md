---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2510.22336"
summary: "Toward Humanoid Brain-Body Co-design：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_toward-humanoid-brain-body-co-design-joint-optim.md
sources:
  - ../../sources/papers/humanoid_pnb_toward-humanoid-brain-body-co-design-joint-optim.md
related:
  - ../overview/paper-notebook-category-12-hardware-design.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Toward Humanoid Brain-Body Co-design

**Toward Humanoid Brain-Body Co-design: Joint Optimization of Control and Morphology for Fall Recovery** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：12_Hardware_Design）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Toward Humanoid Brain-Body Co-design 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口；方法流程见下方「流程总览」，不含实验结论。

## 流程总览

```mermaid
flowchart TD
    A["公开人形机器人模型（URDF → MJCF）：N_d 个初始设计 + 随机初始倒地姿态"] --> B["收集多设计轨迹，预训练共享控制策略 pi_0（inter-design 迁移，CrossQ）"]
    B --> C["设计更新（Backward）：ES / CMA-ES / BO / RL 在设计空间搜索新形态（网格缩放、质量、关节刚度/阻尼）"]
    C --> D["用当前策略 rollout 评估每个形态"]
    D --> E["Priority Buffer：保留 Top-k 形态（i≥1 时先用最新策略重评估缓冲区中旧形态，再与新采样合并取 Top-k）"]
    E --> F["从缓冲区形态采样任务轨迹"]
    F --> G["控制策略更新（Forward）：微调 pi_i → pi_i+1（intra-design 迁移）"]
    G -->|"重复 N_i 次迭代"| C
    G --> H["输出：专用控制策略 + 每个设计的 Top-k 演化形态"]
    D -.->|"评估反馈"| C
```

图依据：论文 §IV Method（IV-A 控制策略更新、IV-B 设计更新、IV-C RoboCraft）/ Fig.2、Algorithm 1

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 12_Hardware_Design |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/12_Hardware_Design/toward-humanoid-brain-body-co-design-joint-optim` |
| arXiv | <https://arxiv.org/abs/2510.22336> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是待读条目：它确定的只是这篇 12_Hardware_Design 论文已进入阅读队列，尚不构成对「控制与形态联合优化」这一命题的任何评价。**

- 页面可确证的信息只有分类归属（12_Hardware_Design）、待深读状态与 arXiv 入口；标题层面指向面向跌倒恢复的控制—形态联合优化。
- 「实验与评测」明确留空，跌倒恢复相关的量化结论需直接查原文，不应引用本页。
- 深读笔记完成后本页应补成完整摘要并链向笔记站。

## 与其他工作对比

- 与 [paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)：了解基于奖励的策略学习。
- [策略优化](../methods/policy-optimization.md)：了解策略训练与优化。

## 参考来源

- [humanoid_pnb_toward-humanoid-brain-body-co-design-joint-optim.md](../../sources/papers/humanoid_pnb_toward-humanoid-brain-body-co-design-joint-optim.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2510.22336>
- [arXiv PDF](https://arxiv.org/pdf/2510.22336)：已通读方法部分（实验与附录以略读为准）：§III 问题表述末段、§IV Method（A–C）与 Algorithm 1、§V-A 实验设置

## 推荐继续阅读

- [机器人论文阅读笔记：Toward Humanoid Brain-Body Co-design](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/12_Hardware_Design/RoboCraft_Humanoid_Brain-Body_Co-design_for_Fall_Recovery/RoboCraft_Humanoid_Brain-Body_Co-design_for_Fall_Recovery.html)
- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
