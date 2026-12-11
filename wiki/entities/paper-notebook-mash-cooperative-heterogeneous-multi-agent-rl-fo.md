---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2508.10423"
summary: "MASH：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_mash-cooperative-heterogeneous-multi-agent-rl-fo.md
sources:
  - ../../sources/papers/humanoid_pnb_mash-cooperative-heterogeneous-multi-agent-rl-fo.md
related:
  - ../overview/paper-notebook-category-05-locomotion.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# MASH

**MASH: Cooperative-Heterogeneous Multi-Agent RL for Single Humanoid Robot Locomotion** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：05_Locomotion）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

MASH 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口；方法流程见下方「流程总览」，实验结论以论文为准。

## 流程总览

```mermaid
flowchart TD
    OBS["观测 = 各肢体私有观测 + 共享观测：IMU 欧拉角与角速度、时间导向 T_i(t)、agent ID"] --> LEG
    OBS --> ARM
    subgraph AG["多智能体 actor：参数共享"]
        LEG["腿策略 π_leg：左右腿共享一个网络"]
        ARM["臂策略 π_arm：左右臂共享一个网络"]
    end
    LEG -->|"期望关节位置"| PD["PD 控制器得到关节力矩"]
    ARM -->|"期望关节位置"| PD
    PD --> SIM["Isaac Gym 仿真 + 域随机化"]
    SIM -->|"共享奖励"| CRI["全局 critic：CTDE 集中式价值函数，输入全局观测"]
    CRI -->|"MAPPO 更新"| AG
    AG --> S2S["Sim-to-Sim：MuJoCo 验证"]
    S2S --> REAL["部署到实体人形机器人 BanXing"]
```

图依据：论文 §IV（MASH 框架与多智能体 actor / 全局 critic）、§IV-C Sim-to-Real、§V-A 实验设置 / Fig. 1、Fig. 2。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 05_Locomotion |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/05_Locomotion/mash-cooperative-heterogeneous-multi-agent-rl-fo` |
| arXiv | <https://arxiv.org/abs/2508.10423> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**标题里的张力就是这条目当前的全部看点：多智能体 RL 被用在「单个」人形机器人的行走上；但本页处于待深读，说不清这种拆分具体怎么做。**

- 可确认信息：分类 05_Locomotion、arXiv 2508.10423、深读状态「待撰写」；机制线索仅为「合作-异构的多智能体 RL 用于单人形 locomotion」。
- 本页无法回答的关键问题恰恰是最要紧的几个：智能体如何划分、「异构」体现在哪里、协作信号怎么设计——这些都要等深读笔记或原文。
- 因此当前正当用途只有待读与交叉检索，挂在 [paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md) 之下；量化 benchmark 与实机指标一律待补。

## 与其他工作对比

- 与 [paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [多智能体强化学习（MARL） | Multi-Agent Reinforcement Learning](../methods/marl.md)：MASH 将单个人形机器人的左右腿与左右臂划分为异构合作多智能体，采用集中训练分散执行的 MAPPO 算法协同学习控制策略。
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)：MASH 在 Isaac Gym 仿真、MuJoCo 验证及 BanXing 实体人形机器人上验证了异构多智能体控制方案在双足行走中的效果。

## 参考来源

- [humanoid_pnb_mash-cooperative-heterogeneous-multi-agent-rl-fo.md](../../sources/papers/humanoid_pnb_mash-cooperative-heterogeneous-multi-agent-rl-fo.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2508.10423>
- [arXiv PDF](https://arxiv.org/pdf/2508.10423)：已通读方法部分（实验与附录以略读为准）：摘要、§III 背景、§IV MASH 框架（含 actor/critic 网络与 Sim-to-Real）、§V-A 实验设置

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
