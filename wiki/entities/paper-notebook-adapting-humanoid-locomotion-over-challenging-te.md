---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
venue: "2024.10"
summary: "Adapting Humanoid Locomotion over Challenging Terrain via Two-Phase Training：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_adapting-humanoid-locomotion-over-challenging-te.md
sources:
  - ../../sources/papers/humanoid_pnb_adapting-humanoid-locomotion-over-challenging-te.md
related:
  - ../overview/paper-notebook-category-03-high-impact-selection.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Adapting Humanoid Locomotion over Challenging Terrain via Two-Phase Training

**Adapting Humanoid Locomotion over Challenging Terrain via Two-Phase Training** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：03_High_Impact_Selection）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Adapting Humanoid Locomotion over Challenging Terrain via Two-Phase Training 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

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

Adapting Humanoid Locomotion over Challenging Terrain via Two-Phase Training：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。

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
| 分类 | 03_High_Impact_Selection |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/03_High_Impact_Selection/adapting-humanoid-locomotion-over-challenging-te` |

```mermaid
flowchart LR
  IDX["Paper Notebooks PROGRESS.md<br/>(待深读队列)"] --> CAT["03_High_Impact_Selection<br/>分类目录"]
  CAT --> ENTRY["Adapting Humanoid Locomotion<br/>(待补充方法与实验)"]
  ENTRY --> REL["关联延伸阅读<br/>腿足运动控制 · 人形运动控制"]
```

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是待深读的待读条目，价值在于登记一条并提供检索入口，而不是给出对「两阶段训练」这一做法的判断。**

- 现状：列入 Paper Notebooks 的 **PROGRESS.md 待深读** 清单，分类 03_High_Impact_Selection，深读笔记尚未撰写。
- 因此本页 **不含任何量化结论**：benchmark、消融与实机指标待笔记完成后补充。
- 检索路径为 [分类页](../overview/paper-notebook-category-03-high-impact-selection.md) 与 [总索引](../overview/humanoid-paper-notebooks-index.md)；本页未登记论文直链，需经 PROGRESS.md 回溯原文。

## 与其他工作对比

- 与 [paper-notebook-category-03-high-impact-selection](../overview/paper-notebook-category-03-high-impact-selection.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，对照腿足移动任务。
- [人形运动控制](../tasks/humanoid-locomotion.md) — 延伸阅读，对照人形行走与全身运动任务。

## 关联页面

- 分类页：[paper-notebook-category-03-high-impact-selection](../overview/paper-notebook-category-03-high-impact-selection.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_adapting-humanoid-locomotion-over-challenging-te.md](../../sources/papers/humanoid_pnb_adapting-humanoid-locomotion-over-challenging-te.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
