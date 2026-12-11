---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "Micro-Wheeled_leg-Robot：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_micro-wheeled-leg-robot.md
sources:
  - ../../sources/papers/humanoid_pnb_micro-wheeled-leg-robot.md
  - ../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md
related:
  - ../overview/paper-notebook-category-12-hardware-design.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ../overview/quadruped-open-source-projects-technology-map.md
---

# Micro-Wheeled_leg-Robot

**Micro-Wheeled_leg-Robot** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：12_Hardware_Design）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Micro-Wheeled_leg-Robot 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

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

Micro-Wheeled_leg-Robot：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。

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
| 分类 | 12_Hardware_Design |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/12_Hardware_Design/micro-wheeled-leg-robot` |

```mermaid
flowchart LR
  IDX["Paper Notebooks PROGRESS.md<br/>(待深读队列)"] --> CAT["12_Hardware_Design<br/>分类目录"]
  CAT --> ENTRY["Micro-Wheeled_leg-Robot<br/>(待补充结构设计与实验)"]
  ENTRY --> REL["关联延伸阅读<br/>混合运动 · 控制系统架构"]
```

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是尚未深读的待读条目：它只是让这条线不漏掉这一篇，而不是对这项硬件工作的评价。**

- 该条目已列入 Paper Notebooks 的 PROGRESS.md 待深读清单，分类为 12_Hardware_Design，可从总索引与分类页检索到。
- 深读笔记尚未撰写，本页不含结构设计、量化 benchmark 或实机指标，不应作为技术结论的依据。
- 深读笔记完成后，本页会补上笔记链接与实质要点。

## 与其他工作对比

- 与 [paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md)、[quadruped-open-source-projects-technology-map](../overview/quadruped-open-source-projects-technology-map.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [混合运动](../tasks/hybrid-locomotion.md)：了解轮腿等复合移动方式。
- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行接口。

## 参考来源

- [humanoid_pnb_micro-wheeled-leg-robot.md](../../sources/papers/humanoid_pnb_micro-wheeled-leg-robot.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- [wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01](../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md)

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
