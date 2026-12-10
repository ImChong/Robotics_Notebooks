---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2404.17070"
summary: "Deep Reinforcement Learning for Bipedal Locomotion：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_deep-reinforcement-learning-for-bipedal-locomoti.md
sources:
  - ../../sources/papers/humanoid_pnb_deep-reinforcement-learning-for-bipedal-locomoti.md
related:
  - ../overview/paper-notebook-category-05-locomotion.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Deep Reinforcement Learning for Bipedal Locomotion

**Deep Reinforcement Learning for Bipedal Locomotion: A Brief Survey** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：05_Locomotion）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Deep Reinforcement Learning for Bipedal Locomotion 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口；方法分类见上文流程总览（依据论文 Fig.2），不含对各方法的结论。

## 流程总览

```mermaid
flowchart TD
  A["DeepRL for robotic bipedal locomotion framework<br/>（Fig.2 分类）"] --> B["End-to-end（§II）"]
  A --> C["Hierarchy（§III）"]
  B --> D["Reference-free learning"]
  B --> E["Reference-based learning"]
  E --> F["Residual learning"]
  E --> G["Guided learning"]
  C --> H["Hybrid control scheme"]
  C --> I["Learned hierarchy scheme（§III-C）"]
  H --> J["Deep planning hybrid scheme（§III-A）"]
  H --> K["Learning-based feedback hybrid scheme（§III-B）"]
  A --> L["§IV Limitations and Challenges"]
  L --> M["§V Future Directions and Opportunities<br/>含 §V-C 两个统一框架概念模型"]
```

图依据：综述分类体系图，论文 Fig.2（DRL 控制方案分类）及 §I 文末的章节安排（§II 端到端、§III 层级、§IV 局限与挑战、§V 未来方向）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 05_Locomotion |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/05_Locomotion/deep-reinforcement-learning-for-bipedal-locomoti` |
| arXiv | <https://arxiv.org/abs/2404.17070> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页目前只能支撑一个结论：这是一条已进入 05_Locomotion 深读队列、但尚未产出笔记的条目，它现在的价值只是可检索，而不是内容。**

- 页面能确证的信息仅限分类（05_Locomotion）、arXiv 编号与计划文件夹路径；该综述的覆盖范围与结论未经消化（方法分类见流程总览）。
- 因此本页 **不可作为技术判断依据**：任何关于双足 RL 现状的引用都应回到论文原文，或等 PROGRESS.md 追踪的深读笔记完成。
- 定位是 **待读条目**，方便你按分类找到它；笔记完成后应补成完整摘要，并重写本节为面向内容的结论。

## 与其他工作对比

- 与 [paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，了解从示范或参考动作学习。

## 关联页面

- 分类页：[paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_deep-reinforcement-learning-for-bipedal-locomoti.md](../../sources/papers/humanoid_pnb_deep-reinforcement-learning-for-bipedal-locomoti.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2404.17070>
- [arXiv PDF](https://arxiv.org/pdf/2404.17070)：已通读 §I（含 Fig.2 与章节安排）、§II 开头与 §II-A 起始、§III 章节标题、§IV 与 §V 标题及 §V-A 开头；其余各小节细节未读

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
