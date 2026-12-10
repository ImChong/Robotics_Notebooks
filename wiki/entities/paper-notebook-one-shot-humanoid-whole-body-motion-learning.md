---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2510.25241"
venue: "2025.10"
summary: "One-shot Humanoid Whole-body Motion Learning：列入 Paper Notebooks progress 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_one-shot-humanoid-whole-body-motion-learning.md
sources:
  - ../../sources/papers/humanoid_pnb_one-shot-humanoid-whole-body-motion-learning.md
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# One-shot Humanoid Whole-body Motion Learning

**One-shot Humanoid Whole-body Motion Learning** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **progress 待深读** 清单（分类：04_Loco-Manipulation_and_WBC）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

One-shot Humanoid Whole-body Motion Learning 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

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
    A["多段行走片段（135 条 Walk）"] --> B["行走先验：Base Model（目标动作前先在行走动作上训练）"]
    A --> C["OPOT：Order-Preserving Optimal Transport（Sinkhorn）计算与单条非行走目标片段的序列距离，得到软传输计划"]
    T["单条非行走目标片段（如 Dance / Jump）"] --> C
    C --> D["选距离最小的 Q=10 条行走动作"]
    C --> E["软传输计划 → 硬分配（Hungarian 算法，每个目标帧匹配唯一行走帧，行走帧可复用）"]
    D --> E
    E --> F["在 R3 x SO(3)^J 乘积流形上沿测地线插值（线性 + SLERP），每对生成 6 条中间动作"]
    F --> G["碰撞消除优化：球/胶囊能量 + 乘积流形 Riemannian 梯度下降"]
    G --> H["重定向到人形机器人（Unitree H1）"]
    T --> H
    H --> I["PPO 目标条件 RL 在 Isaac Gym 训练：上身跟踪参考，腿部跟随 root 指令保持平衡"]
    B --> J["用生成动作微调 Base Model（Geo. FT Base Model）"]
    I --> J
```

图依据：论文 §3 Methods（3.1–3.5）/ Fig.2、Algorithm 1，微调部分见 §4 Experiments

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 04_Loco-Manipulation_and_WBC |
| 深读状态 | 待撰写（[progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)） |
| 计划文件夹 | `papers/04_Loco-Manipulation_and_WBC/One-shot_Humanoid_Whole-body_Motion_Learning` |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页把「One-shot 人形全身动作学习」这一条目先登记在清单里，实质内容仍然是空的。**

- 可用信息只有元数据：分类 04_Loco-Manipulation_and_WBC、arXiv 2510.25241、计划笔记文件夹与 progress.json 待深读状态。
- 「one-shot」在本页未作任何界定，因此不宜拿它与其他少样本 / 单示范方法直接比较。
- 适用边界：仅供检索与分类连边；结论、消融与实机表现待深读笔记补充后再行引用。

## 与其他工作对比

- 与 [paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [PPO](../methods/ppo.md) — 延伸阅读，了解策略更新的目标与约束。

## 关联页面

- 分类页：[paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_one-shot-humanoid-whole-body-motion-learning.md](../../sources/papers/humanoid_pnb_one-shot-humanoid-whole-body-motion-learning.md)
- [Robot Learning Paper Notebooks · progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)
- [arXiv PDF](https://arxiv.org/pdf/2510.25241)：已通读方法部分（实验与附录以略读为准）：§3 Methods（3.1–3.5、Algorithm 1）、§4 的训练方案与基线设定

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
