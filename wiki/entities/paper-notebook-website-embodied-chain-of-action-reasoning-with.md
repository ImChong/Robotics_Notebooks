---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: stub
updated: 2026-09-15
venue: curated
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
sources:
  - ../../sources/papers/humanoid_pnb_website-embodied-chain-of-action-reasoning-with.md
summary: "Embodied Chain of Action Reasoning：列入 Paper Notebooks progress 待深读清单；深读笔记完成后补成完整摘要。"
---

# Embodied Chain of Action Reasoning

**Embodied Chain of Action Reasoning with Multi-Modal Foundation Model for Humanoid Loco-manipulation** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **progress 待深读** 清单（分类：04_Loco-Manipulation_and_WBC）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Embodied Chain of Action Reasoning 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一建模的人形控制接口 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口，不给方法结论。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 04_Loco-Manipulation_and_WBC |
| 深读状态 | 待撰写（[progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)） |
| 计划文件夹 | `papers/04_Loco-Manipulation_and_WBC/[website],Embodied_Chain_of_Action_Reasoning_with_Multi-Modal_Foundation_Model_f` |

```mermaid
flowchart LR
  IDX["Paper Notebooks progress.json<br/>(待深读队列)"] --> CAT["04_Loco-Manipulation_and_WBC<br/>分类目录"]
  CAT --> ENTRY["Embodied Chain of Action Reasoning<br/>(多模态动作链推理 · 待深读)"]
  ENTRY --> REL["关联延伸阅读<br/>Loco-Manipulation · VLA"]
```

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是一个仅有题名定位的待读条目：这条工作把「chain-of-thought」式推理搬到动作层（chain of action），由多模态基础模型驱动人形 loco-manipulation，但深读笔记未撰写，机制与效果均无从核实。**

- 从题名可确定的定位是 **多模态基础模型 + 具身动作链推理 → 人形 loco-manipulation**，归入 04_Loco-Manipulation_and_WBC 分类，与本页速查表中的 VLA 接口属同一问题域。
- 当前处于 Paper Notebooks **progress 待深读** 阶段，且本页 venue 标为 curated、未登记 arXiv 编号，连稳定的论文标识都尚未固定。
- 使用方式：仅作分类入口；实质内容请走 [参考来源](#参考来源) 中的 progress.json。

## 与其他页面的关系

- 分类页：[paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [Loco-Manipulation (移动操作)](../tasks/loco-manipulation.md)：该条目聚焦多模态基础模型通过动作链推理驱动人形机器人完成移动操作任务。
- [VLA（Vision-Language-Action）](../methods/vla.md)：将多模态推理与具身动作链结合以输出人形控制指令，属于视觉–语言–动作（VLA）策略接口问题域。

## 参考来源

- [humanoid_pnb_website-embodied-chain-of-action-reasoning-with.md](../../sources/papers/humanoid_pnb_website-embodied-chain-of-action-reasoning-with.md)
- [Robot Learning Paper Notebooks · progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
