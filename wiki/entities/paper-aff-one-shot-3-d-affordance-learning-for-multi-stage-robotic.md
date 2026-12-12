---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-one-shot-3-d-affordance-learning-for-multi-stage-robotic
url: "https://ieeexplore.ieee.org/document/11475721"
venue: "IEEE Access 2026"
summary: "IEEE Access 2026 的 affordance 论文，清单分组：Action（Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/affordance_awesome_one-shot-3-d-affordance-learning-for-multi-stage-robotic.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_one-shot-3-d-affordance-learning-for-multi-stage-robotic.md
---

# AffoRo-GS

**One-Shot 3-D Affordance Learning for Multi-Stage Robotic Manipulation**（IEEE Access 2026）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页补充作者公开接收稿中的三维表示、抓取条件指标和长程执行评测。

## 一句话定义

One-Shot 3-D Affordance Learning for Multi-Stage Robotic Manipulation——在清单中归入 **Action（Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action）**（清单未附方法摘要，此处不替原文概括贡献）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Affordance | Action possibility (Gibson) | 环境/物体对 agent 提供的可交互机会 |
| HOI | Human-Object Interaction | 人–物交互，常作 affordance 监督来源 |
| VLM | Vision-Language Model | 视觉–语言模型，用于 affordance 推理与接地 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 综述把 affordance 学习拆成感知、推理、引导动作三段（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），本条目是其中一段的代表文献之一。
- 可顺着 [技术地图](../overview/affordance-awesome-technology-map.md) 的同分组条目横向阅读同方向工作。

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | IEEE Access 2026 |
| 方法名（清单标注） | AffoRo-GS |
| 分组 1 | Action · Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action |
| 论文 | <https://ieeexplore.ieee.org/document/11475721> |

## 核心机制（归纳）

训练仅用每场景一张动作可供性标注图；动词定向的二维特征在多个视角传播、提升到统一 3D 高斯场，再在三维几何上生成并选择抓取。推理不要求再给参考标注图，但仍依赖场景重建和相机观测。

## 评测与指标

表 3 的 Aff. 分母是每个物体 10 个候选；实机 SR 分母是定位正确的抓取。比如抽屉为 10/10 定位，实机条件结果 6/10；表 4 的顺序任务要求所有阶段均完成，非单抓取 SR。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

将动作语义固定到统一场景可改善多视角一致性；不能把定位准确率当作物理执行成功。

- 对齐视角、抓取候选数和共享规划模块。
- 用不同分母报告定位、抓取和完整任务。
- 检查是否有可靠的三维重建与相机外参。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

接入时检查场景位姿与几何，在同一抓取生成器下比较部位定位，分开统计定位正确、条件抓取成功与完整多阶段执行。不能把动词输入直接等同于生成机械臂轨迹。

## 常见误区与局限

One-shot 指标签数量，不代表一帧就完成三维建图，也不代表没有已训感知模型。推动与紧固动作存在置信度低或视觉歧义；场景重建误差仍可影响位置和接触。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[imitation-learning.md](../methods/imitation-learning.md)

## 参考来源

- [`sources/papers/affordance_awesome_one-shot-3-d-affordance-learning-for-multi-stage-robotic.md`](../../sources/papers/affordance_awesome_one-shot-3-d-affordance-learning-for-multi-stage-robotic.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://ieeexplore.ieee.org/document/11475721>

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://ieeexplore.ieee.org/document/11475721)
