---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-recognizing-object-affordances-to-support-scene-reasonin
arxiv: "1909.05770"
venue: "arXiv 2019"
summary: "arXiv 2019 的 affordance 论文，清单分组：Perception（Scope: Object；Perception Subcategory: Visual）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/affordance_awesome_recognizing-object-affordances-to-support-scene-reasonin.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_recognizing-object-affordances-to-support-scene-reasonin.md
---

# AffContext

**Recognizing Object Affordances to Support Scene Reasoning for Manipulation Tasks**（arXiv 2019）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Recognizing Object Affordances to Support Scene Reasoning for Manipulation Tasks——在清单中归入 **Perception（Scope: Object；Perception Subcategory: Visual）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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

## 流程总览

```mermaid
flowchart TD
  IN["RGB-D 图像对"] --> BB["Faster R-CNN 式主干 (VGG16)\n保留 RPN, 提出类别无关的候选区域"]
  BB --> DET["检测分支\nobjectness + 边框回归"]
  BB --> ATT["训练期辅助任务: 属性预测\n预测区域内存在哪些 affordance\n(推理时丢弃)"]
  BB --> SEG["分割分支: 反卷积上采样到 30×30 特征图"]
  SEG --> SA["区域自注意力 (K/Q/V)\n捕获区域内长程上下文"]
  SA --> DC["两次反卷积得到 244×244\n逐像素 affordance 置信度图"]
  DET --> OUT["输出: 边框 + 多层 affordance 掩码"]
  DC --> OUT
  OUT --> INIT["由 objectness 与对应 affordance 构成 PDDL 初始状态"]
  OD["可选: 通用预训练物体检测器\n用于在相似功能工具中选择"] --> INIT
  INIT --> PL["PDDL 问题 + 目标状态\nFast Downward 求解动作序列"]
  SK["状态保持器 state keeper\n保存上一轮规划的终止状态"] <--> PL
  PL --> ACT["机械臂执行原子动作"]
```

图依据：论文 Approach 节（Fig.3 AffContext 网络结构、Fig.4 注意力模块、Regional Attention and Attribute Embedding、Planning with PDDL）

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | arXiv 2019 |
| 方法名（清单标注） | AffContext |
| 分组 1 | Perception · Scope: Object；Perception Subcategory: Visual |
| 论文 | <https://arxiv.org/abs/1909.05770> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，没有方法摘要；论文自述的方法流程见上方「流程总览」，实验数字仍以原文为准；需要机制与实验请读 [原文](https://arxiv.org/abs/1909.05770)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/1909.05770) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「AffContext」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/1909.05770.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/1909.05770.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[vla.md](../methods/vla.md)

## 参考来源

- [`sources/papers/affordance_awesome_recognizing-object-affordances-to-support-scene-reasonin.md`](../../sources/papers/affordance_awesome_recognizing-object-affordances-to-support-scene-reasonin.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/1909.05770>
- [arXiv PDF](https://arxiv.org/pdf/1909.05770)：已通读方法部分（实验与附录以略读为准）：Approach（网络结构、辅助属性任务、区域注意力、PDDL 规划与状态保持器）、Vision Evaluation 的数据集与训练设定

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/1909.05770)
