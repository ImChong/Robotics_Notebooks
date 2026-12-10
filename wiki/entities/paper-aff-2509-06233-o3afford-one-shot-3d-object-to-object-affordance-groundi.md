---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-o3afford-one-shot-3d-object-to-object-affordance-groundi
arxiv: "2509.06233"
venue: "CoRL 2025"
summary: "CoRL 2025 的 affordance 论文，清单分组：Action（Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/affordance_awesome_o3afford-one-shot-3d-object-to-object-affordance-groundi.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_o3afford-one-shot-3d-object-to-object-affordance-groundi.md
---

# O3Afford

**O3Afford: One-Shot 3D Object-to-Object Affordance Grounding for Generalizable Robotic Manipulation**（CoRL 2025）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

O3Afford: One-Shot 3D Object-to-Object Affordance Grounding for Generalizable Robotic Manipulation——在清单中归入 **Action（Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
flowchart TB
    IN["输入：源物体与目标物体的多视角 RGB-D 观测"]
    subgraph A["(a) Semantic Point Cloud"]
        D["DINOv2 提取多视角 2D 特征"]
        P["投影并融合到各自点云（无需额外训练）<br/>得到带语义特征的 P_src / P_tgt"]
        D --> P
    end
    subgraph B["(b) One-Shot Affordance Grounding"]
        E["Point Cloud Encoder<br/>FPS 选 patch 中心 + kNN 成 patch + PointNet<br/>加源/目标 one-hot 标记"]
        J["Joint-attention Transformer Decoder<br/>源↔目标双向 cross-attention（8 头）"]
        I["最近邻插值回逐点 + MLP 投影头"]
        E --> J --> I
    end
    subgraph C["(c) Affordance-Based Manipulation"]
        L["LLM 依任务描述生成 Python 约束函数 S_i<br/>输入点云与 affordance 图"]
        S["求解器优化源物体 6-DoF 变换 T<br/>min Σ λ_i · S_i"]
        L --> S
    end
    IN --> D
    P --> E
    I --> AM["输出：逐点 affordance 图 A_src / A_tgt"]
    AM --> L
    S --> R["机器人执行"]
    TASK["用户任务描述"] --> L
```

图依据：论文 §4 Methodology（§4.1 Overview、§4.2 Semantic Point Cloud、§4.3 One-Shot Affordance Grounding、§4.4 Affordance-Based Manipulation，Fig. 1）

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | CoRL 2025 |
| 方法名（清单标注） | O3Afford |
| 分组 1 | Action · Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action |
| 论文 | <https://arxiv.org/abs/2509.06233> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，没有方法摘要；方法流程见上文「流程总览」（依据论文方法部分），实验与结果请读 [原文](https://arxiv.org/abs/2509.06233)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2509.06233) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「O3Afford」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/2509.06233.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2509.06233.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[imitation-learning.md](../methods/imitation-learning.md)

## 参考来源

- [`sources/papers/affordance_awesome_o3afford-one-shot-3d-object-to-object-affordance-groundi.md`](../../sources/papers/affordance_awesome_o3afford-one-shot-3d-object-to-object-affordance-groundi.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2509.06233>
- [arXiv PDF](https://arxiv.org/pdf/2509.06233)：已通读方法部分（实验与附录以略读为准）：§3 Problem Formulation、§4 Methodology、§5.1 实验设置

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2509.06233)
