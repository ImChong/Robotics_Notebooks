---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-affordance-r1-reinforcement-learning-for-generalizable-a
arxiv: "2508.06206"
venue: "AAAI 2026"
summary: "AAAI 2026 的 affordance 论文，清单分组：Reasoning（Reasoning Subcategory: Language-Centric Affordance Reasoning） ｜ Datasets / Benchmarks（Data Modality: image/language）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/affordance_awesome_affordance-r1-reinforcement-learning-for-generalizable-a.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_affordance-r1-reinforcement-learning-for-generalizable-a.md
---

# Affordance-R1

**Affordance-R1: Reinforcement Learning for Generalizable Affordance Reasoning in Multimodal Large Language Model**（AAAI 2026）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Affordance-R1: Reinforcement Learning for Generalizable Affordance Reasoning in Multimodal Large Language Model——在清单中归入 **Reasoning（Reasoning Subcategory: Language-Centric Affordance Reasoning） ｜ Datasets / Benchmarks（Data Modality: image/language）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
    DS["ReasonAff 数据集<br/>基于 Instruct-Part，GPT-4o 结合 HOI 图像改写指令<br/>由 affordance mask 取框与质心点作标注"]
    IN["输入：图像 I + 隐式文本指令 T"]
    subgraph S1["阶段 1：推理模型（GRPO，无 SFT）"]
        PM["Policy Model 输出<br/>think → rethink → answer（Box / Points / Affordance）"]
        G["同一问题采样 N 个回答<br/>奖励归一化得到组内优势 A_i<br/>并带 KL 约束（参考模型）"]
        RW["奖励<br/>(a) Format：think / rethink / answer 格式<br/>(b) Perception：IoU、L1、Box-Num<br/>(c) Recognition：word2vec 文本相似度"]
        PM --> RW --> G -->|策略优化| PM
    end
    subgraph S2["阶段 2：分割模型"]
        EX["从 answer 中提取 bounding box B 与点 P"]
        SG["作为提示输入 SAM 等分割模型"]
        EX --> SG
    end
    DS -->|训练数据| PM
    IN --> PM
    PM -->|推理时| EX
    SG --> OUT["输出：细粒度 affordance mask"]
```

图依据：论文 ReasonAff 数据集构建小节（Fig. 2b / Fig. 3）、§4 Affordance-R1 Framework（§4.1 Overview、§4.2 Architecture、§4.3 GRPO 与奖励函数，Fig. 4）

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | AAAI 2026 |
| 方法名（清单标注） | Affordance-R1 |
| 分组 1 | Reasoning · Reasoning Subcategory: Language-Centric Affordance Reasoning |
| 分组 2 | Datasets / Benchmarks · Data Modality: image/language |
| 论文 | <https://arxiv.org/abs/2508.06206> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，没有方法摘要；方法流程见上文「流程总览」（依据论文方法部分），实验与结果请读 [原文](https://arxiv.org/abs/2508.06206)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2508.06206) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「Affordance-R1」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/2508.06206.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2508.06206.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/affordance_awesome_affordance-r1-reinforcement-learning-for-generalizable-a.md`](../../sources/papers/affordance_awesome_affordance-r1-reinforcement-learning-for-generalizable-a.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2508.06206>
- [arXiv PDF](https://arxiv.org/pdf/2508.06206)：已通读方法部分（实验与附录以略读为准）：数据集构建（ReasonAff）、§4 Affordance-R1 Framework（§4.1–4.3）

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2508.06206)
