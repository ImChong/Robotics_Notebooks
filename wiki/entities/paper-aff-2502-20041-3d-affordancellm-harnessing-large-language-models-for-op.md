---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-3d-affordancellm-harnessing-large-language-models-for-op
arxiv: "2502.20041"
venue: "ICLR 2025"
summary: "ICLR 2025 的 affordance 论文，清单分组：Reasoning（Reasoning Subcategory: Language-Centric Affordance Reasoning）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/affordance_awesome_3d-affordancellm-harnessing-large-language-models-for-op.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_3d-affordancellm-harnessing-large-language-models-for-op.md
---

# 3D-AffordanceLLM

**3D-AffordanceLLM: Harnessing Large Language Models for Open-Vocabulary Affordance Detection in 3D Worlds**（ICLR 2025）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

3D-AffordanceLLM: Harnessing Large Language Models for Open-Vocabulary Affordance Detection in 3D Worlds——在清单中归入 **Reasoning（Reasoning Subcategory: Language-Centric Affordance Reasoning）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
    subgraph S1["阶段一：ROPS 预训练（PartNet）"]
        P1["物体点云"] --> B1["可训练点 backbone"]
        Q1["部件指代文本"] --> TE1["冻结文本编码器 + MLP"]
        B1 --> MD["Mask Decoder"]
        TE1 --> MD
        MD --> M1["部件 mask<br/>BCE + Dice 损失"]
    end
    M1 -. "权重初始化 fPB / fAFD" .-> PB
    subgraph S2["阶段二：IRAS 微调（3D AffordanceNet）"]
        PC["点云 Pcloud"] --> PE["点编码器 fpe<br/>Point-BERT"]
        PC --> PB["点 backbone fPB<br/>稠密点特征 f"]
        PE --> PJ["投影层 fproj → 点 token"]
        Q["推理指令 Qaff"] --> LLM["LLM（LoRA 微调）"]
        PJ --> LLM
        LLM --> TXT["文本回复含 token AFF"]
        TXT --> H["取 AFF 的末层 embedding<br/>MLP Proj → haff"]
        H --> AFD["Affordance Decoder fAFD<br/>可学习 affordance queries，两层交叉注意力"]
        PB --> AFD
        AFD --> MA["affordance mask"]
        MA --> LOSS["文本生成损失 Ltxt<br/>+ mask 损失（BCE + Dice，按类别加权）"]
    end
```

图依据：论文 §3.2 / Fig.2（3D-ADLLM 结构与 embedding-as-affordance）、§3.3 / Fig.3（多阶段训练）

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | ICLR 2025 |
| 方法名（清单标注） | 3D-AffordanceLLM |
| 分组 1 | Reasoning · Reasoning Subcategory: Language-Centric Affordance Reasoning |
| 论文 | <https://arxiv.org/abs/2502.20041> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，**没有**方法摘要；方法流程见上方「流程总览」（仅画论文方法部分明确写出的模块与数据流，不含推测），训练细节与实验请读 [原文](https://arxiv.org/abs/2502.20041)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2502.20041) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「3D-AffordanceLLM」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 可确证的有标题、出处与分类标签，以及「流程总览」所述方法流程（依据论文方法部分）；实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **复现定位：** 已核对论文全文文本（`/tmp/b9_pdfs/2502.20041.txt`）；当前条目的原始论文/目录档案未附带可直接运行且经验证的独立官方代码仓库（或仓库尚未开源），实际工程集成建议结合原文架构图自建模块并用本库相关可运行基线交叉对比。

### 源码运行时序图

**不适用**：已核对论文全文文本（`/tmp/b9_pdfs/2502.20041.txt`），原文与 `awesome-affordance-learning` 索引页未提供可独立下载运行并对齐的开源入口仓库（或作者尚未释出可运行源码），故不生成源码运行时序图。

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/affordance_awesome_3d-affordancellm-harnessing-large-language-models-for-op.md`](../../sources/papers/affordance_awesome_3d-affordancellm-harnessing-large-language-models-for-op.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2502.20041>
- [arXiv PDF](https://arxiv.org/pdf/2502.20041)：已通读方法部分（实验与附录以略读为准）：§3.2（模型结构、Embedding as Affordance）、§3.3（ROPS 预训练、IRAS 微调、sample unbalanced loss factor）；§4 实验设定与附录略读

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2502.20041)
