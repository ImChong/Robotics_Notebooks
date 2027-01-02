---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2103.11943"
venue: "2021"
summary: "RCL Awesome WAM 清单收录（Major category not recorded）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2103_11943_bert-a-review-of-applications-in-natural.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2103_11943_bert-a-review-of-applications-in-natural.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "M. V. Koroteev"
---

# BERT

**BERT: A Review of Applications in Natural Language Processing and Understanding** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 190/564** 篇，分组 **Major category not recorded**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2103.11943v1 作者元数据](https://arxiv.org/abs/2103.11943v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RCL Awesome WAM 清单收录（Major category not recorded）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Major category not recorded）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    R["BERT: A Review of Applications in NLP and Understanding"] --> I["Introduction<br/>文本表示 (text representation) 背景"]
    R --> B["Basic concepts about the new BERT linguistic model<br/>BERT 机制: masked language model 预训练 + 针对任务的再训练两阶段"]
    R --> APP["应用领域各节"]
    APP --> C["BERT Retraining Methodology for Text Problems (Text Classification)<br/>Further pre-training / Retraining Strategies / Multitasking Learning"]
    APP --> S["The problem of improving the subject-specific classification of texts using BERT"]
    APP --> A["Using BERT for Text Annotation Tasks"]
    APP --> M["BERTScore: BERT Based Text Generation Quality Assessment"]
    APP --> ATK["BERT Based Attacks on Text Classification Models<br/>(TEXTFOOLER)"]
    APP --> X["Interlingual training of linguistic models<br/>(CLM / MLM / TLM 三个训练任务)"]
    APP --> D["Construction of domain-specific text models based on BERT<br/>(BioBERT)"]
    APP --> RB["Investigation of the robustness of BERT learning"]
    R --> CO["Conclusion"]
```

图依据：综述章节框架图，论文全文各节标题（Introduction → Basic concepts → 各 BERT 应用小节 → Conclusion）；该论文无独立分类体系图，节点用原节标题。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Major category not recorded）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 190/564 |
| 分组 | Major category not recorded |
| 出处 | 2021 |
| 论文 | <https://arxiv.org/abs/2103.11943> |
| 子类 / 象限 | 综述与技术资源 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2103.11943) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Major category not recorded** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「BERT」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Major category not recorded**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2103_11943_bert-a-review-of-applications-in-natural.md`](../../sources/papers/rcl_awesome_wam_2103_11943_bert-a-review-of-applications-in-natural.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2103.11943>
- [arXiv PDF](https://arxiv.org/pdf/2103.11943)：已通读章节结构，并通读 Introduction、Basic concepts、Text Classification 再训练方法、BERTScore、Attacks、Interlingual、Domain-specific 各节；Robustness 与 Conclusion 节仅按标题略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2103.11943)
