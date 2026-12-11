---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2511.13261"
venue: "arXiv 2025"
summary: "For the first time, systematically proposes a complete technical framework for first-person procedural AI assistants, defining three core tasks: error detection, procedural learning, and visual question answering, as wel"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2511_13261_building-egocentric-procedural-ai-assist.md
sources:
  - ../../sources/papers/sun_awesome_ego_2511_13261_building-egocentric-procedural-ai-assist.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Building Egocentric Procedural AI Assistant

**Building Egocentric Procedural AI Assistant: Methods, Benchmarks, and Challenges** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 247/249** 篇，分组 **Surveys & Overviews**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

For the first time, systematically proposes a complete technical framework for first-person procedural AI assistants, defining three core tasks: error detection, procedural learning, and visual question answering, as well as two supporting dimensions: real-time stream processing and active interaction

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- For the first time, systematically proposes a complete technical framework for first-person procedural AI assistants, defining three core tasks: error detection, procedural learning, and visual question answering, as well as two supporting dimensions: real-time stream processing and active interaction
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["Egocentric Procedural AI Assistant (EgoProceAssist)<br/>Fig.1 Taxonomy"] --> B["三项核心功能"]
    A --> C["两个使能维度"]
    B --> B1["Egocentric Procedural Error Detection（Sec.3）<br/>Only-video / Multimodal-based"]
    B --> B2["Egocentric Procedural Learning（Sec.4）<br/>Unsupervised / Weakly-Supervised / Self-Supervised"]
    B --> B3["Egocentric Procedural Question Answering（Sec.5）<br/>Leveraging LLMs as Reasoning Engines / Training Specialized QA Model"]
    C --> C1["Real-time and Streaming Video Understanding（Sec.6.1）"]
    C --> C2["Proactive Interaction in Procedural Contexts（Sec.6.2）"]
    B1 --> D["每个领域均综述：方法 / 数据集 / 评测指标"]
    B2 --> D
    B3 --> D
    C1 --> D
    C2 --> D
    D --> E["补充实验（Sec.7）<br/>在 EgoPER / CaptainCook4D / EgoOops / EgoproceL 上<br/>评测错误检测与程序学习"]
    E --> F["挑战与展望（Sec.8）"]
```

图依据：综述分类体系图，论文 Fig.1（EgoProceAssist 分类总览）、§1 末尾章节安排、§2.2 三项核心功能与两个使能维度、§3–§6 章节结构、§7 补充实验设定、§8 挑战与展望

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 247/249 |
| 分组 | Surveys & Overviews |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2511.13261> |

## 核心机制（归纳）

### 策展导读要点

For the first time, systematically proposes a complete technical framework for first-person procedural AI assistants, defining three core tasks: error detection, procedural learning, and visual question answering, as well as two supporting dimensions: real-time stream processing and active interaction

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2511.13261) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Surveys & Overviews** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Building Egocentric Procedural AI Assistant」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Surveys & Overviews**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2511.13261 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2511_13261_building-egocentric-procedural-ai-assist.md`](../../sources/papers/sun_awesome_ego_2511_13261_building-egocentric-procedural-ai-assist.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2511.13261>
- [arXiv PDF](https://arxiv.org/pdf/2511.13261)：已读摘要、§1 Introduction、§2.2、§3–§6 的章节标题与定义/方法段落（逐篇方法略读）、§7 开头与 §7.2 开头、§8–§9；Fig.1 总览图文字由 pdftotext 抽出，子类名按正文小节核对（附录未读）

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2511.13261)
