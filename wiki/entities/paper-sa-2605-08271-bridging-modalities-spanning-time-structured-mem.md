---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2605.08271"
venue: "arXiv 2026"
summary: "Proposes MAGIC-Video with multimodal memory graph and interleaved narrative chain, outperforming prior best agentic system by 10.1 points on EgoLifeQA"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2605_08271_bridging-modalities-spanning-time-struct.md
sources:
  - ../../sources/papers/sun_awesome_ego_2605_08271_bridging-modalities-spanning-time-struct.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Bridging Modalities, Spanning Time

**Bridging Modalities, Spanning Time: Structured Memory for Ultra-Long Agentic Video Reasoning** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 031/249** 篇，分组 **24 Long-form Video Understanding & Structured Reasoning**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Proposes MAGIC-Video with multimodal memory graph and interleaved narrative chain, outperforming prior best agentic system by 10.1 points on EgoLifeQA

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Proposes MAGIC-Video with multimodal memory graph and interleaved narrative chain, outperforming prior best agentic system by 10.1 points on EgoLifeQA
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph OFF["离线阶段：每段视频处理一次"]
        V["超长视频"] --> PRE["预处理：ASR + 视觉 caption + LLM 合并 / 聚合 / OpenIE"]
        PRE --> ART["多粒度 caption（30 s / 3 min / 10 min / 1 h）、命名实体、语义三元组、片段视觉嵌入、BM25 索引"]
        ART --> MMG["Multimodal Memory Graph：Episode / Visual-clip / Entity / Semantic 四类节点，六类带类型边"]
        ART --> NMC["Narrative Memory Chain：LLM 抽取 topic chain 与 event chain"]
    end
    subgraph ON["在线阶段：多轮 agentic 检索（最多 R = 5 轮 search）"]
        Q["问题 q（可带查询时间 t）"] --> CTRL["推理 backbone 控制器：输出 search 查询或 answer"]
        CTRL -- "search" --> PPR["跨模态 Personalized PageRank：文本 / BM25 / 视觉三路种子，作用于时间过滤子图"]
        CTRL -- "search" --> INJ["叙事注入：两级匹配 NMC 的 topic / event chain"]
        PPR --> CTX["合并上下文 C：按时间排序的 passage / 视觉帧 / 三元组 / 叙事事实"]
        INJ --> CTX
        CTX --> CTRL
        CTRL -- "answer" --> ANS["backbone 读取完整上下文，生成最终答案"]
    end
    MMG --> PPR
    NMC --> INJ
```

图依据：论文 §3（§3.1–3.4）/ Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 031/249 |
| 分组 | 24 Long-form Video Understanding & Structured Reasoning |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2605.08271> |

## 核心机制（归纳）

### 策展导读要点

Proposes MAGIC-Video with multimodal memory graph and interleaved narrative chain, outperforming prior best agentic system by 10.1 points on EgoLifeQA

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.08271) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **24 Long-form Video Understanding & Structured Reasoning** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Bridging Modalities, Spanning Time」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **24 Long-form Video Understanding & Structured Reasoning**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2605.08271 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2605_08271_bridging-modalities-spanning-time-struct.md`](../../sources/papers/sun_awesome_ego_2605_08271_bridging-modalities-spanning-time-struct.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2605.08271>
- [arXiv PDF](https://arxiv.org/pdf/2605.08271)：已通读方法部分（实验与附录以略读为准）：摘要、§1 引言、§3.1–3.4（预处理、记忆图构建、叙事链抽取、agentic 检索）；§4–5 实验与消融以略读为准

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2605.08271)
