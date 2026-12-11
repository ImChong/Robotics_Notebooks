---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2607.00696"
venue: "arXiv 2026"
summary: "An interaction-centric memory framework formulating long-horizon egocentric memory as online memory compression. Improves QA accuracy from 31.0% to 35.8% on EgoLifeQA, reduces memory footprint by 2.3×"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2607_00696_imprint-online-memory-compression-for-lo.md
sources:
  - ../../sources/papers/sun_awesome_ego_2607_00696_imprint-online-memory-compression-for-lo.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Imprint

**Imprint: Online Memory Compression for Long-Horizon Egocentric QA** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 042/249** 篇，分组 **24 Long-form Video Understanding & Structured Reasoning**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

An interaction-centric memory framework formulating long-horizon egocentric memory as online memory compression. Improves QA accuracy from 31.0% to 35.8% on EgoLifeQA, reduces memory footprint by 2.3×

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- An interaction-centric memory framework formulating long-horizon egocentric memory as online memory compression. Improves QA accuracy from 31.0% to 35.8% on EgoLifeQA, reduces memory footprint by 2.3×
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    CAP["egocentric 视频 caption<br/>EgoGPT 生成"] --> REC["LLM Qwen2.5-7B-Instruct 抽取<br/>interaction record f=(人, 动作, 物体, 起止时间)"]
    subgraph COMP["在线记忆压缩（逐条流式）"]
        P1["Event-Prototype Assignment<br/>结合近 k 条历史的上下文嵌入<br/>相似度超过阈值归入最近原型，否则新建原型"]
        P2["Interaction Importance<br/>频率 × 近因衰减 × 多样性<br/>w 低于阈值 τ 的记录丢弃"]
        P3["Interaction Consolidation<br/>与已有记忆条目相似则合并<br/>否则新建条目"]
        P1 --> P2 --> P3
    end
    REC --> P1
    P3 --> MEM["压缩记忆 M<br/>条目保留时间顺序与聚合重要性"]
    Q["问题 q（提问时刻 t_q）"] --> CUE["LLM 抽取检索线索<br/>物体 / 动作 / 时间约束"]
    CUE --> RANK["对 M 打分 s_k<br/>物体相似度 + 动作相似度 + 重要性<br/>取 Top-K"]
    MEM --> RANK
    RANK --> TF["按时间约束过滤<br/>first_time / last_time / before / after"]
    TF --> ANS["LLM 基于证据作答"]
```

图依据：论文 §3.1–3.3 / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 042/249 |
| 分组 | 24 Long-form Video Understanding & Structured Reasoning |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2607.00696> |

## 核心机制（归纳）

### 策展导读要点

An interaction-centric memory framework formulating long-horizon egocentric memory as online memory compression. Improves QA accuracy from 31.0% to 35.8% on EgoLifeQA, reduces memory footprint by 2.3×

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.00696) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **24 Long-form Video Understanding & Structured Reasoning** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Imprint」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **24 Long-form Video Understanding & Structured Reasoning**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2607.00696 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2607_00696_imprint-online-memory-compression-for-lo.md`](../../sources/papers/sun_awesome_ego_2607_00696_imprint-online-memory-compression-for-lo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2607.00696>
- [arXiv PDF](https://arxiv.org/pdf/2607.00696)：已通读方法部分（实验与附录以略读为准）：§1、§3.1–3.3、§4.1 实现细节（其余实验以略读为准）

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2607.00696)
