---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2601.18157"
venue: "arXiv 2026"
summary: "An agent-based reasoning framework based on entity scene graphs, capable of processing continuous video streams across days, supporting structured multi-hop reasoning and audio-visual hybrid retrieval"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2601_18157_egagent-agentic-very-long-video-understa.md
sources:
  - ../../sources/papers/sun_awesome_ego_2601_18157_egagent-agentic-very-long-video-understa.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# EGAgent

**EGAgent: Agentic Very Long Video Understanding** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 032/249** 篇，分组 **24 Long-form Video Understanding & Structured Reasoning**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

An agent-based reasoning framework based on entity scene graphs, capable of processing continuous video streams across days, supporting structured multi-hop reasoning and audio-visual hybrid retrieval

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- An agent-based reasoning framework based on entity scene graphs, capable of processing continuous video streams across days, supporting structured multi-hop reasoning and audio-visual hybrid retrieval
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    V["超长视频 (1 FPS 采样帧)"] --> VLM["VLM 生成场景描述与地点"]
    AUD["音频转写 (带时间戳)"] --> DOC["文本文档集 D：转写 + 场景描述 + 预测地点"]
    VLM --> DOC
    DOC --> EX["LLM 抽取器 F：逐文档抽取实体与关系<br/>节点类型 person / object / location<br/>关系 talks-to / interacts-with / mentions / uses + (t_start, t_end)"]
    EX --> EG["Entity Graph (SQLite 元组表)"]
    V --> VE["帧嵌入 + 时间 / 地点属性 (SQLite)"]
    Q["用户查询 Q"] --> PA["Planning Agent<br/>分解为子任务 (S_i, T_i, q_i)，维护 working memory M"]
    PA --> VS["Visual Search Tool<br/>余弦相似度 kNN"]
    PA --> AS["Audio Transcript Search Tool<br/>LLM 检索或 BM25"]
    PA --> GS["Entity Graph Search Tool<br/>SQL 查询，strict-to-relaxed 放宽策略"]
    VE --> VS
    EG --> GS
    VS --> AN["Analyzer Tool：相关性判断 / 证据抽取 / 去重"]
    AS --> AN
    GS --> AN
    AN --> M["更新 working memory M"]
    M -->|"逐个子任务循环"| PA
    M --> VQA["VQA Agent (多模态 LLM)：基于 Q 与 M 生成最终答案 A"]
```

图依据：论文 §3.2–3.3 / Fig. 2、Fig. 3、Algorithm 1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 032/249 |
| 分组 | 24 Long-form Video Understanding & Structured Reasoning |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2601.18157> |

## 核心机制（归纳）

### 策展导读要点

An agent-based reasoning framework based on entity scene graphs, capable of processing continuous video streams across days, supporting structured multi-hop reasoning and audio-visual hybrid retrieval

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2601.18157) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **24 Long-form Video Understanding & Structured Reasoning** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EGAgent」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **24 Long-form Video Understanding & Structured Reasoning**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2601.18157 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2601_18157_egagent-agentic-very-long-video-understa.md`](../../sources/papers/sun_awesome_ego_2601_18157_egagent-agentic-very-long-video-understa.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2601.18157>
- [arXiv PDF](https://arxiv.org/pdf/2601.18157)：已通读方法部分（实验与附录以略读为准）：§3 方法（任务设定、Entity Graph 构建、EGAgent 框架）及 §4.1–4.2 评测与实现设定；§4 其余实验与附录仅略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2601.18157)
