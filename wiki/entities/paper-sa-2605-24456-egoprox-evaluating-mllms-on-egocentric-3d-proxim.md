---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2605.24456"
venue: "arXiv 2026"
summary: "Introduces EgoProx, the first benchmark for assessing whether MLLMs can model the 3D perception–action coupling from a first-person perspective"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2605_24456_egoprox-evaluating-mllms-on-egocentric-3.md
sources:
  - ../../sources/papers/sun_awesome_ego_2605_24456_egoprox-evaluating-mllms-on-egocentric-3.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# EgoProx

**EgoProx: Evaluating MLLMs on Egocentric 3D Proximity Reasoning Across a Cognitive Hierarchy** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 180/249** 篇，分组 **Advanced Reasoning & Cutting-edge Advances**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Introduces EgoProx, the first benchmark for assessing whether MLLMs can model the 3D perception–action coupling from a first-person perspective

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Introduces EgoProx, the first benchmark for assessing whether MLLMs can model the 3D perception–action coupling from a first-person perspective
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["第一人称视频 + 元数据<br/>(相机位姿 / 物体 / 动作标签)<br/>+ 指定题型 (Intention / Exploration / Exploitation / Chain of Actions)"] --> AG["Agent: Gemini-2.5-Pro 调度工具"]
    AG --> CS["Salient Clip Sampler<br/>按题型截取片段, 保证最后一帧 x_T 可回答"]
    CS --> TS["3D Analysis Toolset"]
    subgraph TS["3D Analysis Toolset"]
        GP["Gaze Parser<br/>2D 眼动 -> 3D 视线并定位注视物"]
        OM["Occupancy Map Generator<br/>+ Exploration Path Generator (8 邻接 A*)"]
        AF["Affordance Detector"]
        KC["Keystep Extractor + Chain Constructor"]
    end
    TS --> SC["Spatial Calculator<br/>Distance / Direction Calculator"]
    SC --> GT["结构化 3D proximity 真值<br/>(近似位姿变换 + 相对空间关系)"]
    GT --> PP["后处理: 变换离散成区间, 方向离散成 8 个朝向<br/>VLM 生成困难干扰项"]
    PP --> HV["人工核验可回答性与真值准确性"]
    HV --> QA["EgoProx 选择题 QA 对"]
```

图依据：论文 §4 Agentic Data Engine（§4.1–§4.4）/ Fig.2（本图为基准构造流程，非被评测模型的方法）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 180/249 |
| 分组 | Advanced Reasoning & Cutting-edge Advances |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2605.24456> |

## 核心机制（归纳）

### 策展导读要点

Introduces EgoProx, the first benchmark for assessing whether MLLMs can model the 3D perception–action coupling from a first-person perspective

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.24456) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Advanced Reasoning & Cutting-edge Advances** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoProx」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Advanced Reasoning & Cutting-edge Advances**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2605.24456 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2605_24456_egoprox-evaluating-mllms-on-egocentric-3.md`](../../sources/papers/sun_awesome_ego_2605_24456_egoprox-evaluating-mllms-on-egocentric-3.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2605.24456>
- [arXiv PDF](https://arxiv.org/pdf/2605.24456)：已通读方法部分（实验与附录以略读为准）：Abstract/Introduction、§3 Benchmark 概述与数据源、§4 Agentic Data Engine（4.1–4.4）；§5 实验略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2605.24456)
