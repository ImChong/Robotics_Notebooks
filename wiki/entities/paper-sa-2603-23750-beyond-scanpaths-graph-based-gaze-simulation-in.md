---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2603.28319"
venue: "arXiv 2026"
summary: "Introduces Object Density Network (ODN) to predict next-step gaze distributions and releases Focus100 dataset with raw gaze data from 30 participants viewing egocentric driving footage"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2603_23750_beyond-scanpaths-graph-based-gaze-simula.md
sources:
  - ../../sources/papers/sun_awesome_ego_2603_23750_beyond-scanpaths-graph-based-gaze-simula.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Beyond Scanpaths

**Beyond Scanpaths: Graph-Based Gaze Simulation in Dynamic Scenes** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 052/249** 篇，分组 **25 Gaze Attention & Intention Prediction**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Introduces Object Density Network (ODN) to predict next-step gaze distributions and releases Focus100 dataset with raw gaze data from 30 participants viewing egocentric driving footage

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Introduces Object Density Network (ODN) to predict next-step gaze distributions and releases Focus100 dataset with raw gaze data from 30 participants viewing egocentric driving footage
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    I["同步驾驶视频 + 驾驶员注视位置"] --> U["上游感知模块<br/>(检测 / 外观 / 深度)"]
    U --> G["构建时空异构场景图<br/>节点: vehicle / person / static / gaze / structure<br/>边: 空间边 + 因果时间边, 特征为仿射向量 a_ij"]
    G --> E["批归一化 + 节点类型线性投影 + 时间编码"]
    E --> ART["Graph Processor: L 个 ART 块堆叠<br/>(Affinity Relation Transformer, 亲和特征注入 key/value)"]
    ART --> ODN["ODN 物体混合密度头<br/>每个最后时间步节点对应一个高斯分量<br/>输出下一步注视位置 GMM"]
    ODN --> L["训练: 真值注视位置的负对数似然 L_NLL"]
    ODN --> S["仿真: 从 GMM 采样下一注视点"]
    S --> UP["用采样位置更新场景图, 自回归重复"]
    UP --> G
    S --> R["原始注视序列"]
    R --> PP["免训练后处理"]
    PP --> O["扫视路径 scanpath / 显著图 saliency map"]
```

图依据：论文 §3.1–3.5 / Fig.1、Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 052/249 |
| 分组 | 25 Gaze Attention & Intention Prediction |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2603.28319> |

## 核心机制（归纳）

### 策展导读要点

Introduces Object Density Network (ODN) to predict next-step gaze distributions and releases Focus100 dataset with raw gaze data from 30 participants viewing egocentric driving footage

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.28319) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **25 Gaze Attention & Intention Prediction** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Beyond Scanpaths」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **25 Gaze Attention & Intention Prediction**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2603.28319 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2603_23750_beyond-scanpaths-graph-based-gaze-simula.md`](../../sources/papers/sun_awesome_ego_2603_23750_beyond-scanpaths-graph-based-gaze-simula.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2603.28319>
- 编号核对（2026-11-02）：上游清单登记的 2603.23750 经 arXiv 官方记录核对为《IslamicMMLU: A Benchmark for Evaluating LLMs on Islamic Knowledge》，与本页论文不符；已更正为 2603.28319《Beyond Scanpaths: Graph-Based Gaze Simulation in Dynamic Scenes》。
- [arXiv PDF](https://arxiv.org/pdf/2603.28319)：已通读方法部分（实验与附录以略读为准）：§3 Method（§3.1–3.5）、Fig.1/2/3 图注

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2603.28319)
