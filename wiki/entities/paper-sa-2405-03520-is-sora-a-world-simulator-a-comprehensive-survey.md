---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2405.03520"
venue: "arXiv 2024"
summary: "Comprehensive survey on general world models and their relation to video generation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2405_03520_is-sora-a-world-simulator-a-comprehensiv.md
sources:
  - ../../sources/papers/sun_awesome_wm_2405_03520_is-sora-a-world-simulator-a-comprehensiv.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Is Sora a World Simulator? A Comprehensive Survey on General World Models and...

**Is Sora a World Simulator? A Comprehensive Survey on General World Models and Beyond** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 538/571** 篇，分组 **Surveys & Overviews**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Comprehensive survey on general world models and their relation to video generation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Comprehensive survey on general world models and their relation to video generation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    ROOT["General World Models: Understanding the World via Predicting the Future（Fig.1）"] --> VG["§2 Video Generation as a General World Model"]
    ROOT --> AD["§3 World Models for Autonomous Driving"]
    ROOT --> AG["§4 World Models for Autonomous Agents"]
    ROOT --> CH["§5 Challenges and Future Perspectives"]
    VG --> VG1["§2.1 Technologies behind Video Generation：Visual Foundation Models、Text Encoders、Generation Techniques"]
    VG --> VG2["§2.2 Advanced Video Generation Models：GAN-based、Diffusion-based、Autoregressive Modeling-based、Masked Modeling-based、Datasets and Evaluation Metrics"]
    VG --> VG3["§2.3 Towards World Models: Sora：Framework、Training Data、Towards World Models"]
    AD --> AD1["§3.1 End-to-end Driving"]
    AD --> AD2["§3.2 Neural Driving Simulator：2D Scene Generation、3D Scene Generation"]
    AG --> AG1["§4.1 General Framework of an Agent based on World Model：Key Components、Widely-used Model Structure"]
    AG --> AG2["§4.2 Agents for Different Tasks：Game Agent、Robotics、Diverse Environments and Tasks"]
    AG --> AG3["§4.3 Commonly Used Benchmarks"]
    CH --> CH1["§5.1 General World Models"]
    CH --> CH2["§5.2 World Models for Autonomous Driving"]
    CH --> CH3["§5.3 World Models for Autonomous Agents"]
    CH --> CH4["§5.4 Ethical and Safety Concerns"]
    CH1 -.-> SUB["§5.1–5.3 各含 Challenges 与 Future Perspectives"]
```

图依据：综述分类体系图（章节框架），依据论文 Fig.1 与 §2–§5 的章节标题及各章开头的内容安排。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 538/571 |
| 分组 | Surveys & Overviews |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2405.03520> |

## 核心机制（归纳）

### 策展导读要点

Comprehensive survey on general world models and their relation to video generation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2405.03520) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **Surveys & Overviews** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Is Sora a World Simulator? A Comprehensive Survey on General World Models and...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Surveys & Overviews**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2405.03520 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2405_03520_is-sora-a-world-simulator-a-comprehensiv.md`](../../sources/papers/sun_awesome_wm_2405_03520_is-sora-a-world-simulator-a-comprehensiv.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2405.03520>
- [arXiv PDF](https://arxiv.org/pdf/2405.03520)：已读摘要、§1 引言与贡献、Fig.1，以及 §2–§5 的章节标题与各章开头的内容安排；各章正文细节与 §6 结论略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2405.03520)
