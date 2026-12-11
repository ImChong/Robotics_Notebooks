---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2606.01164"
venue: "arXiv 2026"
summary: "Systematically reviews recent research trends, technical developments, evaluation benchmarks, and future directions in interactive world modeling."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2606_01164_towards-interactive-video-world-modeling.md
sources:
  - ../../sources/papers/sun_awesome_wm_2606_01164_towards-interactive-video-world-modeling.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Towards Interactive Video World Modeling

**Towards Interactive Video World Modeling: Frontiers, Challenges, Benchmarks, and Future Trends** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 540/571** 篇，分组 **Surveys & Overviews**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Systematically reviews recent research trends, technical developments, evaluation benchmarks, and future directions in interactive world modeling.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Systematically reviews recent research trends, technical developments, evaluation benchmarks, and future directions in interactive world modeling.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  P["§2 Preliminaries<br/>2.1 Definition of Interactive World Model；交互接口与生成骨干"] --> T["§3 Recent Research Trends"]
  T --> T1["Application Scenarios：specialist → generalist"]
  T --> T2["World State Representation：static → dynamic, self-evolving；single-agent → multi-agent"]
  T --> T3["Interactive Modality：single sensor → multi-sensor"]
  T1 --> C["三个关键技术瓶颈"]
  T2 --> C
  T3 --> C
  C --> C1["§4 User Action Controllability<br/>4.1 One-Shot Control in Video Generation；4.3 动作注入方式（含 Camera Pose or Trajectory 注入）"]
  C --> C2["§5 Long-horizon Interactions and Memory<br/>5.2 Memory with Video；5.3 Explicit 3D Reconstruction；5.4 Noise Augmentation and Forcing-based Training"]
  C --> C3["§6 Real-time Responsiveness<br/>6.2 Real-Time Rollout with Optimized Efficiency"]
  C1 --> B["§7 Evaluation Benchmarks and Metrics<br/>Open World、Game Engine、Autonomous Driving、Embodied AI"]
  C2 --> B
  C3 --> B
  B --> F["§8 Future Trends<br/>含 8.3 Extreme Long-Horizon Consistency、8.4 Physical Awareness During Interactions"]
  F --> Z["§9 Conclusion"]
```

图依据：综述分类体系图，论文 Fig. 1（survey 结构总览）、§1 末尾的章节安排与各节标题。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 540/571 |
| 分组 | Surveys & Overviews |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.01164> |

## 核心机制（归纳）

### 策展导读要点

Systematically reviews recent research trends, technical developments, evaluation benchmarks, and future directions in interactive world modeling.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.01164) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **Surveys & Overviews** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Towards Interactive Video World Modeling」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Surveys & Overviews**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2606.01164 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2606_01164_towards-interactive-video-world-modeling.md`](../../sources/papers/sun_awesome_wm_2606_01164_towards-interactive-video-world-modeling.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2606.01164>
- [arXiv PDF](https://arxiv.org/pdf/2606.01164)：已通读摘要、§1（含 Fig. 1）与各节标题；§2–§9 正文以略读为准。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2606.01164)
