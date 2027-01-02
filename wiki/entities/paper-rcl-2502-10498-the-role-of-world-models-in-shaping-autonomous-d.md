---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2502.10498"
venue: "2025"
code: "https://github.com/LMD0311/Awesome-World-Model"
summary: "RCL Awesome WAM 清单收录（Related resources）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2502_10498_the-role-of-world-models-in-shaping-auto.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2502_10498_the-role-of-world-models-in-shaping-auto.md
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
  - "Sifan Tu"
  - "Xin Zhou"
  - "Dingkang Liang"
  - "Xingyu Jiang"
  - "Yumeng Zhang"
  - "Xiaofan Li"
  - "Xiang Bai"
institutions: [hust, baidu]
---

# The Role of World Models in Shaping Autonomous Driving

**The Role of World Models in Shaping Autonomous Driving: A Comprehensive Survey** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 215/564** 篇，分组 **Related resources**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2502.10498v2 作者元数据](https://arxiv.org/abs/2502.10498v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2502.10498v2 同版本原文署名区](https://arxiv.org/html/2502.10498v2)，核对论文标题；明确匹配的已注册机构：Huazhong University of Science and Technology、Baidu Inc.。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

RCL Awesome WAM 清单收录（Related resources）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Related resources）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  R["Driving World Model (DWM) 综述<br/>Fig. 2 Main structure"]
  R --> S2["Sec. 2 DWM Ecosystem"]
  R --> S3["Sec. 3 DWM Taxonomy"]
  R --> S4["Sec. 4 DWM Application"]
  R --> S5["Sec. 5 DWM Performance"]
  R --> S6["Sec. 6 Limitation & Future Direction"]
  S2 --> E1["Simulator & Dataset<br/>Simulators / Datasets"]
  S2 --> E2["Metric<br/>Generation / Controllability / Planning"]
  S3 --> T1["DWM in Visual Space<br/>Photorealistic Generation · Controllability<br/>Spatial-Temporal Consistency · Task Unification"]
  S3 --> T2["DWM in Multimodal Space<br/>Unified Representation · Hierarchical Generation Strategy<br/>Cross-Modal Interaction"]
  S3 --> T3["DWM in Vectorized Space<br/>Traffic Simulation · Multi-Agent Behavior Modeling"]
  S3 --> T4["DWM in 4D Space<br/>Point Cloud: BEV Representation · Ray-Centric Representation<br/>Realistic Point Cloud Simulation<br/>Occupancy: 4D Occupancy Generation · Task Unification<br/>Vision-to-Occupancy Forecasting · Efficient Architecture"]
  S3 --> T5["DWM in Latent Space<br/>Efficiency & Flexibility · Parallel Simulation<br/>Latent Chain-of-Thought"]
  S4 --> A1["Simulation<br/>Diversity & Flexibility · Generative Traffic Simulation<br/>Photorealistic Closed-Loop Simulation"]
  S4 --> A2["Data Generation<br/>Diverse Environments · Arbitrary-View Driving Videos<br/>Multimodal Data"]
  S4 --> A3["Enhancing Driving<br/>Evaluate and Select Candidates · Dense Scene Supervision<br/>Unified Planners · Deep Thinkers"]
  S4 --> A4["Pretraining<br/>Self-Supervised Training<br/>Vision-to-4D Forecasting Pretraining Paradigm<br/>Spatial-Pretraining with Amounts of Video Data"]
  S5 --> P["Video Prediction · Point Cloud Prediction · Occupancy Prediction<br/>Open-Loop Planning · Closed-Loop Planning"]
  S6 --> L["Data Scarcity · Task Unification · Efficiency<br/>Reliable Simulation · Multi-Sensor Modeling · Attack and Defense"]
```

图依据：综述分类体系图，依据论文 §1 末段对全文组织的说明与 Fig. 2（Main structure）；节点用图中原词，§3 的子项为 Fig. 2 列出的要点。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Related resources）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 215/564 |
| 分组 | Related resources |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2502.10498> |
| 代码/项目 | <https://github.com/LMD0311/Awesome-World-Model> |
| 子类 / 象限 | 综述与技术资源 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2502.10498) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Related resources** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「The Role of World Models in Shaping Autonomous Driving」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Related resources**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2502_10498_the-role-of-world-models-in-shaping-auto.md`](../../sources/papers/rcl_awesome_wam_2502_10498_the-role-of-world-models-in-shaping-auto.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2502.10498>
- [arXiv PDF](https://arxiv.org/pdf/2502.10498)：已读与流程图相关的章节（其余部分以略读为准）：§1（含贡献与全文组织）、§2 标题与 Tab. 1、Fig. 2；§3–§6 仅按小节标题与 Fig. 2 略读，未通读各小节正文

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2502.10498)
