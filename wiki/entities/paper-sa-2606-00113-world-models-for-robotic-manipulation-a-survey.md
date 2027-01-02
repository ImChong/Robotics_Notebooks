---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2606.00113"
venue: "arXiv 2026"
summary: "Surveys world models for robotic manipulation through three questions: what future representation to predict, how prediction connects to action, and when to use it in robot learning pipelines."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2606_00113_world-models-for-robotic-manipulation-a.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2606_00113_world-models-for-robotic-manipulation-a.md
authors:
  - "Fangyuan Wang"
  - "Ziyuan Wang"
  - "Guorui Pei"
  - "Mengshi Zhang"
  - "Canxi Liang"
  - "Jun Hu"
  - "Zhongxuan Li"
  - "Jinsong Wu"
  - "Ning Han"
  - "Zeqing Zhang"
  - "Jiaming Qi"
  - "Hongmin Wu"
  - "Shiyao Zhang"
  - "Pai Zheng"
  - "Jia Pan"
  - "David Navarro-Alarcon"
  - "Sichao Liu"
  - "Peng Zhou"
---

# World Models for Robotic Manipulation

**World Models for Robotic Manipulation: A Survey** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 544/571** 篇，分组 **Surveys & Overviews**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.00113v1 作者元数据](https://arxiv.org/abs/2606.00113v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Surveys world models for robotic manipulation through three questions: what future representation to predict, how prediction connects to action, and when to use it in robot learning pipelines.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Surveys world models for robotic manipulation through three questions: what future representation to predict, how prediction connects to action, and when to use it in robot learning pipelines.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  D["§II 范围与操作性定义<br/>predictive、world-grounded、intervention-aware；排除纯感知模块、inverse model、无显式预测的 policy、孤立的 reward/value model"] --> R["§III Representations<br/>按结构化归纳偏置递增排列的五个家族"]
  R --> R1["A Image and Video"]
  R --> R2["B Learned Latent"]
  R --> R3["C Motion Fields and Scene Flow"]
  R --> R4["D Geometric and Spatiotemporal"]
  R --> R5["E Physics-Informed Dynamics"]
  R1 --> F["§IV 按 prediction–action 接口的功能分类"]
  R2 --> F
  R3 --> F
  R4 --> F
  R5 --> F
  F --> F1["A Integrated Prediction–Action Models"]
  F --> F2["B Explicit Predictive Planners<br/>subgoal、trajectory、structured plan；hierarchical 变体"]
  F1 --> I["§V World Models as Learning and Decision Infrastructure<br/>Synthetic Experience Generation、Candidate-Action Filtering and Refinement、Search-Based Action Evaluation、Learned Environments、Outcome Scoring and Feasibility Verification"]
  F2 --> I
  I --> L["§VI 跨学习生命周期：Pretraining → Post-Training → Inference Adaptation"]
  L --> V["§VII Datasets for World-Model Learning"]
  V --> B["§VIII Benchmarks and Evaluation"]
  B --> X["§IX Conclusion"]
```

图依据：综述分类体系图，论文 §I 末尾的章节安排、Fig. 1（三条组织轴）、Fig. 2（表示谱系）、Fig. 3（prediction–action 接口分类）、Fig. 4（五种基础设施角色）、Fig. 5（学习生命周期）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 544/571 |
| 分组 | Surveys & Overviews |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.00113> |

## 核心机制（归纳）

### 策展导读要点

Surveys world models for robotic manipulation through three questions: what future representation to predict, how prediction connects to action, and when to use it in robot learning pipelines.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.00113) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **Surveys & Overviews** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「World Models for Robotic Manipulation」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Surveys & Overviews**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 本文为世界模型/世界动作模型方向综述与方法分类框架；工程选型建议先依据文中评测维度划分（前向预测 vs 策略联合训练 vs 规划仿真器），再回查对应代表系统源码仓。

## 源码运行时序图

**不适用**（本文为系统性综述/概念教程论文，无独立端到端控制器或仿真代码实现）。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2606_00113_world-models-for-robotic-manipulation-a.md`](../../sources/papers/sun_awesome_wm_2606_00113_world-models-for-robotic-manipulation-a.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2606.00113>
- [arXiv PDF](https://arxiv.org/pdf/2606.00113)：已通读摘要、§I–§II、§III–§VI 小节标题与 Fig. 1–5 图注及部分正文、§VIII 开头；§VII 数据集表、§VIII 其余部分与参考文献以略读为准。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2606.00113)
