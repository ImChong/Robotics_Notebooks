---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2406.10714"
venue: "arXiv 2024"
code: https://arunbalajeev.github.io/world_models_planning/world_model_paper.html
summary: "Planning with adaptive world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2406_10714_adaptivedriver-planning-with-adaptive-wo.md
sources:
  - ../../sources/papers/sun_awesome_wm_2406_10714_adaptivedriver-planning-with-adaptive-wo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# AdaptiveDriver

**AdaptiveDriver: Planning with Adaptive World Models for Autonomous Driving** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 397/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Planning with adaptive world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Planning with adaptive world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph TRN["训练 BehaviorNet §III"]
        A["nuPlan 训练日志"] --> B["网格搜索 IDM 参数 θ0..θ4<br/>使仿真位置贴合日志 Eq.1"]
        B --> C["对逐日志参数做 K-means 聚类<br/>K 取 16 个行为簇"]
        C --> D["BehaviorNet 分类训练<br/>K 路 softmax 损失"]
    end
    subgraph NET["BehaviorNet 结构 Fig.3"]
        N1["车道图经 GCN 提取地图特征"] --> N3["Agent-Map 特征融合"]
        N2["智能体过去轨迹特征"] --> N3
        N3 --> N4["MLP 输出 IDM 控制参数"]
    end
    subgraph PLN["规划 Fig.5"]
        E["自车历史 + 周围智能体历史 + 车道图"] --> F["BehaviorNet 预测各智能体 IDM 参数"]
        G["图搜索 找最近中心线"] --> H["生成多条轨迹提议<br/>IDM 变化纵向速度与横向偏移"]
        F --> I["反应式世界模型 rollout"]
        H --> I
        I --> J["按世界模型对每条提议打分<br/>执行得分最高者"]
    end
    D --> F
    NET -.结构.-> F
```

图依据：论文 §III / Fig.3、Fig.4、Fig.5、Eq.1（City-BehaviorNet 为按城市优化参数的变体，图中只画 Log-BehaviorNet）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 397/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2406.10714> |
| 代码/项目 | <https://arunbalajeev.github.io/world_models_planning/world_model_paper.html> |

## 核心机制（归纳）

### 策展导读要点

Planning with adaptive world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2406.10714) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「AdaptiveDriver」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：公开代码入口为非 GitHub 可直接克隆源码仓（`https://arunbalajeev.github.io/world_models_planning/world_model_paper.html`），未含可静态解析的独立训练/推理项目工程树。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2406_10714_adaptivedriver-planning-with-adaptive-wo.md`](../../sources/papers/sun_awesome_wm_2406_10714_adaptivedriver-planning-with-adaptive-wo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2406.10714>
- [arXiv PDF](https://arxiv.org/pdf/2406.10714)：已通读方法部分（实验与附录以略读为准）：§III Planning with an Ensemble of Models（PDM-C 局限、BehaviorNet、自适应行为参数学习、Log-BehaviorNet、规划架构）；§IV 实验以略读/未读为准

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2406.10714)
