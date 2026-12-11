---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2505.10819"
venue: "arXiv 2025"
summary: "Compositional world modeling with products of programmatic experts."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2505_10819_poe-world-compositional-world-modeling-w.md
sources:
  - ../../sources/papers/sun_awesome_wm_2505_10819_poe-world-compositional-world-modeling-w.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# PoE-World

**PoE-World: Compositional World Modeling with Products of Programmatic Experts** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 139/571** 篇，分组 **46 Symbolic & Neuro-Symbolic World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Compositional world modeling with products of programmatic experts.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Compositional world modeling with products of programmatic experts.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["短演示轨迹 D（不足 1 分钟，符号化物体观测）"] --> B["LLM 合成 Python 程序专家 p_i（Step 1）"]
    B --> C["梯度优化专家权重 θ，L-BFGS（Step 2）"]
    C --> D["剔除权重低于阈值 δ 的专家（Step 3）"]
    D --> E["PoE-World：指数加权专家乘积 + 硬约束 c_j"]
    E --> F["作为模拟器：先做 RL 预训练，再继续 RL"]
    E --> G["前瞻规划：分层规划器（物体接触抽象图 + 低层规划）"]
    F --> H["PoE-World + Planner 智能体"]
    G --> H
    H --> I["与环境交互，收集新轨迹"]
    I -->|"Step 4：轨迹更新后重复 Step 1-3"| B
```

图依据：论文 §3.1–3.3 / Fig.1、Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 139/571 |
| 分组 | 46 Symbolic & Neuro-Symbolic World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2505.10819> |
| 项目页 | <https://topwasu.github.io/poe-world> |

## 核心机制（归纳）

### 策展导读要点

Compositional world modeling with products of programmatic experts.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.10819) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **46 Symbolic & Neuro-Symbolic World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「PoE-World」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **46 Symbolic & Neuro-Symbolic World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2505.10819 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2505_10819_poe-world-compositional-world-modeling-w.md`](../../sources/papers/sun_awesome_wm_2505_10819_poe-world-compositional-world-modeling-w.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2505.10819>
- [arXiv PDF](https://arxiv.org/pdf/2505.10819)：已通读方法部分（实验与附录以略读为准）：§1 引言；§2 背景；§3 PoE-World 表示、学习与使用（含 Fig.1–3）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2505.10819)
