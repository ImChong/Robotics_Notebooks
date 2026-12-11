---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2503.01584"
venue: "arXiv 2025"
summary: "Semantic exploration guided by foundation models to learn versatile world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2503_01584_sensei-semantic-exploration-guided-by-fo.md
sources:
  - ../../sources/papers/sun_awesome_wm_2503_01584_sensei-semantic-exploration-guided-by-fo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# SENSEI

**SENSEI: Semantic Exploration Guided by Foundation Models to Learn Versatile World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 267/571** 篇，分组 **73 Offline & Generalization**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Semantic exploration guided by foundation models to learn versatile world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Semantic exploration guided by foundation models to learn versatile world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  subgraph PRE["预训练: 奖励函数蒸馏 (VLM-MOTIF)"]
    IM["自监督探索数据中的观测对"] --> VLM["VLM (GPT-4) 比较哪张更有趣"]
    VLM --> PR["偏好数据集"]
    PR --> RP["交叉熵训练 → 语义奖励函数 Rψ"]
  end
  subgraph EXP["任务无关探索"]
    ENV["环境交互 (ot, at)"] --> RS["rsem = Rψ(ot)"]
    ENV --> WM["RSSM 世界模型 (DreamerV3), 重建 o, c, r 并预测 rsem"]
    RS --> WM
    WM --> ENS["N 个模型的集成, 预测下一随机状态"]
    ENS --> DIS["认知不确定性 rdis = 集成方差"]
    WM --> SEMH["预测语义有趣度 r̂sem"]
    SEMH --> SW["r̂sem ≥ 分位数 Qk ? β = βexplore : β = βgo"]
    SW --> EXR["rexpl = r̂sem + β · rdis"]
    DIS --> EXR
    EXR --> POL["DreamerV3 探索策略"]
    POL --> ENV
  end
  RP --> RS
```

图依据：论文 §2.1（Reward function distillation）、§2.2（World model）、§2.3（Exploration policy）与 Fig.1、Fig.2、Fig.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 267/571 |
| 分组 | 73 Offline & Generalization |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2503.01584> |
| 项目页 | <https://sites.google.com/view/sensei-paper> |

## 核心机制（归纳）

### 策展导读要点

Semantic exploration guided by foundation models to learn versatile world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.01584) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **73 Offline & Generalization** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「SENSEI」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **73 Offline & Generalization**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2503.01584 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2503_01584_sensei-semantic-exploration-guided-by-fo.md`](../../sources/papers/sun_awesome_wm_2503_01584_sensei-semantic-exploration-guided-by-fo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2503.01584>
- [arXiv PDF](https://arxiv.org/pdf/2503.01584)：已通读方法部分（实验与附录以略读为准）：§1 引言前部、§2 方法（2.1 奖励蒸馏、2.2 世界模型、2.3 探索策略）、§3 相关工作中集成不确定性一段；§4 实验与附录仅略读。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2503.01584)
