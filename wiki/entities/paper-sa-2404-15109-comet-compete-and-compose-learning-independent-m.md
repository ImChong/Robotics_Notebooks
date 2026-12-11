---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2404.15109"
venue: "arXiv 2024"
summary: "Learns independent mechanisms for modular world models via compete and compose."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2404_15109_comet-compete-and-compose-learning-indep.md
sources:
  - ../../sources/papers/sun_awesome_wm_2404_15109_comet-compete-and-compose-learning-indep.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# COMET

**COMET: Compete and Compose – Learning Independent Mechanisms for Modular World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 125/571** 篇，分组 **45 Object-Centric World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Learns independent mechanisms for modular world models via compete and compose.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Learns independent mechanisms for modular world models via compete and compose.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    X["观测序列 x_1:T 分解为对象槽 z^1 ... z^K"] --> PH1
    subgraph PH1["阶段一：Competition，多环境数据学习可复用机制"]
        A1["M 个独立前馈网络 f_mech^m"] --> A2["对每个对象，用全部 机制-上下文对 并行预测 Δz"]
        A2 --> A3["选预测误差最小的 机制-上下文对"]
        A3 --> A4["只更新胜者参数，促成机制专门化"]
    end
    PH1 --> MECH["训练好的机制集合"]
    MECH --> PH2
    N["新环境的少量观测序列"] --> PH2
    subgraph PH2["阶段二：Composition，适应新环境"]
        B1["用竞争损失找出每个对象每步的最优 机制-上下文对，作为标签"] --> B2["训练组合模块 f_comp：每个机制一个 f_conf MLP，softmax 分类"]
    end
    PH2 --> T["测试：选得分最高的 机制-上下文对，将上下文对象送入所选机制预测下一状态"]
```

图依据：论文 §3 / Fig.1、Fig.2、式 (1)-(4)。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 125/571 |
| 分组 | 45 Object-Centric World Models |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2404.15109> |

## 核心机制（归纳）

### 策展导读要点

Learns independent mechanisms for modular world models via compete and compose.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2404.15109) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **45 Object-Centric World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「COMET」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **45 Object-Centric World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2404.15109 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2404_15109_comet-compete-and-compose-learning-indep.md`](../../sources/papers/sun_awesome_wm_2404_15109_comet-compete-and-compose-learning-indep.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2404.15109>
- [arXiv PDF](https://arxiv.org/pdf/2404.15109)：已通读方法部分（§3 概述、§3.1 问题设定与架构、§3.2 竞争阶段、§3.3 组合阶段）与 Fig.1、Fig.2；实验与附录以略读为准

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2404.15109)
