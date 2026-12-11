---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-10
arxiv: "2305.15260"
venue: "arXiv 2023"
summary: "Collaborative world models for offline visual RL."
original: ../../sources/papers/sun_awesome_wm_2305_15260_coworld-making-offline-rl-online-collabo.md
sources:
  - ../../sources/papers/sun_awesome_wm_2305_15260_coworld-making-offline-rl-online-collabo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
---

# CoWorld

**CoWorld: Making Offline RL Online: Collaborative World Models for Offline Visual RL** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 253/571** 篇，分组 **73 Offline & Generalization**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Collaborative world models for offline visual RL.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Collaborative world models for offline visual RL.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    PRE["预训练源域世界模型<br/>DreamerV2 + 状态对齐模块 g"] --> LOOP
    subgraph LOOP["迭代：离线 - 在线 - 离线"]
        direction TB
        subgraph A["A 离线到在线状态对齐"]
            A1["目标域离线数据 B_T 同时输入<br/>目标世界模型 M_ϕ 与源世界模型 M_ϕ'"] --> A2["最小化域对齐 KL<br/>以停梯度的源编码为目标<br/>并加世界模型自身损失"]
        end
        subgraph B["B 在线到离线奖励对齐"]
            B1["源 agent 在在线环境交互<br/>数据存入 B_S"] --> B2["用源模型处理目标轨迹<br/>重标注奖励 = 1 减 k 倍源预测 + k 倍真实目标奖励"]
            B2 --> B3["源奖励预测器用混合数据训练<br/>η 从 1 逐渐降到 0.1<br/>源 actor 与 critic 在想象中更新"]
        end
        subgraph C["C 在线到离线值约束"]
            C1["目标 agent 在目标世界模型中想象轨迹"] --> C2["目标 critic 损失 = 值回归<br/>+ α 倍对目标与停梯度源 critic 取最大值"]
            C2 --> C3["训练目标 actor"]
        end
        A --> C
        B --> C
    end
    LOOP --> RES["输出：目标域离线策略"]
```

图依据：论文 §3 Method（§3.1 状态对齐、§3.2 奖励对齐、§3.3 Min-Max 值约束）/ Fig.1、Algorithm 1

## 核心机制（归纳）

### 策展导读要点

Collaborative world models for offline visual RL.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 253/571 |
| 分组 | 73 Offline & Generalization |
| 出处 | arXiv 2023 |
| 论文 | <https://arxiv.org/abs/2305.15260> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2305.15260) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **73 Offline & Generalization** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「CoWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **73 Offline & Generalization**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2305_15260_coworld-making-offline-rl-online-collabo.md`](../../sources/papers/sun_awesome_wm_2305_15260_coworld-making-offline-rl-online-collabo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2305.15260>
- [arXiv PDF](https://arxiv.org/pdf/2305.15260)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 Problem Setup、§3 Method（含 Algorithm 1）；§4 实验与附录仅略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2305.15260)
