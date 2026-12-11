---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2405.09111"
venue: "arXiv 2024"
code: https://github.com/ucd-dare/CarDreamer
summary: "Open-source learning platform for world model-based autonomous driving."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2405_09111_cardreamer-open-source-learning-platform.md
sources:
  - ../../sources/papers/sun_awesome_wm_2405_09111_cardreamer-open-source-learning-platform.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# CarDreamer

**CarDreamer: Open-Source Learning Platform for World Model based Autonomous Driving** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 403/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Open-source learning platform for world model-based autonomous driving.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Open-source learning platform for world model-based autonomous driving.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  subgraph TDS["任务开发套件 Task Development Suite"]
    A["World Manager：管理 CARLA actor 与交通流"]
    B["Observer：数据处理器 Camera / BEV / LiDAR / Radar 等"]
    C["Route Planners：随机 / 固定路径 / A* 固定终点"]
    V["可视化服务器（HTTP）"]
  end
  S["高保真模拟器 CARLA"] --> A
  A --> B
  B --> V
  subgraph TK["内置任务 Built-in Tasks"]
    T["任务实例：观测 + 奖励配置（可观测性/意图共享/难度）"]
  end
  B --> T
  C --> T
  T -->|"观测与奖励 (Gym 接口)"| W["世界模型骨干：DreamerV2 / DreamerV3 / Plan2Explore / 自定义"]
  W -->|动作| T
```

图依据：论文 §4.1–§4.4 / Fig.1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 403/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2405.09111> |
| 代码/项目 | <https://github.com/ucd-dare/CarDreamer> |

## 核心机制（归纳）

### 策展导读要点

Open-source learning platform for world model-based autonomous driving.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2405.09111) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「CarDreamer」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`ucd-dare/CarDreamer@1601324`）：** 仓内含 149 个源码/配置条目，关键入口为 `dreamerv2/run/eval_only.py`, `dreamerv2/run/train.py`, `dreamerv2/train.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `ucd-dare/CarDreamer@1601324`（149 个源码/配置条目；入口文件：`dreamerv2/run/eval_only.py`, `dreamerv2/run/train.py`, `dreamerv2/train.py`, `dreamerv3/embodied/run/eval_only.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "dreamerv2/run/eval_only.py (eval_only)"
    participant Runner as "dreamerv2/run/train.py (train)"
    participant Repo as "ucd-dare/CarDreamer Core"
    User->>Entry: 启动执行（sh the power of **imagination** and **generalization** of world ）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（dreamerv2/run/train.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `ucd-dare/CarDreamer`（commit `1601324`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2405_09111_cardreamer-open-source-learning-platform.md`](../../sources/papers/sun_awesome_wm_2405_09111_cardreamer-open-source-learning-platform.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2405.09111>
- [arXiv PDF](https://arxiv.org/pdf/2405.09111)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 背景、§4 架构与实现（4.1–4.4）；§5 实验为略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2405.09111)
