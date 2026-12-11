---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2406.13945"
venue: "arXiv 2024"
code: https://github.com/tsinghua-fib-lab/CityBench
summary: "Evaluates LLMs as city-level world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2406_13945_citybench-evaluating-the-capabilities-of.md
sources:
  - ../../sources/papers/sun_awesome_wm_2406_13945_citybench-evaluating-the-capabilities-of.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# CityBench

**CityBench: Evaluating the Capabilities of Large Language Model as World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 059/571** 篇，分组 **41 Language-Based World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Evaluates LLMs as city-level world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Evaluates LLMs as city-level world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph CD["CityData 数据收集与整合"]
        A["地理空间数据 OSM<br/>规则建图工具重建车道与建筑连接"]
        B["城市视觉数据<br/>街景 + 卫星图"]
        C["人类活动数据<br/>Foursquare 签到 + 合成 OD 数据"]
    end
    A --> S["CitySimu 城市动态仿真<br/>环境 API / 仿真 API / 语言 API"]
    B --> S
    C --> S
    CD --> G["评测生成<br/>模板法 或 LLM VLM 辅助生成问题"]
    S --> G
    G --> Q["质量控制<br/>LLM 过滤与改写 / LLM VLM 代理执行验证 / 作者筛选改写"]
    Q -. 过滤过多则重新生成 .-> G
    Q --> T["CityBench 8 个城市任务<br/>感知理解类 + 决策类"]
```

图依据：论文 §2.1–§2.3.1 / Fig.1、Fig.2、Fig.3（本文是基准，此图为基准构建流程，不是被评测模型的方法）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 059/571 |
| 分组 | 41 Language-Based World Models |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2406.13945> |
| 代码/项目 | <https://github.com/tsinghua-fib-lab/CityBench> |

## 核心机制（归纳）

### 策展导读要点

Evaluates LLMs as city-level world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2406.13945) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **41 Language-Based World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「CityBench」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **41 Language-Based World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`tsinghua-fib-lab/CityBench@37f3b0b`）：** 仓内含 52 个源码/配置条目，关键入口为 `citybench/geoqa/run_eval.py`, `citybench/mobility_prediction/run_eval.py`, `citybench/mobility_prediction/run_parallel.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `tsinghua-fib-lab/CityBench@37f3b0b`（52 个源码/配置条目；入口文件：`citybench/geoqa/run_eval.py`, `citybench/mobility_prediction/run_eval.py`, `citybench/mobility_prediction/run_parallel.py`, `citybench/outdoor_navigation/eval.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "citybench/geoqa/run_eval.py (task_files_adaption, format_example"
    participant Runner as "citybench/mobility_prediction/run_eval.py (get_dataset, convert_"
    participant Repo as "tsinghua-fib-lab/CityBench Core"
    User->>Entry: 启动执行（bash py）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（citybench/mobility_prediction/run_eval.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `tsinghua-fib-lab/CityBench`（commit `37f3b0b`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2406_13945_citybench-evaluating-the-capabilities-of.md`](../../sources/papers/sun_awesome_wm_2406_13945_citybench-evaluating-the-capabilities-of.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2406.13945>
- [arXiv PDF](https://arxiv.org/pdf/2406.13945)：已通读方法部分（实验与附录以略读为准）：§1 引言概述、§2.1 CityData、§2.2 CitySimu、§2.3.1 基准构建流程、附录 A.2 质量控制；§3 实验以略读为准

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2406.13945)
