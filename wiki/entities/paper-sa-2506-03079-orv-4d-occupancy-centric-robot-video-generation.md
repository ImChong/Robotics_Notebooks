---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2506.03079"
venue: "arXiv 2025"
code: https://github.com/OrangeSodahub/ORV
summary: "4D occupancy-centric robot video generation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2506_03079_orv-4d-occupancy-centric-robot-video-gen.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_03079_orv-4d-occupancy-centric-robot-video-gen.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# ORV

**ORV: 4D Occupancy-centric Robot Video Generation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 312/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

4D occupancy-centric robot video generation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- 4D occupancy-centric robot video generation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph DATA["训练数据构建（4D occupancy 数据集）"]
        D1["BridgeData V2 / DROID / RT-1 原始视频"] --> D2["VLM 标注 + K-means 聚类，构建语义空间"]
        D1 --> D3["MonST3R 重建稀疏 4D 点 → NKSR 稠密化 → 体素化"]
        D2 --> D4["Grounding DINO + SAM2 实例追踪，映射到语义"]
        D3 --> D5["按体素多数投票赋予语义，得到语义 4D occupancy"]
        D4 --> D5
        D5 --> D6["Occ2GS：每个体素放高斯，渲染 OccMap"]
        D6 --> D7["RAFT 过滤帧间一致性差的数据"]
    end
    D7 --> V["occupancy 视觉条件 C"]
    A["7-DoF 动作序列 A（真实数据或 ManiSkill 等模拟器）"] --> P["补零占位并按 chunk 经 MLP 编码为 token"]
    P --> M["Action Expert AdaLN 调制 DiT 视频 latent"]
    V --> E["编码 MLP + zero-initialized 投影，加到输入噪声"]
    E --> G["CogVideoX-2B DiT（两阶段 SFT）"]
    M --> G
    G --> O["机器人操作视频"]
    G -.-> MV["ORV-MV：额外 view attention，多视角一致"]
    G -.-> S2R["ORV-S2R：模拟器 occupancy 条件生成真实感视频"]
    O --> DS["下游：视觉规划 VP2、策略学习数据增强"]
```

图依据：论文 §3.2（含 3.2.1 ORV-MV、3.2.2 ORV-S2R）/ §3.3 / Fig. 3 / Fig. 4 / Fig. 5 / Fig. 6(a)

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 312/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.03079> |
| 代码/项目 | <https://github.com/OrangeSodahub/ORV> |

## 核心机制（归纳）

### 策展导读要点

4D occupancy-centric robot video generation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.03079) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「ORV」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`OrangeSodahub/ORV@6df595c`）：** 仓内含 348 个源码/配置条目，关键入口为 `orv/ops/diff-gaussian-rasterization/setup.py`, `orv/pipeline/evaluation_control_to_video.py`, `orv/pipeline/inference_control_to_video.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `OrangeSodahub/ORV@6df595c`（348 个源码/配置条目；入口文件：`orv/ops/diff-gaussian-rasterization/setup.py`, `orv/pipeline/evaluation_control_to_video.py`, `orv/pipeline/inference_control_to_video.py`, `orv/pipeline/train_cogvideox_control_to_video_sft.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "orv/pipeline/train_cogvideox_control_to_video_sft.py (log_valida"
    participant Runner as "orv/pipeline/evaluation_control_to_video.py (serialize_artifacts"
    participant Repo as "OrangeSodahub/ORV Core"
    User->>Entry: 启动执行（bash git --recurse-submodules clone https://github.com/OrangeSod）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（orv/pipeline/evaluation_control_to_video.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `OrangeSodahub/ORV`（commit `6df595c`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2506_03079_orv-4d-occupancy-centric-robot-video-gen.md`](../../sources/papers/sun_awesome_wm_2506_03079_orv-4d-occupancy-centric-robot-video-gen.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.03079>
- [arXiv PDF](https://arxiv.org/pdf/2506.03079)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3.1–3.3 方法与数据集构建；§4 实验仅略读（Tab. 1–4）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.03079)
