---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2604.14268"
venue: "arXiv 2026"
summary: "Tencent Hunyuan's multi‑modal world model framework that accepts text, single‑/multi‑view images, and videos as input, and generates 3DGS scenes. It includes WorldLens, a high‑performance 3DGS rendering platform for inte"
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2604_14268_hy-world-2-0-a-multi-modal-world-model-f.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2604_14268_hy-world-2-0-a-multi-modal-world-model-f.md
---

# HY-World 2.0

**HY-World 2.0: A Multi-Modal World Model for Reconstructing, Generating, and Simulating 3D Worlds** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 019/571** 篇，分组 **111 General Simulation Platforms**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Tencent Hunyuan's multi‑modal world model framework that accepts text, single‑/multi‑view images, and videos as input, and generates 3DGS scenes. It includes WorldLens, a high‑performance 3DGS rendering platform for interactive exploration.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Tencent Hunyuan's multi‑modal world model framework that accepts text, single‑/multi‑view images, and videos as input, and generates 3DGS scenes. It includes WorldLens, a high‑performance 3DGS rendering platform for interactive exploration.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["输入：文本 / 单视图图像"]
    S1["阶段 I：Panorama Generation（HY-Pano 2.0，MMDiT，生成 360 度全景）"]
    S2["阶段 II：Trajectory Planning（场景解析：全景点云 / 网格 / 语义掩码 / NavMesh，WorldNav 规划五类相机轨迹）"]
    S3["阶段 III：World Expansion（WorldStereo 2.0：关键帧隐空间视频扩散 + 记忆库，沿轨迹生成关键帧）"]
    IN --> S1 --> S2 --> S3
    S1 -->|"全景点云 P_pan"| ALIGN
    subgraph S4["阶段 IV：World Composition"]
        WM["WorldMirror 2.0：以相机位姿为条件估计深度与法线"]
        ALIGN["深度对齐：以全景点云为引导，RANSAC 线性尺度/平移 + 离群修正"]
        PC["反投影并与 P_pan 合并、体素下采样：扩展点云"]
        GS["3DGS 优化（扩展点云初始化，MaskGaussian）"]
        WM --> ALIGN --> PC --> GS
    end
    S3 -->|"生成关键帧 + 相机参数"| WM
    GS --> OUT["输出：可导航的 3DGS 世界（WorldLens 渲染平台交互探索）"]
    REC["世界重建：多视图图像 / 视频输入"] -.->|"WorldMirror 2.0 前馈重建"| OUT
```

图依据：论文 Fig.2（四阶段架构）、§3–§5（全景、轨迹规划、世界扩展）与 §7（World Composition）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 019/571 |
| 分组 | 111 General Simulation Platforms |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2604.14268> |

## 核心机制（归纳）

### 策展导读要点

Tencent Hunyuan's multi‑modal world model framework that accepts text, single‑/multi‑view images, and videos as input, and generates 3DGS scenes. It includes WorldLens, a high‑performance 3DGS rendering platform for interactive exploration.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2604.14268) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **111 General Simulation Platforms** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「HY-World 2.0」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **111 General Simulation Platforms**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 官方仓拆分全景生成 `hyworld2/panogen/`（`pipeline.py`、`run_demo.sh`）、多视图 3DGS 生成与训练 `hyworld2/worldgen/`（`world_gs_trainer.py`、`traj_render.py`）与 `hyworld2/worldrecon/` 重建模块。

## 源码运行时序图

以下时序基于 `Tencent-Hunyuan/HY-World-2.0 @ df9988e` 中 `hyworld2/panogen/pipeline.py`、`hyworld2/worldgen/world_gs_trainer.py` 与 `hyworld2/worldgen/traj_render.py` 整理：

```mermaid
sequenceDiagram
    autonumber
    actor User as 开发者
    participant Pano as hyworld2/panogen/pipeline.py (HunyuanPanoPipeline)
    participant WGen as hyworld2/worldgen/world_gs_trainer.py
    participant Traj as hyworld2/worldgen/traj_generate.py & traj_render.py
    participant Recon as hyworld2/worldrecon/

    User->>Pano: 输入文本或单图启动 run_demo.sh
    Pano-->>User: 输出 360° 全景图与初始世界视图
    User->>Recon: 调用 WorldMirror 2.0 多视图重建三维几何
    User->>WGen: 使用 gsplat 训练与优化可导航 3D Gaussian 世界表示
    WGen->>Traj: 按生成相机轨迹渲染新视角漫游视频或导出 splats
```

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2604_14268_hy-world-2-0-a-multi-modal-world-model-f.md`](../../sources/papers/sun_awesome_wm_2604_14268_hy-world-2-0-a-multi-modal-world-model-f.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2604.14268>
- [arXiv PDF](https://arxiv.org/pdf/2604.14268)：已通读方法部分（实验与附录以略读为准）：§1–2 概览、§3 全景生成、§4 轨迹规划、§5 世界扩展（WorldStereo 2.0 概要）、§6 WorldMirror 2.0（概要）、§7 世界组合

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2604.14268)
