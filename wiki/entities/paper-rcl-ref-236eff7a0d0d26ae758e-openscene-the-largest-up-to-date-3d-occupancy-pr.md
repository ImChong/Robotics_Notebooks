---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2026-12-10
venue: "2023"
code: "https://github.com/OpenDriveLab/OpenScene"
summary: "RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_ref_236eff7a0d0d26ae758e_openscene-the-largest-up-to-date-3d-occu.md
sources:
  - ../../sources/papers/rcl_awesome_wam_ref_236eff7a0d0d26ae758e_openscene-the-largest-up-to-date-3d-occu.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
---

# OpenScene

**OpenScene: The Largest Up-to-Date 3D Occupancy Prediction Benchmark in Autonomous Driving** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 117/564** 篇，分组 **Datasets**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

### 清单定位与阅读导航

```mermaid
flowchart LR
  LIST["RCL Awesome WAM (117/564)<br/>分组: Datasets<br/>自动驾驶感知数据 · 三维占据与场景流数据 · 基准与评测协议 · 不适用"] --> NODE["OpenScene<br/>(2023)<br/>(清单索引 · 细节以原文为准)"]
  NODE --> MAP["RCL WAM 技术地图"]
  NODE --> REL["WAM / 生成式世界模型"]
  NODE --> ORIG["原文 / 项目页<br/>(方法与实验核对入口)"]
```

## 工程实践

### 源码运行时序图

官方仓库 `OpenDriveLab/OpenScene` 提供基准运行与评测脚本 `DriveEngine/tools/train.py`、`DriveEngine/tools/dist_train.sh` 与 `DriveEngine/tools/fp16/train.py`（检出入口符号 `parse_args`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as DriveEngine/tools/train.py
    participant HARN as DriveEngine/tools/dist_train.sh
    participant AGT as DriveEngine/tools/fp16/train.py
    participant MET as mmcv
    RUN->>HARN: Load benchmark manifest and task suite via parse_args
    HARN->>AGT: Dispatch task observation and query CoreModule
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 117/564 |
| 分组 | Datasets |
| 出处 | 2023 |
| 论文 | <https://github.com/OpenDriveLab/OpenScene> |
| 代码/项目 | <https://github.com/OpenDriveLab/OpenScene> |
| 子类 / 象限 | 自动驾驶感知数据 · 三维占据与场景流数据 · 基准与评测协议 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://github.com/OpenDriveLab/OpenScene) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Datasets** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「OpenScene」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Datasets**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_ref_236eff7a0d0d26ae758e_openscene-the-largest-up-to-date-3d-occu.md`](../../sources/papers/rcl_awesome_wam_ref_236eff7a0d0d26ae758e_openscene-the-largest-up-to-date-3d-occu.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://github.com/OpenDriveLab/OpenScene>

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://github.com/OpenDriveLab/OpenScene)
