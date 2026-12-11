---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-12-10
arxiv: "2309.02423"
venue: "ICCV 2023"
summary: "Proposes a new framework as an infrastructure to advance Ego-HOI recognition by Probing, Curation and Adaption (EgoPCA)"
original: ../../sources/papers/sun_awesome_ego_2309_02423_egopca-a-new-framework-for-egocentric-ha.md
sources:
  - ../../sources/papers/sun_awesome_ego_2309_02423_egopca-a-new-framework-for-egocentric-ha.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
---

# EgoPCA

**EgoPCA: A New Framework for Egocentric Hand-Object Interaction Understanding** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 018/249** 篇，分组 **22 Hand-Object Interaction & Fine-grained Activity**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Proposes a new framework as an infrastructure to advance Ego-HOI recognition by Probing, Curation and Adaption (EgoPCA)

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Proposes a new framework as an infrastructure to advance Ego-HOI recognition by Probing, Curation and Adaption (EgoPCA)
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    DS["Ego-HOI 数据集<br/>EPIC-KITCHENS / EGTEA / Something-Else / Ego4D-AR"] --> PROBE["Probing: 视频属性分析<br/>语义/模糊度/手姿态/手与物体位置/相机运动"]
    PROBE --> SEL["ego 属性相似度 + KDE 视频选择算法"]
    SEL --> PRE["均衡预训练集 One4All-P"]
    SEL --> TEST["均衡测试集 One4All-T"]
    PRE --> BASE["One4All 基线模型 (类 CLIP)<br/>lite 网络(帧级) + heavy 网络(时空) + 文本网络"]
    BASE --> LOSS["KL 对比损失对齐视觉与文本<br/>+ SVSA 视角运动预测 + 反事实手状态约束"]
    LOSS --> PT["预训练 one-for-all 模型"]
    PT --> A4O["Adaption: All4One 定制<br/>数据集微调 + 基于属性的剪枝与补充样本"]
    A4O --> OUT["各数据集专用 Ego-HOI 模型"]
    TEST -.->|"评测"| PT
```

图依据：论文 §3（属性探测与选样）、§3.3-3.4（数据集构造）、§4.1 / Fig.11（One4All 基线）、§4.2（All4One）、Fig.1。

## 核心机制（归纳）

### 策展导读要点

Proposes a new framework as an infrastructure to advance Ego-HOI recognition by Probing, Curation and Adaption (EgoPCA)

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 018/249 |
| 分组 | 22 Hand-Object Interaction & Fine-grained Activity |
| 出处 | ICCV 2023 |
| 论文 | <https://arxiv.org/abs/2309.02423> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2309.02423) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **22 Hand-Object Interaction & Fine-grained Activity** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoPCA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **22 Hand-Object Interaction & Fine-grained Activity**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2309_02423_egopca-a-new-framework-for-egocentric-ha.md`](../../sources/papers/sun_awesome_ego_2309_02423_egopca-a-new-framework-for-egocentric-ha.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2309.02423>
- [arXiv PDF](https://arxiv.org/pdf/2309.02423)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 数据探测与构造、§4 方法（4.1 One4All、4.2 All4One）、§5.1-5.2 实验设置；结果表与附录略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2309.02423)
