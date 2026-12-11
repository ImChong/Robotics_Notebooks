---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2606.15859"
venue: "arXiv 2026"
summary: "An efficient egocentric perception system for embodied intelligence on smart AR glasses, leveraging gaze, pose, and inertial signals to infer user intent and retain only the most informative parts of perceptual input"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2606_14282_epic-a-system-framework-for-efficient-eg.md
sources:
  - ../../sources/papers/sun_awesome_ego_2606_14282_epic-a-system-framework-for-efficient-eg.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# EPIC

**EPIC: A System Framework for Efficient Egocentric Perception on Embodied AR Glasses** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 053/249** 篇，分组 **25 Gaze Attention & Intention Prediction**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

An efficient egocentric perception system for embodied intelligence on smart AR glasses, leveraging gaze, pose, and inertial signals to infer user intent and retain only the most informative parts of perceptual input

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- An efficient egocentric perception system for embodied intelligence on smart AR glasses, leveraging gaze, pose, and inertial signals to infer user intent and retain only the most informative parts of perceptual input
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  IN["AR 眼镜输入：视频帧 F_t + 注视 g_t + 位姿 U_t（IMU）"] --> FB{"Frame Bypass Check：F_ref 与 F_t 像素差 > γ ?"}
  FB -- "否，且旁路计数 c 未超阈值 θ" --> SKIP["跳过该帧（c 加 1）"]
  FB -- "是，或 c 超过 θ" --> SRD["SRD / HIR 模块：3 层 CNN 预测二值显著图 S_t，帧切分为 patch"]
  SRD --> TRD["TRD 模块：FastDepth 深度估计 → 用缓冲位姿 U_c 与当前位姿 U_t 重投影缓冲 patch → RGB 差 I_diff"]
  TRD --> CMP{"I_diff < τ ?"}
  CMP -- "是：冗余" --> POP["匹配缓冲项的 popularity P_c 加 1"]
  CMP -- "否，逐项比较仍无匹配" --> NEW["新建 DC 缓冲项，P_t 初始为 1"]
  NEW --> FULL{"DC 缓冲已满?"}
  FULL -- "是" --> EV["按 popularity 与显著度淘汰一项并写入主存储"]
  FULL -- "否" --> ST["保留在 DC 缓冲"]
  EV --> EFM["保留的 patch 供下游 embodied foundation model（如 Qwen2.5-VL）做第一人称视频理解"]
  ST --> EFM
```

图依据：论文 §3.1–3.5 / Fig.3（EPIC 算法）；Frame Bypass 在传感器内实现，见 §4.2 / Fig.5。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 053/249 |
| 分组 | 25 Gaze Attention & Intention Prediction |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.15859> |

## 核心机制（归纳）

### 策展导读要点

An efficient egocentric perception system for embodied intelligence on smart AR glasses, leveraging gaze, pose, and inertial signals to infer user intent and retain only the most informative parts of perceptual input

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.15859) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **25 Gaze Attention & Intention Prediction** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EPIC」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **25 Gaze Attention & Intention Prediction**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2606.15859 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2606_14282_epic-a-system-framework-for-efficient-eg.md`](../../sources/papers/sun_awesome_ego_2606_14282_epic-a-system-framework-for-efficient-eg.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2606.15859>
- 编号核对（2026-11-02）：上游清单登记的 2606.14282 经 arXiv 官方记录核对为《Characterization of white-light enhancements under umbral conditions in one-dimensional simulations of solar flares》，与本页论文不符；已更正为 2606.15859《EPIC: A System Framework for Efficient Egocentric Perception on Embodied AR Glasses》。
- [arXiv PDF](https://arxiv.org/pdf/2606.15859)：已通读方法部分（实验与附录以略读为准）：摘要、§1 引言、§2 背景、§3 EPIC 算法、§4 硬件系统（§4.1–4.2）、§5 评测设定

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2606.15859)
