---
type: entity
tags:
- paper
- awesome-egocentric-vision
- sun254667-ego
status: complete
updated: 2026-10-06
arxiv: '2503.03803'
summary: 策展清单收录条目；细节以原文 PDF / 项目页为准。
related:
- ../entities/awesome-egocentric-vision.md
- ../overview/sun-awesome-ego-technology-map.md
- ../methods/vla.md
- ../methods/imitation-learning.md
- ../tasks/manipulation.md
- ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2503_03803_egolife.md
sources:
- ../../sources/papers/sun_awesome_ego_2503_03803_egolife.md
- ../../sources/papers/sun_awesome_ego_catalog.md
- ../../sources/repos/awesome-egocentric-vision.md
- ../../sources/papers/sun_awesome_ego_noarxiv_138_egolife-towards-egocentric-life-assistan.md
project_id: sa-2503-03803-egolife
venue: CVPR 2025
---

# EgoLife

**EgoLife** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 223/249** 篇，分组 **Long Video & Episodic Memory Datasets**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

策展清单收录条目；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- 策展清单收录条目；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 223/249 |
| 分组 | Long Video & Episodic Memory Datasets |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2503.03803> |

## 核心机制（归纳）

### 策展导读要点

> 注：以下机制基于通读 [arXiv:2503.03803 HTML 原文](https://arxiv.org/abs/2503.03803)（§4 EgoButler）核对补充：EgoButler 由 **System-I（EgoGPT）** 与 **System-II（EgoRAG）** 协同组成。EgoGPT（基于 LLaVA-OneVision 接入 Whisper 音频投影，经 EgoIT-99K 与 Day-1 个性化微调）以 30 秒片段为单位连续生成音视频字幕并支持感知问答；EgoRAG 将连续字幕聚合为日/小时层级记忆库，在长时序问答时先粗定位时间窗再按视觉-文本相关度检索 Top-K 片段线索交由大模型作答。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

### 方法流程图（基于 arXiv:2503.03803 §4 EgoButler）

```mermaid
flowchart LR
  CLIP["30s 第一人称音视频流"] --> SYS1["System-I: EgoGPT 连续多模态字幕与片段理解"]
  SYS1 --> MEM["EgoRAG 记忆库构建 (片段特征 + 小时/天层级摘要)"]
  Q["用户长时序问题 (EgoLifeQA)"] --> WIN["层级检索: 粗定位天/小时时间窗"]
  MEM --> WIN
  WIN --> TOPK["细粒度视觉-文本相关度筛选 Top-K 线索"]
  TOPK --> ANS["送入 EgoGPT / LLM 生成个性化上下文回答"]
```

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.03803) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Long Video & Episodic Memory Datasets** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoLife」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Long Video & Episodic Memory Datasets**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2503.03803 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

- [imitation-learning](../methods/imitation-learning.md)
- [teleoperation](../tasks/teleoperation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2503_03803_egolife.md`](../../sources/papers/sun_awesome_ego_2503_03803_egolife.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2503.03803>

- [`sources/papers/sun_awesome_ego_noarxiv_138_egolife-towards-egocentric-life-assistan.md`](../../sources/papers/sun_awesome_ego_noarxiv_138_egolife-towards-egocentric-life-assistan.md) — 本条目策展摘录
- 论文：<https://openaccess.thecvf.com/content/CVPR2025/html/EgoLife_Towards_Egocentric_Life_Assistant_CVPR_2025_paper.html>

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2503.03803)

- [原文](https://openaccess.thecvf.com/content/CVPR2025/html/EgoLife_Towards_Egocentric_Life_Assistant_CVPR_2025_paper.html)
