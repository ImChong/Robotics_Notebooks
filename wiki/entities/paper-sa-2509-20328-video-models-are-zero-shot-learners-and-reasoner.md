---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2509.20328"
venue: "arXiv 2025"
summary: "Veo-3 as zero-shot learners and reasoners."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2509_20328_video-models-are-zero-shot-learners-and.md
sources:
  - ../../sources/papers/sun_awesome_wm_2509_20328_video-models-are-zero-shot-learners-and.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Video models are zero-shot learners and reasoners

**Video models are zero-shot learners and reasoners** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 153/571** 篇，分组 **47 General Foundation World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Veo-3 as zero-shot learners and reasoners.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Veo-3 as zero-shot learners and reasoners.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    Q["研究问题：视频模型是否像 LLM 一样发展出通用视觉理解（zero-shot）"]
    Q --> M["§2 Methods：只做 prompting（不微调）——输入图像作首帧 + 文本指令，经 Vertex AI API 调用 Veo 2 / Veo 3，生成 16:9、720p、24 FPS、8 s 视频；API 带 LLM-based prompt rewriter，系统（rewriter + 视频生成器）视为单一黑箱"]
    M --> CTRL["对照：独立 LLM（Gemini 2.5 Pro）仅凭输入图像无法稳定解决关键任务（用于隔离视频模型的推理能力）"]
    M --> QUAL["§3 定性研究：覆盖 62 个任务，每个任务 prompt Veo 3 十二次，由作者判定成功率（粗略估计）"]
    QUAL --> H["四层能力层级：Perception → Modeling → Manipulation → Reasoning（Chain-of-frames, CoF）"]
    M --> QUANT["§4 定量研究：7 个任务"]
    QUANT --> QP["Perception：4.1 Edge detection、4.2 Segmentation"]
    QUANT --> QM["Manipulation：4.3 Object extraction、4.4 Image editing"]
    QUANT --> QR["Reasoning：4.5 Maze solving、4.6 Visual symmetry、4.7 Visual analogy completion"]
    QUANT --> METRIC["度量口径：best frame 与 last frame；pass@k（k 次尝试）；Veo 2 与 Veo 3 对比；适用处以 Nano Banana 为参考"]
    QUAL --> D["§5 Discussion"]
    METRIC --> D
```

图依据：实证研究设计图，论文 §2（Methods）、§3（定性，四层能力）、§4 开头（定量任务与 best/last frame 评估口径）、§5；不含任何结果数字。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 153/571 |
| 分组 | 47 General Foundation World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2509.20328> |
| 项目页 | <https://video-zero-shot.github.io/> |

## 核心机制（归纳）

### 策展导读要点

Veo-3 as zero-shot learners and reasoners.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2509.20328) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **47 General Foundation World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Video models are zero-shot learners and reasoners」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **47 General Foundation World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2509.20328 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2509_20328_video-models-are-zero-shot-learners-and.md`](../../sources/papers/sun_awesome_wm_2509_20328_video-models-are-zero-shot-learners-and.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2509.20328>
- [arXiv PDF](https://arxiv.org/pdf/2509.20328)：已通读摘要、§1、§2 Methods、§3 定性概述、§4 开头与各任务小节标题、§5 Discussion；§4 各任务细节、附录 A–D 略读或未读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2509.20328)
