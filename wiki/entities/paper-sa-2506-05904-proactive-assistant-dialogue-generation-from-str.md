---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2506.05904"
venue: "EMNLP 2025"
summary: "Generates context-aware proactive assistant dialogues from streaming egocentric procedural videos"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2506_05904_proactive-assistant-dialogue-generation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2506_05904_proactive-assistant-dialogue-generation.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Proactive Assistant Dialogue Generation from Streaming Egocentric Videos

**Proactive Assistant Dialogue Generation from Streaming Egocentric Videos** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 149/249** 篇，分组 **294 Real-time Streaming & Proactive Interaction**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Generates context-aware proactive assistant dialogues from streaming egocentric procedural videos

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Generates context-aware proactive assistant dialogues from streaming egocentric procedural videos
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph 数据["ProAssist 数据构建 (LLaMA-3.1-70B)"]
        A["带时间戳动作标注的第一人称视频 (6 个公开数据集)"] --> B["任务目标与食谱生成"]
        B --> C["视频预过滤"]
        C --> D["多轮对话生成: no talk / talk some / talk more"]
        D --> E["对话标注: 助手意图, 响应类型, 进度摘要"]
        E --> F["自动质量评估与后过滤"]
        F --> G["ProAssist 数据集"]
    end
    subgraph 模型["流式助手模型 (基于 VideoLLM-Online)"]
        V["流式视频帧 + 可选用户话语"] --> EN["冻结图像编码器 + 可调 projector → 视觉 token"]
        EN --> L["LLM: 每帧在最后视觉 token 处决定说话或输出 EOS 沉默"]
        L --> TH["推理时按阈值 θ 判定是否说话并生成回复"]
        L --> NF["训练: Negative Frame Sub-sampling 缓解沉默帧占多数"]
        L --> IP["接近上下文上限: Iterative Progress Summarization 生成进度摘要"]
        IP -->|摘要写入新的 system prompt| L
    end
    G -.->|训练与评测数据| L
```

图依据：论文 §3.2 / Fig.2、§5.1-5.3 / Fig.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 149/249 |
| 分组 | 294 Real-time Streaming & Proactive Interaction |
| 出处 | EMNLP 2025 |
| 论文 | <https://arxiv.org/abs/2506.05904> |

## 核心机制（归纳）

### 策展导读要点

Generates context-aware proactive assistant dialogues from streaming egocentric procedural videos

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.05904) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **294 Real-time Streaming & Proactive Interaction** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Proactive Assistant Dialogue Generation from Streaming Egocentric Videos」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **294 Real-time Streaming & Proactive Interaction**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2506.05904 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2506_05904_proactive-assistant-dialogue-generation.md`](../../sources/papers/sun_awesome_ego_2506_05904_proactive-assistant-dialogue-generation.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2506.05904>
- [arXiv PDF](https://arxiv.org/pdf/2506.05904)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3 Problem Definition 与 ProAssist 数据集、§5 Proactive Assistant Dialogue Modeling、§6.1 实验设置

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2506.05904)
