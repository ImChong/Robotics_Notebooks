---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-12-10
arxiv: "2307.05463"
venue: "ICCV 2023"
summary: "Improved VLP with backbone-level fusion architecture"
original: ../../sources/papers/sun_awesome_ego_2307_05463_egovlpv2-egocentric-video-language-pre-t.md
sources:
  - ../../sources/papers/sun_awesome_ego_2307_05463_egovlpv2-egocentric-video-language-pre-t.md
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

# EgoVLPv2

**EgoVLPv2: Egocentric Video-Language Pre-training with Fusion in the Backbone** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 235/249** 篇，分组 **Pre-trained Foundation Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Improved VLP with backbone-level fusion architecture

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Improved VLP with backbone-level fusion architecture
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    BB["视频骨干 TimeSformer 与文本骨干 RoBERTa"] --> FUS["Fusion in the Backbone<br/>仅在顶部 M 层、space-time attention 或 self-attention 之后<br/>插入 gated cross-attention，门控 α 初始化为 0"]
    FUS --> M0
    FUS --> M1
    subgraph M0["双编码器模式 α = 0"]
        N["EgoNCE 损失<br/>共享名词或动词的样本视为正例<br/>每批加入 N 个视觉相似视频作负例"]
    end
    subgraph M1["融合编码器模式 α 不为 0"]
        ML["MLM 损失<br/>随机遮蔽 15% 文本 token"]
        VT["VTM 损失<br/>视频文本是否匹配的二分类<br/>用 EgoNCE 相似度采样 hard negative"]
    end
    M0 --> TOT
    M1 --> TOT["L_total = 1 减 γ 减 δ 倍 EgoNCE + γ 倍 MLM + δ 倍 VTM<br/>端到端反向传播"]
    TOT --> DS
    subgraph DS["下游适配"]
        direction LR
        D1["检索：双编码器余弦相似度<br/>或融合编码器 + VTM 头，可集成"]
        D2["grounding 与 VQA：单模态关掉 cross-attention<br/>文本引导与 VQA 用融合编码器"]
        D3["长视频摘要：前 N-M 层提取 5 秒片段特征<br/>KTS 分段，顶部 M 融合层 + 单层 transformer"]
    end
```

图依据：论文 §3.1 Fusion in the Backbone、§3.2 Pre-training Objectives、§3.3 Adaptation to Downstream Tasks / Fig.3、Fig.4

## 核心机制（归纳）

### 策展导读要点

Improved VLP with backbone-level fusion architecture

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 235/249 |
| 分组 | Pre-trained Foundation Models |
| 出处 | ICCV 2023 |
| 论文 | <https://arxiv.org/abs/2307.05463> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2307.05463) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Pre-trained Foundation Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoVLPv2」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Pre-trained Foundation Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/sun_awesome_ego_2307_05463_egovlpv2-egocentric-video-language-pre-t.md`](../../sources/papers/sun_awesome_ego_2307_05463_egovlpv2-egocentric-video-language-pre-t.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2307.05463>
- [arXiv PDF](https://arxiv.org/pdf/2307.05463)：已通读方法部分（实验与附录以略读为准）：§3 EgoVLPv2（§3.1 骨干内融合、§3.2 预训练目标、§3.3 下游适配）；§4 实验与附录仅略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2307.05463)
