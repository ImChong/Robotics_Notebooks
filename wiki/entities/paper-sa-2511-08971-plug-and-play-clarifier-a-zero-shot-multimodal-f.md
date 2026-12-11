---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2511.08971"
venue: "AAAI 2026"
summary: "Zero-shot intent resolution framework boosting wearable instruction execution accuracy from 58% to 87%"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2511_08971_plug-and-play-clarifier-a-zero-shot-mult.md
sources:
  - ../../sources/papers/sun_awesome_ego_2511_08971_plug-and-play-clarifier-a-zero-shot-mult.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Plug-and-Play Clarifier

**Plug-and-Play Clarifier: A Zero-Shot Multimodal Framework for Egocentric Intent Disambiguation** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 228/249** 篇，分组 **Natural Wearable Human-Computer Interaction**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Zero-shot intent resolution framework boosting wearable instruction execution accuracy from 58% to 87%

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Zero-shot intent resolution framework boosting wearable instruction execution accuracy from 58% to 87%
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    Q["用户第一人称查询（语言 + 图像）"] --> R{"歧义类型"}
    R -->|"语义歧义（如“a good gift”）"| T1["Analyze：识别已知 Kt 与缺失信息 Mt"]
    T1 --> T2["按优先级选最高优先级缺失项 m*"]
    T2 --> T3["LLM 生成提问 Qt，用户回答 At 并入历史 Ht+1"]
    T3 --> T4{"仍有高优先级缺失？"}
    T4 -->|"是"| T1
    T4 -->|"否"| T5["LLM 基于完整历史生成结构化意图摘要"]
    R -->|"视觉歧义（视角不清）"| V1["VLM 零样本提取目标类别 c"]
    V1 --> V2["开集检测器定位，得到框 B"]
    V2 --> V3["评估构图（面积范围、边缘裁切）与清晰度 Sclarity"]
    V3 --> V4{"构图差或低于 τblur？"}
    V4 -->|"是"| V5["给用户纠正提示，重新取景"]
    V5 --> V2
    V4 -->|"否"| V6["高质量图像进入下游任务"]
    R -->|"指代歧义（指向手势“this”）"| C1["手部分割 + 单目深度估计"]
    C1 --> C2["指尖/指根关键点反投影为 3D 指向射线"]
    C2 --> C3["射线投射求与场景深度的交点 Pintersect"]
    C3 --> C4["深度自适应 ROI + 含手的上下文裁剪"]
    C4 --> C5["裁剪图与查询送入 VLM 解释"]
```

图依据：论文 Fig. 2（总览）、Fig. 3（视觉澄清）、Fig. 4（跨模态指代）及 Methodology 各小节。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 228/249 |
| 分组 | Natural Wearable Human-Computer Interaction |
| 出处 | AAAI 2026 |
| 论文 | <https://arxiv.org/abs/2511.08971> |

## 核心机制（归纳）

### 策展导读要点

Zero-shot intent resolution framework boosting wearable instruction execution accuracy from 58% to 87%

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2511.08971) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Natural Wearable Human-Computer Interaction** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Plug-and-Play Clarifier」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Natural Wearable Human-Computer Interaction**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2511.08971 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2511_08971_plug-and-play-clarifier-a-zero-shot-mult.md`](../../sources/papers/sun_awesome_ego_2511_08971_plug-and-play-clarifier-a-zero-shot-mult.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2511.08971>
- [arXiv PDF](https://arxiv.org/pdf/2511.08971)：已通读方法部分（实验与附录以略读为准）：Methodology（文本 / 视觉 / 跨模态指代澄清）、Experimental Setup、Fig. 2–4

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2511.08971)
