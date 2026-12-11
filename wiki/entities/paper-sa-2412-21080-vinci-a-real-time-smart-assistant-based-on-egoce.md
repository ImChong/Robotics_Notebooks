---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2412.21080"
venue: "ACM 2025"
summary: "Lightweight edge-deployable Ego-VLM for procedural assistant scenarios"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2412_21080_vinci-a-real-time-smart-assistant-based.md
sources:
  - ../../sources/papers/sun_awesome_ego_2412_21080_vinci-a-real-time-smart-assistant-based.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# Vinci

**Vinci: A Real-time Smart Assistant Based on Egocentric Vision-language Model for Portable Devices** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 145/249** 篇，分组 **293 Procedural Question Answering**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Lightweight edge-deployable Ego-VLM for procedural assistant scenarios

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Lightweight edge-deployable Ego-VLM for procedural assistant scenarios
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    CAM["相机（手机 / GoPro / 摄像头）经 RTMP 推流音视频"] --> BE["后端：接收流并检测唤醒词"]
    BE --> IP["输入处理：ASR 转写音频，视频与文本对齐"]
    IP --> VL["EgoVideo-VL：EgoVideo 视觉 token + LLM（InternLM-7B）"]
    MEM["Memory module：定期截取短视频片段，存带时间戳的文字描述"] -->|"提供历史上下文"| VL
    VL -->|"定期描述动作"| MEM
    VL -->|"文本回答"| BE
    VL -->|"判断需要演示：用户 query + 最近一帧"| GEN["Generation module：SEINE 微调，生成 2 秒演示视频"]
    VL -->|"需要参考视频：文本 query"| RET["Retrieval module：余弦相似度检索 HowTo100M，FAISS top-K，K=3"]
    GEN --> BE
    RET --> BE
    BE --> FE["前端：显示直播流与回复，TTS 转语音播放"]
```

图依据：论文 §3 Method（3.1 输入处理、3.2 EgoVideo-VL、3.3 记忆、3.4 生成、3.5 检索、3.6 系统集成）/ Fig.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 145/249 |
| 分组 | 293 Procedural Question Answering |
| 出处 | ACM 2025 |
| 论文 | <https://arxiv.org/abs/2412.21080> |

## 核心机制（归纳）

### 策展导读要点

Lightweight edge-deployable Ego-VLM for procedural assistant scenarios

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2412.21080) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **293 Procedural Question Answering** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Vinci」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **293 Procedural Question Answering**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2412.21080 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2412_21080_vinci-a-real-time-smart-assistant-based.md`](../../sources/papers/sun_awesome_ego_2412_21080_vinci-a-real-time-smart-assistant-based.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2412.21080>
- [arXiv PDF](https://arxiv.org/pdf/2412.21080)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3（3.1–3.6）

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2412.21080)
