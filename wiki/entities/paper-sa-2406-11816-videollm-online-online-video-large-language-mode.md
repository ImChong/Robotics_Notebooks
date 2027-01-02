---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2027-01-02
arxiv: "2406.11816"
venue: "CVPR 2024"
summary: "Online video LLM framework designed for streaming egocentric video input"
related:
  - ./vlx-flow.md
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2406_11816_videollm-online-online-video-large-langu.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
original: ../../sources/papers/sun_awesome_ego_2406_11816_videollm-online-online-video-large-langu.md
authors:
  - "Joya Chen"
  - "Zhaoyang Lv"
  - "Shiwei Wu"
  - "Kevin Qinghong Lin"
  - "Chenan Song"
  - "Difei Gao"
  - "Jia-Wei Liu"
  - "Ziteng Gao"
  - "Dongxing Mao"
  - "Mike Zheng Shou"
institutions: [nus, meta]
---

# VideoLLM-online

**VideoLLM-online: Online Video Large Language Model for Streaming Video** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 151/249** 篇，分组 **294 Real-time Streaming & Proactive Interaction**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2406.11816v1 作者元数据](https://arxiv.org/abs/2406.11816v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2406.11816v1) 中明确匹配的已注册机构：National University of Singapore、Meta。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Online video LLM framework designed for streaming egocentric video input

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- [VLX-Flow](./vlx-flow.md) 同样面向连续视频理解，采用视觉缓存与语义记忆。

- Online video LLM framework designed for streaming egocentric video input
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph DA["数据 §3.2"]
        A["在线标注<br/>Ego4D 叙述本身即流式"] --> C["视频流对话数据"]
        B["离线标注<br/>随机插入模板问题 + LLM 在关键时间点生成回复"] --> C
    end
    subgraph TRN["训练 §3.3"]
        C --> E["视频帧 2 FPS<br/>CLIP ViT-L 编码 + MLP 投影成帧 token"]
        E --> F["帧 token 与文本 token 按时间交错<br/>输入 Llama-2 或 Llama-3 + LoRA"]
        F --> G["LM loss + 流式 EOS 预测 loss<br/>无需回复的帧预测 EOS"]
    end
    subgraph INF["推理 §3.4"]
        H["逐帧输入视频流"] --> J["帧编码器与 LLM 并行<br/>FIFO 队列缓存帧 token"]
        J --> K["LLM 带连续 KV cache"]
        K --> L{"P of EOS 是否小于阈值 θ"}
        L -- 否 --> H
        L -- 是 --> M["解码回复"]
        M --> H
    end
    G -.训练好的模型.-> K
```

图依据：论文 §3.1–§3.4 / Fig.3、Fig.4、Fig.5、Eq.5（阈值判断的分支方向按 §3.4 Probability Correction 的文字表述）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 151/249 |
| 分组 | 294 Real-time Streaming & Proactive Interaction |
| 出处 | CVPR 2024 |
| 论文 | <https://arxiv.org/abs/2406.11816> |

## 核心机制（归纳）

### 策展导读要点

Online video LLM framework designed for streaming egocentric video input

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2406.11816) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **294 Real-time Streaming & Proactive Interaction** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「VideoLLM-online」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **294 Real-time Streaming & Proactive Interaction**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **流式 EOS 与帧缓冲显存预算**：依据 `arXiv:2406.11816`，VideoLLM-online 采用流式视觉帧编码加静默/主动回复触发目标，实现低延迟在线视频对话；面向长程第一视角视频需限制 KV cache 滑窗长度并校准主动插话阈值（清单未附带官方仓库）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2406.11816` 的论文实体节点，清单元数据未提供可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2406_11816_videollm-online-online-video-large-langu.md`](../../sources/papers/sun_awesome_ego_2406_11816_videollm-online-online-video-large-langu.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2406.11816>
- [arXiv PDF](https://arxiv.org/pdf/2406.11816)：已通读方法部分（实验与附录以略读为准）：§3.1 问题定义、§3.2 数据、§3.3 模型训练、§3.4 推理、§4.1 实现细节；§4 其余实验与附录以略读/未读为准


## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2406.11816)
