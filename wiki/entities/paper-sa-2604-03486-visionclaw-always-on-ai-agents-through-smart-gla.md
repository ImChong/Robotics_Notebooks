---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2027-01-02
arxiv: "2604.03486"
venue: "arXiv 2026"
summary: "Persistent background wearable agent enabling hands-free multi-scenario task execution"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2604_03486_visionclaw-always-on-ai-agents-through-s.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
original: ../../sources/papers/sun_awesome_ego_2604_03486_visionclaw-always-on-ai-agents-through-s.md
authors:
  - "Xiaoan Liu"
  - "DaeHo Lee"
  - "Eric J Gonzalez"
  - "Mar Gonzalez-Franco"
  - "Ryo Suzuki"
---

# VisionClaw

**VisionClaw: Always-On AI Agents Through Smart Glasses** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 229/249** 篇，分组 **Natural Wearable Human-Computer Interaction**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2604.03486v2 作者元数据](https://arxiv.org/abs/2604.03486v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Persistent background wearable agent enabling hands-free multi-scenario task execution

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Persistent background wearable agent enabling hands-free multi-scenario task execution
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
    G["Meta Ray-Ban 眼镜<br/>麦克风 + 摄像头"] --> P["手机 App（DAT SDK）<br/>视频降至约 1 fps 并压为 JPEG，音频 16 kHz PCM"]
    P -->|"持久 WebSocket"| M["Gemini Live API<br/>gemini-2.5-flash-native-audio-preview"]
    M -->|"直接回答"| A["语音播放（24 kHz PCM）"]
    M -->|"function / tool call"| R["ToolCallRouter → OpenClawBridge"]
    R -->|"HTTP POST"| O["OpenClaw 网关<br/>浏览器 / 邮件 / 日历 / 记忆等 skills"]
    O -->|"执行结果"| R
    R -->|"tool response"| M
```

图依据：论文 §3.1–3.4、§4.1–4.4 / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 229/249 |
| 分组 | Natural Wearable Human-Computer Interaction |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2604.03486> |

## 核心机制（归纳）

### 策展导读要点

Persistent background wearable agent enabling hands-free multi-scenario task execution

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2604.03486) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Natural Wearable Human-Computer Interaction** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「VisionClaw」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Natural Wearable Human-Computer Interaction**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 官方仓面向 Meta Ray-Ban 智能眼镜（iOS/Android）与 Gemini Live API 实时连接，配合 `agent/main.py` 与 `gateway/src/apps.ts` 接入 OpenClaw 外部工具网关（~1 fps 视频帧 + 双向 PCM 音频流）。

## 源码运行时序图

以下时序基于 `Intent-Lab/VisionClaw @ 3f39807` 的 README、移动端采样链路、`agent/main.py` 及 `gateway/src/apps.ts` 整理：

```mermaid
sequenceDiagram
    autonumber
    actor User as 佩戴者
    participant App as iOS/Android 客户端 (Wearables DAT SDK)
    participant Gemini as Gemini Live API (WebSocket)
    participant GW as OpenClaw Gateway (gateway/src/apps.ts & agent/main.py)

    User->>App: 唤醒智能眼镜语音指令与视频采集
    App->>Gemini: 上行 ~1 fps JPEG 视频帧与 16 kHz PCM 音频
    Gemini-->>App: 下行 24 kHz PCM 语音回复或工具调用请求
    opt 触发外部技能执行
        App->>GW: 转发 tool call 至 OpenClaw Gateway
        GW-->>App: 执行外部工具并将结构化结果回传 App/Gemini
    end
```

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2604_03486_visionclaw-always-on-ai-agents-through-s.md`](../../sources/papers/sun_awesome_ego_2604_03486_visionclaw-always-on-ai-agents-through-s.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2604.03486>
- [arXiv PDF](https://arxiv.org/pdf/2604.03486)：已通读方法部分（实验与附录以略读为准）：摘要、§3 System Design（3.1–3.4）、§4 Implementation（4.1–4.4）、§5.1 用户研究设置

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2604.03486)
