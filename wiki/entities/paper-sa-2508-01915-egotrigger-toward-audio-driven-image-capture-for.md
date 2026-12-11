---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2508.01915"
venue: "IEEE TVCG 2025"
summary: "Audio-event triggered selective frame capture reducing total power consumption by 87%"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2508_01915_egotrigger-toward-audio-driven-image-cap.md
sources:
  - ../../sources/papers/sun_awesome_ego_2508_01915_egotrigger-toward-audio-driven-image-cap.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# EgoTrigger

**EgoTrigger: Toward Audio-Driven Image Capture for Human Memory Enhancement in All-Day Energy-Efficient Smart Glasses** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 224/249** 篇，分组 **Low-Power On-Device Perception**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Audio-event triggered selective frame capture reducing total power consumption by 87%

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Audio-event triggered selective frame capture reducing total power consumption by 87%
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["连续音频流 X（单声道，16 kHz，幅度归一化到 [-1, 1]）"] --> B["滑动窗口：窗长 wd=4 s，步长 wh=2 s，得到片段 xi"]
    B --> C["YAMNet 预训练嵌入 + 自定义密集层分类头 fθ（TFLite 部署）"]
    C --> D["softmax 输出手-物交互 HOI 后验 P(C1 | xi)"]
    D --> E{"触发控制策略"}
    E -->|"固定关闭时长"| F["P ≥ τ 则激活，保持 Tfixed（如 1 s）"]
    E -->|"滞回阈值"| G["OFF 时 P ≥ τon 转 ON，ON 时 P < τoff 转 OFF"]
    F --> H["激活区间 [tstart, tstop]：相机拍摄图像"]
    G --> H
    H --> I["仅保留激活区间内的图像，用于下游第一视角问答（评测时其余帧置黑）"]
```

图依据：论文 §3.1 EgoTrigger、§3.2 Implementation、§6.2 离线评测流程。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 224/249 |
| 分组 | Low-Power On-Device Perception |
| 出处 | IEEE TVCG 2025 |
| 论文 | <https://arxiv.org/abs/2508.01915> |

## 核心机制（归纳）

### 策展导读要点

Audio-event triggered selective frame capture reducing total power consumption by 87%

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2508.01915) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Low-Power On-Device Perception** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoTrigger」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Low-Power On-Device Perception**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2508.01915 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2508_01915_egotrigger-toward-audio-driven-image-cap.md`](../../sources/papers/sun_awesome_ego_2508_01915_egotrigger-toward-audio-driven-image-cap.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2508.01915>
- [arXiv PDF](https://arxiv.org/pdf/2508.01915)：已通读方法部分（实验与附录以略读为准）：§3 Our Approach（3.1–3.2）与 §6.2 的离线触发评测流程

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2508.01915)
