---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2506.21080"
venue: "ICCV 2025"
summary: "A framework that adaptively performs cross-modal distillation and policy learning to enable efficient inference across different egocentric perception tasks, including egocentric action recognition, active speaker locali"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2506_21080_egoadapt-adaptive-multisensory-distillat.md
sources:
  - ../../sources/papers/sun_awesome_ego_2506_21080_egoadapt-adaptive-multisensory-distillat.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# EgoAdapt

**EgoAdapt: Adaptive Multisensory Distillation and Policy Learning for Efficient Egocentric Perception** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 233/249** 篇，分组 **Pre-trained Foundation Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

A framework that adaptively performs cross-modal distillation and policy learning to enable efficient inference across different egocentric perception tasks, including egocentric action recognition, active speaker localization, and behavior anticipation. Reduces GMACs by up to 89.09%, parameters up to 82.02%, and en...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- A framework that adaptively performs cross-modal distillation and policy learning to enable efficient inference across different egocentric perception tasks, including egocentric action recognition, active speaker localization, and behavior anticipation. Reduces GMACs by up to 89.09%, parameters up to 82.02%, and en...
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["可穿戴多传感器输入\n视频帧 I / 多通道音频 A / 行为数据 B（头姿、注视等）"] --> POL["策略模块 TeMPLe（Π）\n模态特定轻量特征提取器 + LSTM\nGumbel-Softmax 采样离散决策"]
    POL -->|"ASL / 行为预测：选择启用的模态与音频通道"| SEL["被选中的输入"]
    POL -->|"动作识别：音频预览定位显著区域，每段只选一帧"| SEL
    SEL --> ENC["轻量编码器 fI / fA / fB → 融合网络 ξ"]
    ENC --> STU["蒸馏模块 CFD（Φ，学生）\n全连接层输出类别 logits"]
    T["教师模型 Ω（视频）"] --> LD["蒸馏损失 L_Φ = α·L_KD + (1-α)·L_GT + β·L1"]
    STU --> LD
    STU --> OUT["任务输出\n动作识别 / 主动说话人定位 / 行为预测"]
    POL --> LP["策略目标：任务损失 + 各模态使用代价 λk·Ck"]
    LD --> JT["联合训练 L_Θ = η1·L_Π + η2·L_Φ\n阶段1关闭策略模块；最终阶段联合微调 Π 与 Φ"]
    LP --> JT
```

图依据：论文 §3.1–3.4 / Fig.2。训练阶段只画 Fig.2 图注与 §3.4 明确的“阶段1关闭策略模块、最终阶段联合微调”。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 233/249 |
| 分组 | Pre-trained Foundation Models |
| 出处 | ICCV 2025 |
| 论文 | <https://arxiv.org/abs/2506.21080> |

## 核心机制（归纳）

### 策展导读要点

A framework that adaptively performs cross-modal distillation and policy learning to enable efficient inference across different egocentric perception tasks, including egocentric action recognition, active speaker localization, and behavior anticipation. Reduces GMACs by up to 89.09%, parameters up to 82.02%, and en...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.21080) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Pre-trained Foundation Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoAdapt」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Pre-trained Foundation Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2506.21080 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2506_21080_egoadapt-adaptive-multisensory-distillat.md`](../../sources/papers/sun_awesome_ego_2506_21080_egoadapt-adaptive-multisensory-distillat.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2506.21080>
- [arXiv PDF](https://arxiv.org/pdf/2506.21080)：已通读方法部分（实验与附录以略读为准）：§3.1–3.4 方法（含 Fig.2、式 1–13）、§4 的任务/基线设定，附录 B 的模型细节部分

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2506.21080)
