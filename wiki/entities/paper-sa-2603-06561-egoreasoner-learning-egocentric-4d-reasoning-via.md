---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2603.06561"
venue: "arXiv 2026"
summary: "A two-stage framework for egocentric 4D reasoning tasks featuring task-adaptive thinking templates and reward functions that improve performance on complex spatial and temporal reasoning challenges"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2603_06561_egoreasoner-learning-egocentric-4d-reaso.md
sources:
  - ../../sources/papers/sun_awesome_ego_2603_06561_egoreasoner-learning-egocentric-4d-reaso.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# EgoReasoner

**EgoReasoner: Learning Egocentric 4D Reasoning via Task-Adaptive Structured Thinking** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 181/249** 篇，分组 **Advanced Reasoning & Cutting-edge Advances**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

A two-stage framework for egocentric 4D reasoning tasks featuring task-adaptive thinking templates and reward functions that improve performance on complex spatial and temporal reasoning challenges

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- A two-stage framework for egocentric 4D reasoning tasks featuring task-adaptive thinking templates and reward functions that improve performance on complex spatial and temporal reasoning challenges
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph DATA["元数据驱动的数据构建（Ego-Exo4D 厨房子集）"]
        V["第一人称视频 + 旁白"] --> SG["空间定位：Detic 2D 掩码<br/>+ SLAM 标定 2D-3D 对齐 → 3D 物体定位"]
        V --> TA["时序语义对齐：Gemini 将旁白精炼为带时间戳的动作描述"]
        SG --> MF["元数据融合：时空匹配 → 4D Descriptions"]
        TA --> MF
        MF --> QA["Gemini 生成多跳 QA（2–5 分钟窗口、干扰项、帧复核、人工审核）"]
        MF --> COT["任务自适应思维模板 + Gemini 由答案“倒推”生成 CoT"]
    end
    QA --> SFT["阶段 I：结构化冷启动 SFT（4.3K QA）<br/>Qwen2.5-VL 输出 think 推理 + answer 答案"]
    COT --> SFT
    SFT -->|"作为参考模型 πref"| RFT["阶段 II：GRPO 强化微调（12K QA）<br/>每题采样 G 条推理轨迹，组内归一化优势 + KL 约束"]
    RFT --> RW["任务感知奖励：准确 + 实体/时间定位 + 逻辑（固定设施/时长与序列/角度）+ 格式<br/>正则解析推理轨迹，对照 4D Descriptions"]
    RW --> RFT
```

图依据：论文 §3.1–3.2 / Fig.2–4

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 181/249 |
| 分组 | Advanced Reasoning & Cutting-edge Advances |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2603.06561> |

## 核心机制（归纳）

### 策展导读要点

A two-stage framework for egocentric 4D reasoning tasks featuring task-adaptive thinking templates and reward functions that improve performance on complex spatial and temporal reasoning challenges

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.06561) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Advanced Reasoning & Cutting-edge Advances** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoReasoner」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Advanced Reasoning & Cutting-edge Advances**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2603.06561 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2603_06561_egoreasoner-learning-egocentric-4d-reaso.md`](../../sources/papers/sun_awesome_ego_2603_06561_egoreasoner-learning-egocentric-4d-reaso.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2603.06561>
- [arXiv PDF](https://arxiv.org/pdf/2603.06561)：已通读方法部分（实验与附录以略读为准）：§3（§3.1 元数据驱动 QA/CoT 生成、§3.2 两阶段优化与奖励设计）与 §4.1–4.2 实验设置

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2603.06561)
