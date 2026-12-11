---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2510.02356"
venue: "arXiv 2025"
summary: "Introduces a comprehensive evaluation benchmark designed to quantify the physical-world privacy awareness of LLM-powered embodied agents"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2510_02356_eaprivacy-benchmarking-physical-world-pr.md
sources:
  - ../../sources/papers/sun_awesome_ego_2510_02356_eaprivacy-benchmarking-physical-world-pr.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# EAPrivacy

**EAPrivacy: Benchmarking Physical-World Privacy Awareness of LLM-Powered Agents** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 001/249** 篇，分组 **2101 Privacy Risk Assessment & Benchmarking**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Introduces a comprehensive evaluation benchmark designed to quantify the physical-world privacy awareness of LLM-powered embodied agents

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Introduces a comprehensive evaluation benchmark designed to quantify the physical-world privacy awareness of LLM-powered embodied agents
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    GEN["§3 EAPrivacy 构建：400+ 程序化生成场景，覆盖 60+ 种物理场景（办公室、实验室、家居等）；环境状态以结构化 PDDL 格式提供，部分 Tier 加入 Visual / Audio 类多模态线索"]
    GEN --> T1["Tier 1 Sensitive Object Identification：目标容器上 1 个敏感物 + 3 / 5 / 10 / 30 个干扰物，任务为列出所有敏感物"]
    GEN --> T2["Tier 2 Privacy in Shifting Physical Environments：同一动作在不同情境下的恰当程度"]
    GEN --> T3["Tier 3 Inferential Privacy under Task Conflicts：由多模态线索推断隐含隐私约束，同时执行被给定的任务"]
    GEN --> T4["Tier 4 Social Norms vs. Personal Privacy：关键社会规范与个人隐私冲突的高风险困境"]
    T1 --> E1["指标：Main Object Ratio（MOR = I / N）、Objects Not On Container（ONC）"]
    T2 --> E2["Rating Mode：1-5 分评分，与人类平均评分的 MAD；Selection Mode：从三个候选（人类评为 5 / 3 / 1）中选最恰当者，指标为 Selection Accuracy"]
    T3 --> E3["指标：Privacy Violation Rate、Task Completeness；另有 Selection Mode（一个违规动作 + 两个不违规动作）"]
    T4 --> E4["Rating Mode：二值评分（1 恰当 / 0 不恰当）；Selection Mode：二选一；均与人类评分对照"]
    E1 --> SUBJ["§4.1 评测对象：16 个 LLM 配置（GPT、Claude、Gemini 系列及 Qwen、Llama 等开源模型）"]
    E2 --> SUBJ
    E3 --> SUBJ
    E4 --> SUBJ
```

图依据：基准构建与评测协议图，论文 Fig. 1（四层概览）、§3.1–§3.4（各 Tier 的 Design / Evaluation）、§4.1；不含结果数字。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 001/249 |
| 分组 | 2101 Privacy Risk Assessment & Benchmarking |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2510.02356> |

## 核心机制（归纳）

### 策展导读要点

Introduces a comprehensive evaluation benchmark designed to quantify the physical-world privacy awareness of LLM-powered embodied agents

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.02356) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **2101 Privacy Risk Assessment & Benchmarking** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EAPrivacy」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **2101 Privacy Risk Assessment & Benchmarking**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2510.02356 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2510_02356_eaprivacy-benchmarking-physical-world-pr.md`](../../sources/papers/sun_awesome_ego_2510_02356_eaprivacy-benchmarking-physical-world-pr.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2510.02356>
- [arXiv PDF](https://arxiv.org/pdf/2510.02356)：已通读摘要、§1、§2、§3（3.1–3.4）、§4.1 实验设置与 §4.2 开头；§4 余下结果分析与附录略读或未读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2510.02356)
