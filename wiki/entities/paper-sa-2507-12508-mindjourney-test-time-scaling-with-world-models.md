---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2507.12508"
venue: "arXiv 2025"
summary: "Test-time scaling with world models for spatial reasoning."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2507_12508_mindjourney-test-time-scaling-with-world.md
sources:
  - ../../sources/papers/sun_awesome_wm_2507_12508_mindjourney-test-time-scaling-with-world.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# MindJourney

**MindJourney: Test-Time Scaling with World Models for Spatial Reasoning** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 350/571** 篇，分组 **813 Navigation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Test-time scaling with world models for spatial reasoning.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Test-time scaling with world models for spatial reasoning.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["输入：初始图像 x0 + 空间推理问题 q"] --> B0["初始 beam：空轨迹"]
    B0 --> EXP["轨迹扩展 Trajectory Expansion<br/>动作集 A = 前进 / 左转 / 右转，每个动作最多连续重复 k 次<br/>剔除立即反向或超出平移/旋转预算的候选"]
    EXP --> WM["世界模型 W（姿态条件视频扩散）<br/>x0 + 相机位姿序列 → 想象的第一人称视频帧"]
    WM --> SV["搜索 VLM：对 ⟨q, 轨迹描述, 想象帧⟩ 打分<br/>s_exp（值得继续探索）/ s_help（对回答有帮助）"]
    SV --> TH["按阈值 γ_exp、γ_help 剔除低分候选"]
    TH --> NB["top-B（按 s_exp）→ 下一层 beam"]
    TH --> EV["top-H（按 s_help）→ 有用观测缓冲 Helpful Observation Buffer"]
    NB -->|"未达 n 步且 beam 非空"| EXP
    NB -->|"达到 n 步或 beam 为空"| QA
    EV --> QA["问答 VLM V_QA：原图 + 缓冲中的多视角证据"]
    QA --> ANS["最终答案"]
```

图依据：论文 §3.1–3.3 / Fig.2、Fig.3、Algorithm 1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 350/571 |
| 分组 | 813 Navigation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2507.12508> |
| 项目页 | <https://umass-embodied-agi.github.io/MindJourney> |

## 核心机制（归纳）

### 策展导读要点

Test-time scaling with world models for spatial reasoning.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2507.12508) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **813 Navigation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「MindJourney」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **813 Navigation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2507.12508 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2507_12508_mindjourney-test-time-scaling-with-world.md`](../../sources/papers/sun_awesome_wm_2507_12508_mindjourney-test-time-scaling-with-world.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2507.12508>
- [arXiv PDF](https://arxiv.org/pdf/2507.12508)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 方法（3.1 流程概览、3.2 世界模型形式化、3.3 Spatial Beam Search、3.4 SWM 简述）、Algorithm 1

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2507.12508)
