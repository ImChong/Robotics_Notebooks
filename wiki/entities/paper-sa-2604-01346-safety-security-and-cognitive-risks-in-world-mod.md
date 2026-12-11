---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2604.01346"
venue: "arXiv 2026"
summary: "Surveys world model architectures and their deployment contexts in safety-critical domains, characterizing the world model asset inventory and threat surface."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2604_01346_safety-security-and-cognitive-risks-in-w.md
sources:
  - ../../sources/papers/sun_awesome_wm_2604_01346_safety-security-and-cognitive-risks-in-w.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Safety, Security, and Cognitive Risks in World Models

**Safety, Security, and Cognitive Risks in World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 539/571** 篇，分组 **Surveys & Overviews**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Surveys world model architectures and their deployment contexts in safety-critical domains, characterizing the world model asset inventory and threat surface.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Surveys world model architectures and their deployment contexts in safety-critical domains, characterizing the world model asset inventory and threat surface.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["§3 World Models：基础与架构分类<br/>§4 架构与资产清单"] --> B["§5 威胁建模方法<br/>MITRE ATLAS / OWASP LLM Top 10 对齐<br/>五类攻击者能力画像、分析视角"]
    B --> C["§6 技术威胁类别<br/>观测编码器对抗攻击 · 训练数据与表征投毒<br/>复合 rollout 误差与幻觉 · 分布偏移与 sim-to-real<br/>模型提取与隐私攻击"]
    C --> D["§7 实证演示：轨迹持久对抗攻击<br/>GRU-RSSM proxy 概念验证"]
    B --> E["§8 对齐、认知与涌现风险<br/>目标误泛化 · 欺骗性对齐与奖励黑客<br/>长程规划幻觉 · 自动化偏见 · 反事实推理失败"]
    C --> F["§9 四个场景研究"]
    D --> F
    E --> F
    F --> G["§10 防护机制与设计原则<br/>对抗加固 · 供应链与数据治理 · rollout 安全监控<br/>对齐工程 · 人因设计 · 治理与合规"]
    G --> H["§11 构建者检查清单 · §12 Claim–Evidence Map · §13 结论"]
```

图依据：综述 / 威胁分析的章节组织图，论文目录、§1 Contributions 与 §3–§13 的章节结构。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 539/571 |
| 分组 | Surveys & Overviews |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2604.01346> |

## 核心机制（归纳）

### 策展导读要点

Surveys world model architectures and their deployment contexts in safety-critical domains, characterizing the world model asset inventory and threat surface.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2604.01346) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **Surveys & Overviews** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Safety, Security, and Cognitive Risks in World Models」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Surveys & Overviews**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2604.01346 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2604_01346_safety-security-and-cognitive-risks-in-w.md`](../../sources/papers/sun_awesome_wm_2604_01346_safety-security-and-cognitive-risks-in-w.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2604.01346>
- [arXiv PDF](https://arxiv.org/pdf/2604.01346)：已通读摘要、目录、Introduction（含 Contributions）；§3–§13 各节只据章节标题与摘要，正文细节与实验数字未逐项核对。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2604.01346)
