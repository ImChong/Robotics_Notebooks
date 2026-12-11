---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2510.23509"
venue: "arXiv 2025"
summary: "Deductive chain-of-thought augmented socially-aware robot navigation world model."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2510_23509_navi-wm-deductive-chain-of-thought-augme.md
sources:
  - ../../sources/papers/sun_awesome_wm_2510_23509_navi-wm-deductive-chain-of-thought-augme.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# NaVi-WM

**NaVi-WM: Deductive Chain-of-Thought Augmented Socially-aware Robot Navigation World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 352/571** 篇，分组 **813 Navigation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Deductive chain-of-thought augmented socially-aware robot navigation world model.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Deductive chain-of-thought augmented socially-aware robot navigation world model.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["机器人局部观测"] --> B["世界模型：时空图 G_t，顶点为机器人与人，边为空间 / 时间关系"]
    B --> C["转成结构化自然语言 prompt，并附固定的环境配置摘要"]
    C --> D["LLM 多步 CoT，由 Gentzen 演绎树给出逐步逻辑引导"]
    D --> E["D1：四类条件同时满足（活动感知、距离感知、避碰、时间约束）时生成候选动作 a0"]
    E --> F{"验证步骤：a0 有无碰撞风险"}
    F -->|"通过"| G["输出机器人动作"]
    F -->|"未通过"| H["依次改用约束更弱的 D2 至 D4 重新演绎"]
    H -->|"到 D4 后无论验证与否均强制输出"| G
```

图依据：arXiv:2510.23509**v1**（题为 Deductive Chain-of-Thought Augmented Socially-aware Robot Navigation World Model，与本页标题一致）§III 式 (1)、§IV.A 世界模型、§IV.B Multi-Step CoT、§IV.C Gentzen Tree 演绎流程 / Fig.2–3；已用 v1 全文核对（v1 与 v2 摘要相同，v2 改题为 Logic-Guided Socially-aware Robot Navigation World Model）。该论文已于 v3（2026-07-18）被作者撤回（撤回说明：对当前范围、表述与呈现有顾虑，请勿引用此版本），现行 PDF 不可取，引用请注意。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 352/571 |
| 分组 | 813 Navigation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2510.23509> |
| 项目页 | <https://sites.google.com/view/NaviWM> |

## 核心机制（归纳）

### 策展导读要点

Deductive chain-of-thought augmented socially-aware robot navigation world model.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.23509) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **813 Navigation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「NaVi-WM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **813 Navigation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2510.23509 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2510_23509_navi-wm-deductive-chain-of-thought-augme.md`](../../sources/papers/sun_awesome_wm_2510_23509_navi-wm-deductive-chain-of-thought-augme.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2510.23509>
- [arXiv PDF v1](https://arxiv.org/pdf/2510.23509v1)：本页标题对应的版本（2025-10-27）
- 核对（2026-11-02）：arXiv 摘要页版本史为 v1（2025-10-27，题 Deductive CoT Augmented ...）、v2（2026-05-24，改题 Logic-Guided ...，正文称 NaviWM）、v3（2026-07-18，撤回）；已读 v1 全文方法部分（§III、§IV、Fig.2–3），流程总览图（D1 四条件、验证、D2 至 D4 降级、D4 强制输出）与 v1 §III 式 (1) 和 §IV.B–C 一致，仅更正图注的版本依据；实验表与数值未细读，页面未引用。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2510.23509)
