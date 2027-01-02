---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2510.18135"
venue: "arXiv 2025"
summary: "The first open platform for benchmarking world models in a closed‑loop world, mirroring real agent‑environment interactions, with unified online planning strategies and standardised action APIs."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2510_18135_world-in-world-world-models-in-a-closed.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2510_18135_world-in-world-world-models-in-a-closed.md
authors:
  - "Jiahan Zhang"
  - "Muqing Jiang"
  - "Nanru Dai"
  - "Taiming Lu"
  - "Arda Uzunoglu"
  - "Shunchi Zhang"
  - "Yana Wei"
  - "Jiahao Wang"
  - "Vishal M. Patel"
  - "Paul Pu Liang"
  - "Daniel Khashabi"
  - "Cheng Peng"
  - "Rama Chellappa"
  - "Tianmin Shu"
  - "Alan Yuille"
  - "Yilun Du"
  - "Jieneng Chen"
---

# World-in-World

**World-in-World: World Models in a Closed-Loop World** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 048/571** 篇，分组 **115 Benchmarks for World Model Simulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2510.18135v2 作者元数据](https://arxiv.org/abs/2510.18135v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

The first open platform for benchmarking world models in a closed‑loop world, mirroring real agent‑environment interactions, with unified online planning strategies and standardised action APIs.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- The first open platform for benchmarking world models in a closed‑loop world, mirroring real agent‑environment interactions, with unified online planning strategies and standardised action APIs.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["环境观测 o_t + 任务目标 g"] --> B["❶ Proposal Policy π_proposal<br/>采样 M 个候选动作计划 Â_t(m)"]
    B --> C["❷ Unified Action API：I = C(Â)<br/>转为文本 Prompt / 相机轨迹 / 低层动作"]
    C --> D["❸ Visual World Model g_θ<br/>对每个候选做反事实 Rollout，预测未来观测 Ô_t(m)"]
    D --> E["❹ Revision Policy π_revision<br/>评估所有 (计划, Rollout)，选出或合成最优决策 D*_t"]
    E --> F["在环境中执行 D*_t"]
    F -->|"得到新观测 o_t+1，进入下一轮"| A
    P["可选：Post-Training<br/>用目标环境的动作-观测数据微调预训练视频生成器"] -.-> D
```

图依据：论文 §2.1 Unified Strategy for Closed-Loop Online Planning / Fig.3、§2.2、§2.4（本文为基准，图为其统一评测接口的闭环规划流程，非单一新模型）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 048/571 |
| 分组 | 115 Benchmarks for World Model Simulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2510.18135> |

## 核心机制（归纳）

### 策展导读要点

The first open platform for benchmarking world models in a closed‑loop world, mirroring real agent‑environment interactions, with unified online planning strategies and standardised action APIs.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.18135) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **115 Benchmarks for World Model Simulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「World-in-World」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **115 Benchmarks for World Model Simulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **闭环具身控制替代离线 FVD 评测**：依据 `arXiv:2510.18135`（ICLR 2026），World-in-World 将视频生成世界模型置于闭环主动控制回路下评测「生成后训练比纯数据扩容更决定控制成功」，在迁移网络视频预训练模型至具身环境时须重点验证动作可控性与物理一致性（清单未绑定源码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2510.18135` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2510_18135_world-in-world-world-models-in-a-closed.md`](../../sources/papers/sun_awesome_wm_2510_18135_world-in-world-world-models-in-a-closed.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2510.18135>
- [arXiv PDF](https://arxiv.org/pdf/2510.18135)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 World-in-World（§2.1–2.4）与 Fig.3（§3 评测结果、§4 讨论与附录仅略读）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2510.18135)
