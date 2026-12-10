---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-10
arxiv: "2310.00344"
venue: "arXiv 2023"
code: "https://github.com/thuml/HarmonyDream"
summary: "Task harmonization inside world models."
original: ../../sources/papers/sun_awesome_wm_2310_00344_harmonydream-task-harmonization-inside-w.md
sources:
  - ../../sources/papers/sun_awesome_wm_2310_00344_harmonydream-task-harmonization-inside-w.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
---

# HarmonyDream

**HarmonyDream: Task Harmonization Inside World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 243/571** 篇，分组 **72 Continuous Control**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Task harmonization inside world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Task harmonization inside world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    O["观测 o_t"] --> R["Representation 模型<br/>z_t ~ q(z_t | z_t-1, a_t-1, o_t)"]
    R --> Z["隐状态 z_t"]
    T["Transition 模型<br/>预测 z^_t"] --> Z
    Z --> OM["观测模型 重建 o^_t<br/>损失 L_o"]
    Z --> RM["奖励模型 预测 r^_t<br/>损失 L_r"]
    Z --> DM["动力学损失 L_d<br/>KL 对齐预测与表征"]
    OM --> H["Harmonizers<br/>可学习 σ_i, 权重 1/σ_i"]
    RM --> H
    DM --> H
    H --> LOSS["Harmonious loss (Eq.5)<br/>Σ L_i/σ_i + log(1+σ_i)"]
    LOSS -->|"更新世界模型"| R
    Z --> BEH["基于世界模型的行为学习<br/>(Dreamer 系 actor-critic)"]
```

图依据：论文 §2.2（Dreamer 世界模型三项损失）、§3 / Fig.4（harmonizers 与 Eq.4-5）；下游行为学习沿用 Dreamer（§2.2 自述基于 DreamerV2）。

## 核心机制（归纳）

### 策展导读要点

Task harmonization inside world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

官方仓库 `thuml/HarmonyDream` 提供仿真训练与策略运行入口 `dreamerv3-jax/dreamerv3/embodied/run/train_eval.py`、`dreamerv3-jax/dreamerv3/embodied/run/train.py` 与模块 `dreamerv3-jax/dreamerv3/embodied/run/eval_only.py`（检出类/函数 `train_eval, train, eval_only`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as dreamerv3-jax/dreamerv3/embodied/run/train_eval.
    participant ENV as dreamerv3-jax/dreamerv3/embodied/run/train.py
    participant POL as dreamerv3-jax/dreamerv3/embodied/run/eval_only.p
    participant SIM as embodied
    CLI->>ENV: Parse args & initialize environment via train_eval
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via train and log rollout/checkpoint
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 243/571 |
| 分组 | 72 Continuous Control |
| 出处 | arXiv 2023 |
| 论文 | <https://arxiv.org/abs/2310.00344> |
| 代码/项目 | <https://github.com/thuml/HarmonyDream> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2310.00344) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **72 Continuous Control** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「HarmonyDream」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **72 Continuous Control**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2310_00344_harmonydream-task-harmonization-inside-w.md`](../../sources/papers/sun_awesome_wm_2310_00344_harmonydream-task-harmonization-inside-w.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2310.00344>
- [arXiv PDF](https://arxiv.org/pdf/2310.00344)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 多任务分析（含 2.2 世界模型学习概览）、§3 HarmonyDream；§4 实验、§5-6 略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2310.00344)
