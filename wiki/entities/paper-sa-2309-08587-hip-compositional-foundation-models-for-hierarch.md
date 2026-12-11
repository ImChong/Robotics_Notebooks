---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-10
arxiv: "2309.08587"
venue: "arXiv 2023"
code: "https://github.com/anuragajay/hip/tree/main"
summary: "Compositional foundation models for hierarchical planning."
original: ../../sources/papers/sun_awesome_wm_2309_08587_hip-compositional-foundation-models-for.md
sources:
  - ../../sources/papers/sun_awesome_wm_2309_08587_hip-compositional-foundation-models-for.md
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

# HiP

**HiP: Compositional Foundation Models for Hierarchical Planning** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 302/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Compositional foundation models for hierarchical planning.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Compositional foundation models for hierarchical planning.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["语言目标 g + 当前观测 x_t"] --> LLM["任务规划: LLM 采样 M 个候选子目标 w_i"]
    LLM --> CLS["子目标分类器 f_phi<br/>结合 x_t 选出 w (视觉可行性反馈)"]
    CLS --> VD["视觉规划: 视频扩散模型<br/>Ego4D 预训练 + 任务视频微调<br/>从噪声去噪生成观测轨迹 tau_x"]
    VD --> ACTFB["观测轨迹分类器 g_psi<br/>梯度引导 (动作可行性反馈)"]
    ACTFB -->|"每个去噪步迭代修正"| VD
    VD --> IDM["动作规划: 逆动力学模型<br/>由 x_t 与 x_t+1 推断动作 a_t"]
    IDM --> ENV["执行动作 a_t, 获得新观测"]
    ENV -->|"闭环重规划"| IN
```

图依据：论文 §2 / Fig.1-2（三层层级）、Algorithm 1（决策流程）、§2.1-2.2（迭代精炼）。

## 核心机制（归纳）

### 策展导读要点

Compositional foundation models for hierarchical planning.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

官方仓库 `anuragajay/hip` 提供模型推理/评测/部署入口 `PVDM/evals/fvd/convert_tf_pretrained.py`、`PVDM/main.py` 与 `task_subgoal_consistency/train.py`（代码检出 `convert_name, convert_tensor, main`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as PVDM/evals/fvd/convert_tf_pretrained.py
    participant SRV as PVDM/main.py
    participant MOD as task_subgoal_consistency/train.py
    participant ROB as tensorflow_hub
    CLI->>SRV: Start policy runner via convert_name
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model convert_tensor
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 302/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2023 |
| 论文 | <https://arxiv.org/abs/2309.08587> |
| 代码/项目 | <https://github.com/anuragajay/hip/tree/main> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2309.08587) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「HiP」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/sun_awesome_wm_2309_08587_hip-compositional-foundation-models-for.md`](../../sources/papers/sun_awesome_wm_2309_08587_hip-compositional-foundation-models-for.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2309.08587>
- [arXiv PDF](https://arxiv.org/pdf/2309.08587)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2（任务规划、视觉规划及其迭代精炼、Algorithm 1）；动作规划细节（§2.3）、实验与附录略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2309.08587)
