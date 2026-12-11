---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-10
arxiv: "2206.14244"
venue: "arXiv 2022"
code: "https://github.com/younggyoseo/MWM"
summary: "Masked world models for visual control."
original: ../../sources/papers/sun_awesome_wm_2206_14244_mwm-masked-world-models-for-visual-contr.md
sources:
  - ../../sources/papers/sun_awesome_wm_2206_14244_mwm-masked-world-models-for-visual-contr.md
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

# MWM

**MWM: Masked World Models for Visual Control** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 349/571** 篇，分组 **813 Navigation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Masked world models for visual control.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Masked world models for visual control.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  O["观测 o_t"] --> CS["卷积 stem → 卷积特征 h^c_t"]
  CS --> MK["随机遮挡 (比例 75%)"]
  MK --> VE["ViT 编码器 → z^{c,m}_t"]
  VE --> VD["ViT 解码器<br/>重建像素 ô_t + 额外 mask token 预测奖励 r̂_t"]
  CS --> VE0["不遮挡的特征 → 冻结表征 z^{c,0}_t"]
  VE0 --> RSSM["RSSM 变体: 表征模型 q(s_t | s_(t-1), a_(t-1), z^{c,0}_t)"]
  RSSM --> RD["重建表征 ẑ^{c,0}_t + 预测奖励 r̂_t"]
  RSSM --> AC["Dreamer 式 actor-critic 在隐空间想象中学习"]
  AC --> ACT["动作 → 环境交互采样"]
  ACT -. "循环: 更新自编码器 / 学动力学 / 采集数据" .-> O
```

图依据：论文 §4 Masked World Models（§4.1 视觉表征学习、§4.2 隐动力学学习、Optimization）/ Fig.1。

## 核心机制（归纳）

### 策展导读要点

Masked world models for visual control.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

官方仓库 `younggyoseo/MWM` 提供基准运行与评测脚本 `mwm/train.py`、`mwm/agent.py` 与 `mwm/common/envs.py`（检出入口符号 `Agent, GymWrapper, DMC`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as mwm/train.py
    participant HARN as mwm/agent.py
    participant AGT as mwm/common/envs.py
    participant MET as numpy
    RUN->>HARN: Load benchmark manifest and task suite via main
    HARN->>AGT: Dispatch task observation and query Agent
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 349/571 |
| 分组 | 813 Navigation |
| 出处 | arXiv 2022 |
| 论文 | <https://arxiv.org/abs/2206.14244> |
| 代码/项目 | <https://github.com/younggyoseo/MWM> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2206.14244) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **813 Navigation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「MWM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **813 Navigation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/sun_awesome_wm_2206_14244_mwm-masked-world-models-for-visual-contr.md`](../../sources/papers/sun_awesome_wm_2206_14244_mwm-masked-world-models-for-visual-contr.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2206.14244>
- [arXiv PDF](https://arxiv.org/pdf/2206.14244)：已通读方法部分（实验与附录以略读为准）：§3 Preliminaries（略读）、§4.1–4.2（含式 5–8）、§5 Implementation 段；Fig.1 概览依正文文字描述，实验与附录仅略读。actor-critic 细节论文指向附录 A，本文未读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2206.14244)
