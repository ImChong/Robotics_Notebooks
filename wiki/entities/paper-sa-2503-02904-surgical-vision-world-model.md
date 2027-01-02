---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2503.02904"
venue: "arXiv 2025"
summary: "Surgical vision world model."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2503_02904_surgical-vision-world-model.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2503_02904_surgical-vision-world-model.md
authors:
  - "Saurabh Koju"
  - "Saurav Bastola"
  - "Prashant Shrestha"
  - "Sanskar Amgain"
  - "Yash Raj Shrestha"
  - "Rudra P. K. Poudel"
  - "Binod Bhattarai"
---

# Surgical Vision World Model

**Surgical Vision World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 525/571** 篇，分组 **84 Scientific Discovery**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2503.02904v2 作者元数据](https://arxiv.org/abs/2503.02904v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Surgical vision world model.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Surgical vision world model.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  F["手术视频帧 F1:T"] --> VT["Video Tokenizer: ST-Transformer 编码 → VQ 量化 → 离散 token zv"]
  F --> LAM["Latent Action Model: ST-Transformer 编码 → 量化 → 潜动作 a1:T-1"]
  VT --> DM["Dynamics Model: ST-Transformer, MaskGIT 掩码 token 预测"]
  LAM --> DM
  DM --> PT["预测的未来 token zv 2:T"]
  PT --> DEC["Video Tokenizer 解码器"]
  DEC --> OUT["预测的未来帧"]
  CB["推理: 从潜动作码本随机采样动作, MaskGIT 迭代解码"] -.-> DM
  subgraph TR["训练"]
    direction LR
    S1["阶段 1: Video Tokenizer 与 Latent Action Model 同时训练"] --> S2["阶段 2: 训练 Dynamics Model"]
  end
```

图依据：论文 §2（Methodology）、§2.1（Training）与 Fig.1。Latent Action Model 仅用于学习潜动作，推理时不需要（论文原文）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 525/571 |
| 分组 | 84 Scientific Discovery |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2503.02904> |

## 核心机制（归纳）

### 策展导读要点

Surgical vision world model.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.02904) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **84 Scientific Discovery** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Surgical Vision World Model」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **84 Scientific Discovery**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **无动作标注手术视频世界建模**：依据 `arXiv:2503.02904`（SurgWM），纯内窥镜视频无需显式动作标签即可学习手术场景时序演化，但下游用于器械控制前须补齐潜在动作对齐或逆动力学接口（清单未绑定公开源码）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2503.02904` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2503_02904_surgical-vision-world-model.md`](../../sources/papers/sun_awesome_wm_2503_02904_surgical-vision-world-model.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2503.02904>
- [arXiv PDF](https://arxiv.org/pdf/2503.02904)：已通读方法部分（实验与附录以略读为准）：§2 方法（含 2.1 训练）、§3 实现细节；§4 结果略读。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2503.02904)
