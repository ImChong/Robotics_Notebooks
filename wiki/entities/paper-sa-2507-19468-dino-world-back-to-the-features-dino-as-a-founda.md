---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2507.19468"
venue: "arXiv 2025"
summary: "Uses DINO features as a foundation for video world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2507_19468_dino-world-back-to-the-features-dino-as.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2507_19468_dino-world-back-to-the-features-dino-as.md
authors:
  - "Federico Baldassarre"
  - "Marc Szafraniec"
  - "Basile Terver"
  - "Vasil Khalidov"
  - "Francisco Massa"
  - "Yann LeCun"
  - "Patrick Labatut"
  - "Maximilian Seitzer"
  - "Piotr Bojanowski"
---

# DINO-World

**DINO-World: Back to the Features – DINO as a Foundation for Video World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 111/571** 篇，分组 **44 Latent Space World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2507.19468v1 作者元数据](https://arxiv.org/abs/2507.19468v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Uses DINO features as a foundation for video world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Uses DINO features as a foundation for video world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
    V["视频帧 v_1..v_t + 时间戳 τ_1..τ_t<br/>（训练时按均匀 Δτ 采样，支持可变 FPS）"] --> ENC["冻结 DINOv2 编码器<br/>输出 patch token x_t,i,j（状态）"]
    ENC --> CTX["过去全部 patch tokens x_1:t"]
    Q["目标未来坐标 (τ_t+1, i', j')<br/>可学习 query token q"] --> BLK
    CTX --> BLK
    subgraph PRED["预测器：N 个残差 pre-norm cross-attention 块"]
        direction TB
        BLK["Cross-Attention：q 关注过去 tokens<br/>3 轴 RoPE 注入时间 / 水平 / 垂直坐标"] --> MLP["MLP"]
        MLP --> ACTB["（可选）action block：q + MLP(LN([q, a_t]))<br/>零初始化，动作条件微调时加入"]
    end
    ACTB --> HEAD["线性投影 → 预测 patch token x̂_t+1"]
    HEAD --> LOSS["smooth L1 损失<br/>teacher forcing + 块三角注意力掩码并行训练"]
    HEAD --> PLAN["下游：dense 特征预测 / 规划<br/>（候选轨迹 rollout，按目标距离评估）"]
```

图依据：论文 §3.1–§3.3 / Fig.1、式 (1)–(4)、§4.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 111/571 |
| 分组 | 44 Latent Space World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2507.19468> |

## 核心机制（归纳）

### 策展导读要点

Uses DINO features as a foundation for video world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2507.19468) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **44 Latent Space World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DINO-World」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **44 Latent Space World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **冻结 DINOv2 特征空间与世界预测器规模权衡**：依据 `arXiv:2507.19468`，DINO-World 在冻结 DINOv2 表征上训练未来特征预测器，可在不重建像素的情况下同时兼顾 IntPhys 物理直觉评测与中期语义分割预测；扩展时需注意预测器容量对长时程一致性的边际效应（清单未附带公开源码）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2507.19468` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2507_19468_dino-world-back-to-the-features-dino-as.md`](../../sources/papers/sun_awesome_wm_2507_19468_dino-world-back-to-the-features-dino-as.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2507.19468>
- [arXiv PDF](https://arxiv.org/pdf/2507.19468)：已通读方法部分（实验与附录以略读为准）：§3 Method（§3.1–§3.3，含 Fig.1），§4 / §4.3 实验设定略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2507.19468)
