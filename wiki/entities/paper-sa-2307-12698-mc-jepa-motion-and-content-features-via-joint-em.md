---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-10
arxiv: "2307.12698"
venue: "arXiv 2023"
summary: "Learns motion and content features via joint-embedding."
original: ../../sources/papers/sun_awesome_wm_2307_12698_mc-jepa-motion-and-content-features-via.md
sources:
  - ../../sources/papers/sun_awesome_wm_2307_12698_mc-jepa-motion-and-content-features-via.md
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

# MC-JEPA

**MC-JEPA: Motion and Content Features via Joint-Embedding** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 119/571** 篇，分组 **44 Latent Space World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Learns motion and content features via joint-embedding.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Learns motion and content features via joint-embedding.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
    subgraph MOTION["运动分支：视频光流估计 M-JEPA"]
        direction TB
        V["视频相邻帧 I_t 与 I_t+1"] --> ENC1["共享编码器<br/>输出金字塔特征"]
        ENC1 --> FE["PWC-Net 式光流估计器<br/>4D correlation volume<br/>由粗到细逐层预测残差光流"]
        FE --> LM["损失：特征回归 + 图像重建 + 平滑<br/>+ 前后向 cycle consistency"]
    end
    subgraph CONTENT["内容分支：图像 VICReg 联合嵌入"]
        direction TB
        IM["ImageNet 图像<br/>随机裁剪 + 颜色抖动得到两个视图"] --> ENC2["共享编码器"]
        ENC2 --> EXPD["Expander 网络"]
        EXPD --> LS["VICReg 损失 L_ssl<br/>不变性 + 方差 + 协方差"]
    end
    ENC1 -.- SHARED["编码器结构与权重共享"]
    ENC2 -.- SHARED
    LM --> SUM["多任务总损失 = 光流各项 + 方差协方差正则 L_vc + L_ssl"]
    LS --> SUM
    SUM --> BP["反向传播到编码器、expander 与光流估计器"]
```

图依据：论文 §3.1 Optical flow、§3.2 Multi-task self-supervised learning / Fig.1、Fig.2、式 (7)

## 核心机制（归纳）

### 策展导读要点

Learns motion and content features via joint-embedding.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 119/571 |
| 分组 | 44 Latent Space World Models |
| 出处 | arXiv 2023 |
| 论文 | <https://arxiv.org/abs/2307.12698> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2307.12698) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **44 Latent Space World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「MC-JEPA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **44 Latent Space World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/sun_awesome_wm_2307_12698_mc-jepa-motion-and-content-features-via.md`](../../sources/papers/sun_awesome_wm_2307_12698_mc-jepa-motion-and-content-features-via.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2307.12698>
- [arXiv PDF](https://arxiv.org/pdf/2307.12698)：已通读方法部分（实验与附录以略读为准）：§3 Proposed Approach（§3.1 光流、§3.2 多任务自监督）、§4.1 数据集；§4 其余实验与附录仅略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2307.12698)
