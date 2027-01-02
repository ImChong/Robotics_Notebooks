---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2607.25918"
summary: "We propose DC-WAM, a dynamic-centric WAM framework that redistributes supervision and computation in the RGB video branch."
original: ../../sources/papers/rcl_awesome_wam_2607_25918_dc-wam-dynamic-centric-visual-supervisio.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2607_25918_dc-wam-dynamic-centric-visual-supervisio.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Haoyuan Ji"
  - "Lingxiang Fan"
  - "Shang Su"
  - "Yinqiao Lu"
  - "Mengkai Shi"
  - "Jun Gao"
  - "Shuo Feng"
---

# DC-WAM

**DC-WAM: Dynamic-Centric Visual Supervision and Reasoning for World-Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 298/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.25918v1 作者元数据](https://arxiv.org/abs/2607.25918v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We propose DC-WAM, a dynamic-centric WAM framework that redistributes supervision and computation in the RGB video branch.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We propose DC-WAM, a dynamic-centric WAM framework that redistributes supervision and computation in the RGB video branch.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph OFF["离线（仅训练用）：tracker 动态图 m*"]
        VID["episode 视频"] --> TRK["CoTracker3 点追踪（均匀采样或 SAM 前景点）"]
        TRK --> MOT["相邻帧位移 d 超过阈值 δ_mot 的点视为动态点"]
        MOT --> RAS["高斯核光栅化到 VAE token 网格，episode 内归一化为 m*"]
        RAS --> DS["下采样到 DiT token 分辨率"]
    end
    IN["当前 RGB o_t + 语言 ℓ + 本体状态 s_t"] --> BB["Wan2.2 视觉–动作 MoT：RGB 视觉分支（未来 latent）+ 动作分支"]
    BB --> TD["时间差分监督 L_TD：匹配相邻帧视觉流速度之差（稠密）"]
    RAS --> TFM["TrackFM：用 m* 重加权视觉 flow-matching 误差（稀疏）"]
    BB --> TFM
    BB --> DR["DynaRoute：预测 token 级动态相关性 g"]
    DS --> DRL["L_Route：BCE + soft Dice 监督 g"]
    DR --> DRL
    DR --> BIAS["log 空间 key 侧 attention bias，居中后在各 MoT 层共享"]
    BIAS --> BB
    TD --> LOSS["总损失 = L_A_FM + L_TD + L_TrackFM + L_Route"]
    TFM --> LOSS
    DRL --> LOSS
    BB --> LOSS
    BB --> INF["部署：仅动作推理 —— 视觉分支只跑一次（τ_init=1）构造带 DynaRoute bias 的视觉 KV cache，动作去噪复用该 cache"]
```

图依据：论文 §Method（Architecture、Tracker-Derived Dynamic Map、Dynamic-centric Visual Supervision、Dynamics-Aware Attention Bias、Training Objective）与 Fig. 2、Fig. 4。

## 核心机制（归纳）

### 策展导读要点

We propose DC-WAM, a dynamic-centric WAM framework that redistributes supervision and computation in the RGB video branch.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 298/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2607.25918> |
| 子类 / 象限 | 联合视频动作建模 · 泛化与动作对齐 · Q3 · Dual-system × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.25918) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DC-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2607_25918_dc-wam-dynamic-centric-visual-supervisio.md`](../../sources/papers/rcl_awesome_wam_2607_25918_dc-wam-dynamic-centric-visual-supervisio.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2607.25918>
- [arXiv PDF](https://arxiv.org/pdf/2607.25918)：已通读方法部分（实验与附录以略读为准）：Introduction、Method（Architecture、动态图构造、DynaRoute、Training Objective）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2607.25918)
