---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.10780"
summary: "We introduce StageWAM, which augments a Motus-based World Action Model (WAM) with Stage-JEPA, a goal-conditioned Joint-Embedding Predictive Architecture (JEPA) predictor. Across 50 RoboTwin 2.0 tasks in clean and randomi"
original: ../../sources/papers/rcl_awesome_wam_2608_10780_stagewam-joint-embedding-stage-predictio.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_10780_stagewam-joint-embedding-stage-predictio.md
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
  - "Xiao Liu"
  - "Yuguang Yang"
  - "Xi Wang"
  - "Kai Jiang"
  - "Cheng Chi"
  - "Yong Xu"
  - "Wenchao Ding"
  - "Yilun Chen"
  - "Yan Wang"
---

# StageWAM

**StageWAM: Joint-Embedding Stage Prediction for World-Action Models in Robot Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 485/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.10780v3 作者元数据](https://arxiv.org/abs/2608.10780v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We introduce StageWAM, which augments a Motus-based World Action Model (WAM) with Stage-JEPA, a goal-conditioned Joint-Embedding Predictive Architecture (JEPA) predictor. Across 50 RoboTwin 2.0 tasks in clean and randomized environments, StageWAM achieves 90.25% overall success and reduces the mean number of executi...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We introduce StageWAM, which augments a Motus-based World Action Model (WAM) with Stage-JEPA, a goal-conditioned Joint-Embedding Predictive Architecture (JEPA) predictor. Across 50 RoboTwin 2.0 tasks in clean and randomized environments, StageWAM achieves 90.25% overall success and reduces the mean number of executi...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["Stage I：训练 Stage-JEPA（goal 条件 JEPA 预测器）"]
        TRAJ["机器人轨迹（无人工阶段标注）"] --> KEY["冻结 V-JEPA2 编码 64 帧片段<br/>表征变化打分 + 时间 NMS<br/>得到最多 5 个转换关键帧"]
        KEY --> PAIR["阶段边界 B：首帧、关键帧、末帧<br/>每个当前帧 t 配对其下一边界 b(i+1)"]
        PAIR --> ENCC["冻结 V-JEPA2 编码器 E<br/>当前切片 S_t → z_t；目标切片 → z_target"]
        ENCC --> PRED["可训练预测器（V-JEPA2 predictor 初始化）<br/>+ 指令 cross-attention 适配器"]
        INS1["任务指令 l"] --> PRED
        PRED --> LS["预测下一阶段 token 与目标 token<br/>余弦损失 L_stage"]
    end
    subgraph S2["Stage II：训练阶段条件 WAM（冻结 Stage-JEPA）"]
        OBS2["当前观测切片 + 指令 l"] --> JEPA["冻结 Stage-JEPA<br/>预测下一阶段 latent"]
        JEPA --> POOL["均值池化 + MLP P_ψ<br/>对齐 Wan 视频 token 维度"]
        POOL --> INJ["以有界标量门 α=0.2σ(β) 加性注入<br/>广播到所有视频 token"]
        INJ --> MOTUS["Motus WAM（Mixture-of-Transformers）<br/>视频专家 Wan2.2 / 动作专家 / 理解专家 Qwen3-VL<br/>三模态联合注意力"]
        MOTUS --> LOUT["L = L_video + L_action + L_reg"]
    end
    S1 -->|"冻结预测器"| S2
    subgraph INFER["闭环推理"]
        BUF["因果 64 帧观测缓冲 H_t"] --> JEPA2["Stage-JEPA 预测下一阶段 latent"]
        JEPA2 --> WAM2["Stage-conditioned WAM<br/>预测 8 帧未来视频与 16 个动作"]
        WAM2 --> ENV["环境执行动作块，更新缓冲后再次查询"]
        ENV --> BUF
    end
    S2 --> INFER
```

图依据：论文 §Method（Stage I、Stage II、Closed-Loop Inference）、Implementation Details / Fig.2。

## 核心机制（归纳）

### 策展导读要点

We introduce StageWAM, which augments a Motus-based World Action Model (WAM) with Stage-JEPA, a goal-conditioned Joint-Embedding Predictive Architecture (JEPA) predictor. Across 50 RoboTwin 2.0 tasks in clean and randomized environments, StageWAM achieves 90.25% overall success and reduces the mean number of executi...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 485/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.10780> |
| 子类 / 象限 | 潜空间预测与JEPA · 联合视频动作建模 · 记忆与长时序 · Q3 · Dual-system × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.10780) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「StageWAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2608_10780_stagewam-joint-embedding-stage-predictio.md`](../../sources/papers/rcl_awesome_wam_2608_10780_stagewam-joint-embedding-stage-predictio.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.10780>
- [arXiv PDF](https://arxiv.org/pdf/2608.10780)：已通读方法部分（实验与附录以略读为准）：Preliminaries/Stage-Conditioned Manipulation、Method（Stage I、Stage II、Closed-Loop Inference）与 Implementation Details

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.10780)
