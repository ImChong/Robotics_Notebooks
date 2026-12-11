---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-10
arxiv: "2402.16720"
venue: "arXiv 2024"
summary: "Efficient RL by thinking in latent world models."
original: ../../sources/papers/sun_awesome_wm_2402_16720_think2drive-efficient-rl-by-thinking-in.md
sources:
  - ../../sources/papers/sun_awesome_wm_2402_16720_think2drive-efficient-rl-by-thinking-in.md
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

# Think2Drive

**Think2Drive: Efficient RL by Thinking in Latent World Model for Quasi-Realistic Autonomous Driving** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 487/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Efficient RL by thinking in latent world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Efficient RL by thinking in latent world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  X["特权输入 x_t\n周围 agent 包围盒 / HD-Map / 红绿灯状态"] --> ENC["世界模型编码器\nF_Enc 编码为状态 s_t = h_t, z_t"]
  ENC --> PL["规划器 π_η\n输出动作 a_t"]
  PL --> PRE["世界模型预测\n奖励 r_t / 终止 c_t / 下一状态 s_t+1"]
  PRE -->|"在隐空间 rollout T 步 (T=15)"| AC["Actor-Critic 学习\nCritic 估计 T 步之后的回报"]
  AC --> PL
  subgraph WM["世界模型 (沿用 DreamerV3 的 RSSM)"]
    SEQ["序列模型 h_t"] --- REP["编码器 / 解码器 z_t"]
    REP --- HEAD["奖励预测 / 终止预测"]
  end
  PRE -.-> WM
  PL --> OUT["控制信号\n油门 / 转向 / 刹车 (离散为 30 个动作)"]
  subgraph BR["针对 CARLA v2 的 7 个 Brick"]
    B1["规划器参数重置"] --- B2["自动场景生成器"]
    B2 --- B3["终止优先采样"]
    B3 --- B4["转向代价"]
    B4 --- B5["课程式热身训练"]
    B5 --- B6["规划器训练比例递增为世界模型 4 倍"]
    B6 --- B7["CARLA 异步重载 / 并行封装"]
  end
  BR -.-> AC
```

图依据：论文 §3.1–3.3（Problem Formulation、World Model / Planner Learning、7 个 Brick）与 §5（输入输出表示、奖励塑形）；对应论文的 “think” 迭代式（Eq. 1）。

## 核心机制（归纳）

### 策展导读要点

Efficient RL by thinking in latent world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 487/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2402.16720> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2402.16720) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Think2Drive」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/sun_awesome_wm_2402_16720_think2drive-efficient-rl-by-thinking-in.md`](../../sources/papers/sun_awesome_wm_2402_16720_think2drive-efficient-rl-by-thinking-in.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2402.16720>
- [arXiv PDF](https://arxiv.org/pdf/2402.16720)：已通读方法部分（实验与附录以略读为准）：§3 Methodology（3.1–3.3）与 §5 Implement Details

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2402.16720)
