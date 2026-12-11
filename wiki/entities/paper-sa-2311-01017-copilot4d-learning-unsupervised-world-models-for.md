---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-10
arxiv: "2311.01017"
venue: "arXiv 2023"
summary: "Learns unsupervised world models for autonomous driving via discrete diffusion."
original: ../../sources/papers/sun_awesome_wm_2311_01017_copilot4d-learning-unsupervised-world-mo.md
sources:
  - ../../sources/papers/sun_awesome_wm_2311_01017_copilot4d-learning-unsupervised-world-mo.md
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

# Copilot4D

**Copilot4D: Learning Unsupervised World Models for Autonomous Driving via Discrete Diffusion** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 405/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Learns unsupervised world models for autonomous driving via discrete diffusion.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Learns unsupervised world models for autonomous driving via discrete diffusion.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    PC["过去 LiDAR 点云观测 o(1..t) 与自车 SE(3) 位姿动作 a(1..t)"] --> ENC["Tokenizer 编码器：PointNet 体素特征 → BEV pillar → Swin Transformer（BEV 下采样 8x）"]
    ENC --> VQ["向量量化（VQ 码本）→ 离散 BEV tokens x(1..t)"]
    VQ --> WM["World Model：时空 Transformer（时间维因果掩码）+ 离散扩散，输入过去 tokens 与动作"]
    PC -.-> WM
    MASK["下一帧 tokens 初始全为 mask（x_K）"] --> WM
    WM --> SAMP["迭代去噪采样（改进的 MaskGIT 式离散扩散，可用 classifier-free guidance）→ x_0(t+1)"]
    SAMP --> DEC["Tokenizer 解码器：Swin blocks + 神经特征网格 NFG + MLP/sigmoid 隐式占据"]
    DEC --> DEPTH["可微深度渲染 → 预测点云观测 o(t+1)"]
    DEC --> SKIP["体素占据分支：推理时用于 spatial skipping 加速射线采样"]
    DEPTH -->|"自回归：预测帧并入历史，继续预测"| PC
```

图依据：论文 §4（Fig.2 方法总览）、§4.1 Tokenize the 3D World、§4.2 MaskGIT as Discrete Diffusion（Algorithm 1/2）与世界模型训练目标（Fig.4：50% 条件于过去去噪未来 / 40% 联合去噪 / 10% 逐帧独立，用于 classifier-free guidance）。

## 核心机制（归纳）

### 策展导读要点

Learns unsupervised world models for autonomous driving via discrete diffusion.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 405/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2023 |
| 论文 | <https://arxiv.org/abs/2311.01017> |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2311.01017) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Copilot4D」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/sun_awesome_wm_2311_01017_copilot4d-learning-unsupervised-world-mo.md`](../../sources/papers/sun_awesome_wm_2311_01017_copilot4d-learning-unsupervised-world-mo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2311.01017>
- [arXiv PDF](https://arxiv.org/pdf/2311.01017)：已通读方法部分（实验与附录以略读为准）：§4 方法总览、§4.1 Tokenizer、§4.2 离散扩散与世界模型训练目标

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2311.01017)
