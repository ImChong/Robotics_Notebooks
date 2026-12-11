---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2605.19242"
venue: "arXiv 2026"
summary: "Two-stage post-training (flow matching + DPO physics preference alignment) for physically plausible scene continuations."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2605_19242_phyworld-physics-faithful-world-model-fo.md
sources:
  - ../../sources/papers/sun_awesome_wm_2605_19242_phyworld-physics-faithful-world-model-fo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# PhyWorld

**PhyWorld: Physics-Faithful World Model for Video Generation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 085/571** 篇，分组 **42 Visual / Video World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Two-stage post-training (flow matching + DPO physics preference alignment) for physically plausible scene continuations.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Two-stage post-training (flow matching + DPO physics preference alignment) for physically plausible scene continuations.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
    subgraph ST1["第一阶段: 物理一致性增强 (Wan2.2-I2V-A14B 基础上)"]
        direction TB
        COND["条件视频 + 零填充帧 → Wan-VAE 编码为条件 latent<br/>二值掩码区分保留帧/生成帧, 与噪声 latent 沿通道拼接"] --> DITV["Wan DiT 去噪<br/>末帧 CLIP 特征经 3 层 MLP, 解耦 cross-attention 注入"]
        DATA["OpenVid-1M: CLIP 相邻帧相似度 + UniMatch 光流 两道过滤"] --> FM["流匹配 (rectified flow) 渐进式分辨率/时长课程训练"]
        DITV --> FM
    end
    ST1 -->|"得到 I2V 与 V2V 通用基础模型"| BASE["冻结基础模型 + LoRA 适配器 (策略 π) / 参考模型 ref"]
    subgraph ST2["第二阶段: 用 DPO 强制物理定律"]
        direction TB
        HUM["TI2V 物理基准的人工评分 (SA / PTV / persistence)"] --> PAIR["偏好对流水线 T0→T1→T2→T3<br/>聚合分 → 配对(分差≥1.0) → 条件图过滤 → 类别均衡 1,000 对"]
        PAIR --> DPO["Diffusion DPO 损失, 仅训练高噪声时间窗"]
    end
    BASE --> DPO
    DPO --> PW["PhyWorld"]
    PW --> EVAL["评测: 微调 Qwen3.5-9B 视频-语言评委<br/>逐维度独立打分 (SA / PTV / persistence / 各物理定律)"]
```

图依据：论文 §3 方法（Fig.1 / §3.1–3.3）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 085/571 |
| 分组 | 42 Visual / Video World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2605.19242> |

## 核心机制（归纳）

### 策展导读要点

Two-stage post-training (flow matching + DPO physics preference alignment) for physically plausible scene continuations.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.19242) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **42 Visual / Video World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「PhyWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **42 Visual / Video World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2605.19242 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2605_19242_phyworld-physics-faithful-world-model-fo.md`](../../sources/papers/sun_awesome_wm_2605_19242_phyworld-physics-faithful-world-model-fo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2605.19242>
- [arXiv PDF](https://arxiv.org/pdf/2605.19242)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1 物理一致性增强、3.2 强化学习物理定律约束、3.3 物理忠实性基准）；§4 实验以略读为准

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2605.19242)
