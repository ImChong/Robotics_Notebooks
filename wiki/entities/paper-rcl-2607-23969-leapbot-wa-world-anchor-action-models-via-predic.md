---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2607.23969"
summary: "In this paper, we propose LeapBot-WA, which establishes a novel Predictive-Latent paradigm for WAMs by operationalizing the Joint-Embedding Predictive Architecture (JEPA) as a World-Anchor. To bridge the modality gap bet"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2607_23969_leapbot-wa-world-anchor-action-models-vi.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2607_23969_leapbot-wa-world-anchor-action-models-vi.md
authors:
  - "Pei Liu"
  - "Nan Zheng"
  - "Lang Zhang"
  - "Daojie Peng"
  - "Yanan Zhang"
  - "Feilong Kong"
  - "Mingyue Feng"
  - "Jiachao Liu"
  - "Yaonong Wang"
  - "Qifeng Chen"
  - "Jun Ma"
---

# LeapBot-WA

**LeapBot-WA: World-Anchor Action Models via Predictive Latent Alignments** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 405/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.23969v2 作者元数据](https://arxiv.org/abs/2607.23969v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

In this paper, we propose LeapBot-WA, which establishes a novel Predictive-Latent paradigm for WAMs by operationalizing the Joint-Embedding Predictive Architecture (JEPA) as a World-Anchor. To bridge the modality gap between non-Gaussian predictive features and diffusion priors, we introduce the Isotropic Semantic A...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- In this paper, we propose LeapBot-WA, which establishes a novel Predictive-Latent paradigm for WAMs by operationalizing the Joint-Embedding Predictive Architecture (JEPA) as a World-Anchor. To bridge the modality gap between non-Gaussian predictive features and diffusion priors, we introduce the Isotropic Semantic A...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    S1["阶段 I：对 Predictive Anchor（V-JEPA 2.1）做机器人轨迹上的 domain-adaptive LoRA 微调"] --> S2["阶段 II：训练 ISAE（重建 + KL + SIGReg 各向同性正则）"]
    S2 --> S3["阶段 III：Asymmetric MoT 联合 flow matching"]
    OBS["多视角观测 o"] --> PA["Predictive Anchor（微调 JEPA）→ 语义 token F(v)"]
    PA --> ISAE["ISAE 编码为 96 维各向同性 latent z（扩散友好）"]
    ISAE --> VIEW["View-aware residual：每个视角加可学习视角残差，再进入 Anchor DiT"]
    CTX["共享上下文 c = Ψenc(语言 l, 本体状态 s)"] --> ANC
    CTX --> ACT
    VIEW --> ANC["Anchor DiT：意图条件的世界模型，预测语义 latent 的未来演化（不读动作 token）"]
    ANC -->|"非对称掩码：动作读语义 token"| ACT["Action DiT：对动作轨迹 a 做 flow matching 去噪"]
    ACT --> LOSS["训练损失 = λa·L_action + λs·L_semantic + λf·L_future（可选）"]
    ANC --> LOSS
    ISAE --> CACHE["推理：仅用当前观测 o0 计算一次语义 token 作为 expert cache H_s,cache"]
    CACHE --> ACT
    ACT --> OUT["输出动作；推理时不运行未来语义想象分支"]
```

图依据：论文 §Methodology（Framework Overview、ISAE、View-Aware Residual Conditioning、Intent-Conditioned Dynamics Modeling、Asymmetric Latent Dynamics Distillation）、§Implementation Details 与 Fig. 1–3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 405/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2607.23969> |
| 子类 / 象限 | 潜空间预测与JEPA · 高效推理与实时控制 · 四象限外 |

## 核心机制（归纳）

### 策展导读要点

In this paper, we propose LeapBot-WA, which establishes a novel Predictive-Latent paradigm for WAMs by operationalizing the Joint-Embedding Predictive Architecture (JEPA) as a World-Anchor. To bridge the modality gap between non-Gaussian predictive features and diffusion priors, we introduce the Isotropic Semantic A...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.23969) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「LeapBot-WA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **清单/论文落地检查**：实施前先核对 `arXiv:2607.23969` 中 JEPA 预测隐空间到扩散先验（ISAE）与非对称潜在动力学蒸馏的损失权重及投影维度配置，目前实体未声明公开官方源码，复现需自建观测编码器与扩散动作头。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2607.23969` 的论文实体节点，清单元数据与原文均未附带可运行官方代码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2607_23969_leapbot-wa-world-anchor-action-models-vi.md`](../../sources/papers/rcl_awesome_wam_2607_23969_leapbot-wa-world-anchor-action-models-vi.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2607.23969>
- [arXiv PDF](https://arxiv.org/pdf/2607.23969)：已通读方法部分（实验与附录以略读为准）：Methodology（Framework Overview、ISAE、View-Aware Residual、Intent-Conditioned Dynamics、Asymmetric Latent Dynamics Distillation）、Implementation Details

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2607.23969)
