---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2607.20175"
summary: "Experiments show that PerceptDrive achieves state-of-the-art performance with 90.4 PDMS on NAVSIM v1 and 90.2 EPDMS on NAVSIM v2, outperforming existing methods."
original: ../../sources/papers/rcl_awesome_wam_2607_20175_perceptdrive-perception-prior-world-acti.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2607_20175_perceptdrive-perception-prior-world-acti.md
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
  - "Yushan Liu"
  - "Tianxiong Lv"
  - "Bohua Wang"
  - "Hangqi Fan"
  - "Chenxu Zhao"
  - "He Zheng"
  - "Xuchang Zhong"
  - "Yifan Xie"
  - "Congyang Zhao"
  - "Zhihao Liao"
  - "Leigang Luo"
  - "Yang Cai"
  - "Xiao-Ping Zhang"
  - "Wenbo Ding"
---

# PerceptDrive

**PerceptDrive: Perception Prior World-Action Modeling with Adaptive Expert Routing for End-to-End Autonomous Driving** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 449/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.20175v1 作者元数据](https://arxiv.org/abs/2607.20175v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Experiments show that PerceptDrive achieves state-of-the-art performance with 90.4 PDMS on NAVSIM v1 and 90.2 EPDMS on NAVSIM v2, outperforming existing methods.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Experiments show that PerceptDrive achieves state-of-the-art performance with 90.4 PDMS on NAVSIM v1 and 90.2 EPDMS on NAVSIM v2, outperforming existing methods.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["输入：前视图像历史 I_t、自车状态 e_t、导航指令 c_t"] --> VLM["冻结感知 provider：驾驶适配的 InternVL3-2B，[GEO]/[SEM]/[DYN] 专家槽 → 高层表示 H_t"]
    OBS --> VJ["冻结 V-JEPA 2-L 视频编码器 → 稠密观测 latent F_t"]
    D1["阶段 1a：驾驶 QA 全量微调（LM 损失）"] --> D2["阶段 1b：多教师蒸馏 VGGT / V-JEPA 2 ViT-g / Wan 2.1，之后合并 LoRA 并冻结"]
    D2 --> VLM
    VLM --> POOL["投影并拼接为 perception pool P_t"]
    VJ --> POOL
    POOL --> QB["可学习 query banks（全局、动作、时序，以及 geo / sem / dyn 三个专家分支）经共享 cross-attention 读取"]
    QB --> BB["双向 Transformer 骨干 Ψ，融合 ego 状态与指令 embedding"]
    BB --> SC["场景向量 s_t"]
    SC --> ROUTER["两层 MLP 路由器：softmax 软门控 α，加权混合三个专家条件 → ĉ_exp"]
    BB --> RET["训练期 retention 探针：令各专家分支读出贴近各自 provider 先验"]
    BB --> FUT["future head：预测未来约 2 s 的冻结编码器 latent（动作无关 v̂_free）"]
    ROUTER --> ACTOR["flow-matching actor：以 ĉ_act、ĉ_exp 与 v̂_free 为条件"]
    FUT --> ACTOR
    ACTOR --> TRAJ["单条轨迹：H=8 个路点（4 s）"]
    SC --> PRIV["仅训练：特权规则子指标监督（辅助质量回归 + 路由器蒸馏）；推理时不使用，无需候选打分或重排"]
```

图依据：论文 §3 Method（§3.1–§3.4）与 Fig. 2。

## 核心机制（归纳）

### 策展导读要点

Experiments show that PerceptDrive achieves state-of-the-art performance with 90.4 PDMS on NAVSIM v1 and 90.2 EPDMS on NAVSIM v2, outperforming existing methods.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 449/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2607.20175> |
| 子类 / 象限 | 自动驾驶 · 潜空间预测与JEPA · 视觉规划与IDM · Q4 · Dual-system × IDM |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.20175) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「PerceptDrive」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2607_20175_perceptdrive-perception-prior-world-acti.md`](../../sources/papers/rcl_awesome_wam_2607_20175_perceptdrive-perception-prior-world-acti.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2607.20175>
- [arXiv PDF](https://arxiv.org/pdf/2607.20175)：已通读方法部分（实验与附录以略读为准）：§3 Method（§3.1–§3.4）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2607.20175)
