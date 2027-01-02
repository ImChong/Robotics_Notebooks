---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2607.28405"
summary: "We present QuantWAMs, a PTQ framework that aligns quantization decisions with the calibration context defined by model structure, rollout distribution, and task objective."
original: ../../sources/papers/rcl_awesome_wam_2607_28405_quantwams-calibrating-at-the-right-granu.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2607_28405_quantwams-calibrating-at-the-right-granu.md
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
  - "Jiacheng Zhou"
  - "Jinfan Lv"
  - "Ruixuan Li"
  - "Longtai Zhang"
  - "Yan Wang"
  - "Wenqiang Zhang"
  - "Lizhe Qi"
---

# QuantWAMs

**QuantWAMs: Calibrating at the Right Granularity for World Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 457/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.28405v1 作者元数据](https://arxiv.org/abs/2607.28405v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We present QuantWAMs, a PTQ framework that aligns quantization decisions with the calibration context defined by model structure, rollout distribution, and task objective.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We present QuantWAMs, a PTQ framework that aligns quantization decisions with the calibration context defined by model structure, rollout distribution, and task objective.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    CKPT["已发布的预训练 WAM（Fast-WAM 双流 MoT / LingBot-VA 共享主干）：FP16，不更新权重"] --> CAL["32 条训练轨迹作为校准集"]
    CAL --> A1["3.1 共享基底异常值校准：按架构给出候选分组，仅在坐标兼容的模块间共享"]
    A1 --> A2["公共 Hadamard 旋转 + 各上下文的对角平滑 S_i，统计通道能量并 pooled"]
    A2 --> A3["按 N_cal 与 N* 判断是否 pooling，取 Top-K 通道保持 FP16，其余激活量化到 A4"]
    CAL --> B1["3.2 协同训练目标显著性：视频与动作损失联合 λv·ℓv + λa·ℓa 的梯度"]
    B1 --> B2["Kronecker-factored empirical Fisher 估计各层 bit 失真，得到升位收益 B_L"]
    B2 --> B3["按层总分升级前 20% 的候选 Linear 到更高权重精度（GPTQ 补偿）"]
    ROLL["32 条 FP16 闭环 rollout（与校准集轨迹不重叠）"] --> C1["3.3 固定干预真实 rollout 审计：恢复快照，在统一未保护干预 q0 下 replay"]
    C1 --> C2["逐去噪步敏感度 S_ref，取 Top-K 步作为受保护步 T_replay"]
    C2 --> C3["在独立验证集上确定去噪步精度调度并冻结"]
    A3 --> Q["量化后的 WAM（W4A4 为主）"]
    B3 --> Q
    C3 --> Q
    Q --> EVAL["RoboTwin 2.0 / LIBERO / AgiBot G2 真机闭环评测"]
```

图依据：论文 §3 Method（§3.1、§3.2、§3.3）、§4.1 与 Fig. 2。

## 核心机制（归纳）

### 策展导读要点

We present QuantWAMs, a PTQ framework that aligns quantization decisions with the calibration context defined by model structure, rollout distribution, and task objective.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 457/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2607.28405> |
| 项目页 | <https://quantwams.github.io/> |
| 子类 / 象限 | 高效推理与实时控制 · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.28405) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「QuantWAMs」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2607_28405_quantwams-calibrating-at-the-right-granu.md`](../../sources/papers/rcl_awesome_wam_2607_28405_quantwams-calibrating-at-the-right-granu.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2607.28405>
- [arXiv PDF](https://arxiv.org/pdf/2607.28405)：已通读方法部分（实验与附录以略读为准）：Introduction、§3 Method（§3.1–§3.3）、§4.1 实验设置

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2607.28405)
