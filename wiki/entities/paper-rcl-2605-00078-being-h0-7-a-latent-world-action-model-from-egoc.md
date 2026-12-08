---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2026-12-07
arxiv: "2605.00078"
venue: "2026"
summary: "Being-H0.7 trains a robot policy to anticipate useful future information inside latent queries. A future-aware training branch aligns its hidden states with a deployable branch that sees only current context, avoiding vi"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2605_00078_being-h0-7-a-latent-world-action-model-f.md
  - ../../sources/papers/being_h07.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/being-h.md
original:
  - ../../sources/papers/being_h07.md
---

# Being-H0.7

**Being-H0.7: A Latent World-Action Model from Egocentric Videos** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 284/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Being-H0.7 trains a robot policy to anticipate useful future information inside latent queries. A future-aware training branch aligns its hidden states with a deployable branch that sees only current context, avoiding visual rollout during control. Strong benchmark and real-robot results support the complete system,...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Being-H0.7 trains a robot policy to anticipate useful future information inside latent queries. A future-aware training branch aligns its hidden states with a deployable branch that sees only current context, avoiding visual rollout during control. Strong benchmark and real-robot results support the complete system,...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
    CTX["共享上下文：指令 x、观测 o、状态 s"] --> P["先验分支 Prior：可学习 latent queries Q（K=16）"]
    CTX --> Q["后验分支 Posterior（仅训练）：未来观测经冻结 ViT + Perceiver resampler 得 K 个 future embeddings"]
    P --> M["单序列 Mixture-of-Transformers：Understanding Expert + Action Expert，dual-branch attention mask 隔离两分支"]
    Q --> M
    M --> A["两分支各自 flow-matching 生成动作块"]
    M --> AL["最后 L=9 层 latent 隐状态对齐 L_align + 防塌缩正则（范数、谱多样性）"]
    A --> LOSS["总损失 L = L_FM + w_align·L_align + L_reg"]
    AL --> LOSS
    P -.-> INF["推理：仅用先验分支，无需未来帧"]
```

图依据：论文 §3.1-3.3 / Fig. 2、Fig. 3、Eq. 1-8

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 284/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2605.00078> |
| 子类 / 象限 | 潜空间预测与JEPA |

## 核心机制（归纳）

### 策展导读要点

Being-H0.7 trains a robot policy to anticipate useful future information inside latent queries. A future-aware training branch aligns its hidden states with a deployable branch that sees only current context, avoiding visual rollout during control. Strong benchmark and real-robot results support the complete system,...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- **六项仿真基准（来源归档全文核对）：** LIBERO **99.2%**、LIBERO-plus 零样本 **82.1%** / 微调 **84.8%**、RoboCasa-50 **62.1%**、GR1 **49.2%**、CALVIN **4.67 / 4.48**、RoboTwin 2.0 **90.2 / 89.6**；三真机平台（PND Adam-U / Unitree G1+AMO / Franka FR3，配 Linkerbot O6）12 项盲测全面领先 $\pi_{0.5}$ / Being-H0.5 / Fast-WAM，配合客户端 **UAC** 达成 **3–4 ms/step** 在线步长控制延迟。
- **开源状态：** 官方仓库 [BeingBeyond/Being-H](https://github.com/BeingBeyond/Being-H)（`Being-H07/README.md` @ `27ec67b`）截至 2026-11-21 仅含说明文档，未释出 H0.7 源码与权重。
- 评测口径与具体细节以 [原文 / 研究页](https://arxiv.org/abs/2605.00078) 与 [完整来源归档](../../sources/papers/being_h07.md) 为准。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Being-H0.7」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**不适用**。上游 H0.7 目录仅提供说明，目前训练与推理代码待发布。已开放的 H0.5 服务属于其他模型。

> 核对依据（2026-12-07）：[`BeingBeyond/Being-H@292ef868`](https://github.com/BeingBeyond/Being-H/tree/292ef8687c4f0c2870ec2435438ce9e0e443a83c) 的 [`README.md`](https://github.com/BeingBeyond/Being-H/blob/292ef8687c4f0c2870ec2435438ce9e0e443a83c/README.md)、[`Being-H07/README.md`](https://github.com/BeingBeyond/Being-H/blob/292ef8687c4f0c2870ec2435438ce9e0e443a83c/Being-H07/README.md)。

## 常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

比较时分开标记可看未来的后验分支和部署先验，并单列先验推理延迟。

## 局限

潜推理压缩了未来表征，像素层生成质量不能直接解释控制收益。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/being-h.md)

- [`sources/papers/rcl_awesome_wam_2605_00078_being-h0-7-a-latent-world-action-model-f.md`](../../sources/papers/rcl_awesome_wam_2605_00078_being-h0-7-a-latent-world-action-model-f.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2605.00078>
- [`sources/papers/being_h07.md`](../../sources/papers/being_h07.md) — `arXiv:2605.00078v1` 全文核对（双分支 MoT、Frobenius 对齐与范数/谱熵正则、6 项仿真/12 项真机盲测与 UAC 延迟）
- [arXiv PDF](https://arxiv.org/pdf/2605.00078)：已通读 §1–§5 全文与研究页 `being-h07`（方法细节、实验数字与代码仓状态）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2605.00078)
