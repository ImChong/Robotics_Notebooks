---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.12987"
code: "https://github.com/dlcv-team/latent-world-models-av"
summary: "Action-conditioned world models let an autonomous vehicle predict future camera scenes from its own planned controls, enabling planning and simulation without real-world rollouts, but at compact, trainable scale the futu"
original: ../../sources/papers/rcl_awesome_wam_2606_12987_diffusion-transformer-world-action-model.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_12987_diffusion-transformer-world-action-model.md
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
  - "Ruslan Sharifullin"
  - "Benjamin Jiang"
  - "Kai Xi Chew"
institutions: [stanford]
---

# Diffusion Transformer World-Action Model for AV Scene Prediction

**Diffusion Transformer World-Action Model for AV Scene Prediction** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 011/564** 篇，分组 **Benchmarks & simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.12987v1 作者元数据](https://arxiv.org/abs/2606.12987v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2606.12987v1 同版本原文署名区](https://arxiv.org/html/2606.12987v1)，核对论文标题；明确匹配的已注册机构：Stanford University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

Action-conditioned world models let an autonomous vehicle predict future camera scenes from its own planned controls, enabling planning and simulation without real-world rollouts, but at compact, trainable scale the futures are ambiguous and the field's standard distortion metrics actively mislead: they reward a blu...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Action-conditioned world models let an autonomous vehicle predict future camera scenes from its own planned controls, enabling planning and simulation without real-world rollouts, but at compact, trainable scale the futures are ambiguous and the field's standard distortion metrics actively mislead: they reward a blu...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    X["前视相机帧 x_t（CAM_FRONT, 256×256）"] --> ENC["冻结 SD-VAE 编码器 → 32×32×4 latent z_t<br/>patchify 为 8×8 = 64 个空间 token"]
    A["自车动作 a(t+1:t+H)<br/>（steer, accel，z-score 归一化）"] --> FE["可学习 Fourier 动作嵌入 u"]
    ENC --> C["条件 c = 时间步 τ + 池化 z_t + 动作嵌入 u"]
    FE --> C
    ENC --> IN["输入 token：扩散模式为带噪未来 latent<br/>直接回归模式为复制的 z_t"]
    C --> DIT["Anchored VAE DiT（4 个 block，adaLN-Zero）<br/>预测残差 Δ_k"]
    IN --> DIT
    ENC -->|"残差锚点 z_t"| ADD["ẑ(t+k) = z_t + Δ_k"]
    DIT --> ADD
    ADD --> DEC["冻结 VAE 解码器 → 未来帧 x̂(t+1:t+H)"]
```

图依据：论文 §3、§4.2 / Fig.1（单次前向主模型；4.2 的 chain-anchor jump 模型未画入）

## 核心机制（归纳）

### 策展导读要点

Action-conditioned world models let an autonomous vehicle predict future camera scenes from its own planned controls, enabling planning and simulation without real-world rollouts, but at compact, trainable scale the futures are ambiguous and the field's standard distortion metrics actively mislead: they reward a blu...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `dlcv-team/latent-world-models-av` 提供模型推理/评测/部署入口 `scripts/inference/eval_ema_modal.py`、`scripts/inference/eval_actseq_modal.py` 与 `scripts/inference/eval_horizon_modal.py`（代码检出 `evaluate_ema_vs_raw, evaluate_one, run_visual_eval`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as scripts/inference/eval_ema_modal.py
    participant SRV as scripts/inference/eval_actseq_modal.py
    participant MOD as scripts/inference/eval_horizon_modal.py
    participant ROB as config
    CLI->>SRV: Start policy runner via evaluate_ema_vs_raw
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model evaluate_one
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 011/564 |
| 分组 | Benchmarks & simulators |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2606.12987> |
| 代码/项目 | <https://github.com/dlcv-team/latent-world-models-av> |
| 子类 / 象限 | 神经世界模拟器 · 自动驾驶 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.12987) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Benchmarks & simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Diffusion Transformer World-Action Model for AV Scene Prediction」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Benchmarks & simulators**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2606_12987_diffusion-transformer-world-action-model.md`](../../sources/papers/rcl_awesome_wam_2606_12987_diffusion-transformer-world-action-model.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.12987>
- [arXiv PDF](https://arxiv.org/pdf/2606.12987)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 Dataset and Features、§4.1–4.3 Methods（实验 §5 略读）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.12987)
