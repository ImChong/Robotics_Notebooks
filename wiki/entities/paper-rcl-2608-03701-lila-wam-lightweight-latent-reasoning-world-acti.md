---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.03701"
code: "https://github.com/teee000/LiLa-WAM"
summary: "In this work, we propose LiLa-WAM, a lightweight world-action model that reasons about the future in a compact latent space and can be trained end-to-end on a single 24GB GPU."
original: ../../sources/papers/rcl_awesome_wam_2608_03701_lila-wam-lightweight-latent-reasoning-wo.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_03701_lila-wam-lightweight-latent-reasoning-wo.md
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
  - "Fan Yang"
  - "Yuting Su"
  - "Xiaobo Wang"
  - "Yuncheng You"
  - "Fugui Fan"
  - "Yuting Wu"
  - "Minghui Wu"
  - "Chenxu Zhao"
  - "JiaHong Ning"
  - "Peiguang Jing"
---

# LiLa-WAM

**LiLa-WAM: Lightweight Latent Reasoning World-Action Model for Robotic Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 418/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.03701v1 作者元数据](https://arxiv.org/abs/2608.03701v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

In this work, we propose LiLa-WAM, a lightweight world-action model that reasons about the future in a compact latent space and can be trained end-to-end on a single 24GB GPU.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- In this work, we propose LiLa-WAM, a lightweight world-action model that reasons about the future in a compact latent space and can be trained end-to-end on a single 24GB GPU.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["当前图像 o_t"] --> ENC["冻结 DINOv3 编码器 V<br/>取多层 patch 特征，通道拼接后线性投影到专家宽度 D"]
    ENC --> AD["查询式 adapter A（可学习 query 交替自注意力/交叉注意力）<br/>压缩为 N_q 个 token：Z_v"]
    DEM["任务 τ 的示范 episodes：首帧与末帧的全局图像嵌入"] --> VTT["Visual Transition Token：末帧嵌入减首帧嵌入，对 episode 取均值"]
    VTT --> MLP["轻量 MLP 投影得任务 token c_τ（无需语言与目标帧）"]
    Q["本体状态 q_t → Z_q"] --> SEQ
    NZ["带噪动作 chunk → Z_a"] --> SEQ
    MLP --> SEQ
    AD --> SEQ["拼成单一 token 序列 [Z_a; Z_q; c_τ; Z_v]"]
    SEQ --> DIT["Foresight-aware Action Expert（L 层 DiT，flow matching）"]
    DIT --> VEL["动作 token 位置 → 线性头 → 速度场 → 动作 chunk"]
    DIT --> FUT["观测侧输出 → 预测未来潜变量 z_t+Δ"]
    FUT --> DEC["Q-Former 式解码器 D（仅训练使用）"]
    DEC --> LFF["与冻结 V 对真实未来帧 o_t+Δ 提取的 patch 特征做逐 token 余弦损失 L_ff"]
    VEL --> LFM["flow matching 损失 L_fm"]
    LFM --> LOSS["端到端：L = L_fm + λ_ff · L_ff"]
    LFF --> LOSS
    LOSS --> INF["推理：丢弃解码器，选目标任务的 VTT，单次前向同时得到动作与未来感知潜变量"]
```

图依据：论文 §3.1–§3.4（Foresight-Aware Action Expert、Visual Transition Token、训练目标）。

## 核心机制（归纳）

### 策展导读要点

In this work, we propose LiLa-WAM, a lightweight world-action model that reasons about the future in a compact latent space and can be trained end-to-end on a single 24GB GPU.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `teee000/LiLa-WAM` 提供模型推理/评测/部署入口 `robotwin_infer.py`、`eval.sh` 与 `train.py`（代码检出 `RobotWinInference, LossLogger, bspline_smooth`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as robotwin_infer.py
    participant SRV as eval.sh
    participant MOD as train.py
    participant ROB as torch
    CLI->>SRV: Start policy runner via bspline_smooth
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model RobotWinInference
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 418/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.03701> |
| 代码/项目 | <https://github.com/teee000/LiLa-WAM> |
| 子类 / 象限 | 潜空间预测与JEPA · 联合视频动作建模 · 高效推理与实时控制 · Q1 · One Model × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.03701) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「LiLa-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2608_03701_lila-wam-lightweight-latent-reasoning-wo.md`](../../sources/papers/rcl_awesome_wam_2608_03701_lila-wam-lightweight-latent-reasoning-wo.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.03701>
- [arXiv PDF](https://arxiv.org/pdf/2608.03701)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 方法（3.1–3.4）、§4.1 实现细节

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.03701)
