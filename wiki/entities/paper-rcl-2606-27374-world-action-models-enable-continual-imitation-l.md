---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.27374"
venue: "2026"
code: "https://github.com/ManishGovind/REGEN"
summary: "We build on this generative capability to propose Recurrent Generative Replay (REGEN), a continual imitation learning framework that synthesizes pseudo-replay trajectories, enabling a robot policy to rehearse previously"
original: ../../sources/papers/rcl_awesome_wam_2606_27374_world-action-models-enable-continual-imi.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_27374_world-action-models-enable-continual-imi.md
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
  - "Manish Kumar Govind"
  - "Dominick Reilly"
  - "Smit Patel"
  - "Hieu Le"
  - "Srijan Das"
---

# World Action Models Enable Continual Imitation Learning with Recurrent Genera...

**World Action Models Enable Continual Imitation Learning with Recurrent Generative Replays** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 543/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.27374v1 作者元数据](https://arxiv.org/abs/2606.27374v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We build on this generative capability to propose Recurrent Generative Replay (REGEN), a continual imitation learning framework that synthesizes pseudo-replay trajectories, enabling a robot policy to rehearse previously learned tasks without storing their original human demonstrations.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We build on this generative capability to propose Recurrent Generative Replay (REGEN), a continual imitation learning framework that synthesizes pseudo-replay trajectories, enabling a robot policy to rehearse previously learned tasks without storing their original human demonstrations.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  P["预训练 WAM 策略 π_θ<br/>(同时预测动作块与未来观测)"]
  N["新任务 T_k 示范 D_k"] --> INIT["初始化阶段 0≤t<H<br/>输入取自 D_k 的真实观测"]
  L["旧任务语言指令 ℓ_i<br/>(不保留旧任务轨迹)"] --> INIT
  INIT --> GEN["递归生成阶段 H≤t≤T_max<br/>π_θ 输出 (动作块, 未来观测)<br/>生成观测回灌作下一步输入"]
  P --> GEN
  GEN -->|"未结束"| GEN
  GEN --> TERM{"终止: 达 T_max 或<br/>goal reward 连续 3 步 >0.99<br/>且至少一次为 1.0"}
  TERM --> PT["伪轨迹 τ_i<br/>(观测, 动作块首个动作)"]
  PT --> R["R_k = 全部旧任务伪轨迹"]
  R --> U["D_k+ = D_k ∪ R_k"]
  N --> U
  U --> BC["行为克隆 L_BC 更新策略"]
  BC --> P2["更新后策略 π_θk"]
```

图依据：论文 §4.1–§4.2、Fig. 2

## 核心机制（归纳）

### 策展导读要点

We build on this generative capability to propose Recurrent Generative Replay (REGEN), a continual imitation learning framework that synthesizes pseudo-replay trajectories, enabling a robot policy to rehearse previously learned tasks without storing their original human demonstrations.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `ManishGovind/REGEN` 提供模型推理/评测/部署入口 `cosmos_policy/experiments/robot/aloha/run_aloha_eval.py`、`cosmos_policy/_src/predict2/inference/interpolator_cli.py` 与 `cosmos_policy/experiments/robot/libero/run_libero_eval.py`。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as cosmos_policy/experiments/robot/aloha/run_aloha_
    participant SRV as cosmos_policy/_src/predict2/inference/interpolat
    participant MOD as cosmos_policy/experiments/robot/libero/run_liber
    participant ROB as Checkpoint/Output
    CLI->>SRV: Start policy runner via main
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model CoreModule
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 543/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2606.27374> |
| 代码/项目 | <https://github.com/ManishGovind/REGEN> |
| 子类 / 象限 | 联合视频动作建模 · 记忆与长时序 · 泛化与动作对齐 · Q1 · One Model × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.27374) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「World Action Models Enable Continual Imitation Learning with Recurrent Genera...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2606_27374_world-action-models-enable-continual-imi.md`](../../sources/papers/rcl_awesome_wam_2606_27374_world-action-models-enable-continual-imi.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.27374>
- [arXiv PDF](https://arxiv.org/pdf/2606.27374)：已通读方法部分（实验与附录以略读为准）：§4 方法（4.1–4.2）；§5 实验设定略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.27374)
