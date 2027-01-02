---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2607.28993"
code: "https://github.com/Thu-WangMX/ST-WAM-Semantic-Temporal-World-Action-Model"
summary: "Rather than correcting the predicted futures, we propose Semantic-Temporal WAM (ST-WAM) to improve action robustness by using DINOv3 as a shared semantic representation for future prediction and history retrieval while r"
original: ../../sources/papers/rcl_awesome_wam_2607_28993_st-wam-semantic-temporal-world-action-mo.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2607_28993_st-wam-semantic-temporal-world-action-mo.md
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
  - "Mingxin Wang"
  - "Bin Hu"
  - "Bin Qian"
  - "Kaitao Jiang"
  - "Haoning Wu"
  - "Feng Yan"
  - "Bowen Jing"
  - "Ruiyang Hao"
  - "Enyi Wang"
  - "Kangning Niu"
  - "Yandan Yang"
  - "Mu Xu"
  - "Yan Wang"
  - "Houde Liu"
  - "Tianlun Li"
---

# ST-WAM

**ST-WAM: Semantic-Temporal World Action Model for Robust Manipulation under Visual Distribution Shifts** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 476/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.28993v1 作者元数据](https://arxiv.org/abs/2607.28993v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Rather than correcting the predicted futures, we propose Semantic-Temporal WAM (ST-WAM) to improve action robustness by using DINOv3 as a shared semantic representation for future prediction and history retrieval while retaining fine-grained VAE dynamics. It achieves 98.7% on LIBERO and 92.8% on RoboTwin 2.0; more i...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Rather than correcting the predicted futures, we propose Semantic-Temporal WAM (ST-WAM) to improve action robustness by using DINOv3 as a shared semantic representation for future prediction and history retrieval while retaining fine-grained VAE dynamics. It achieves 98.7% on LIBERO and 92.8% on RoboTwin 2.0; more i...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["当前多视角观测 o_t + 本体状态 s_t + 语言指令 ℓ"] --> ENC["冻结编码器：Wan2.2 VAE 与 DINOv3"]
    ENC --> ZV["VAE latent：当前 token 与未来目标"]
    ENC --> ZS["DINO feature：当前 token 与未来目标"]
    ZV --> MOT["三分支 Mixture-of-Transformers（分层混合注意力 + 结构化注意力掩码）"]
    ZS --> MOT
    HIST["最近 M 帧历史 H_t"] --> DINOH["冻结 DINOv3 patch 特征 + 线性投影 + 时间嵌入 = 历史 token R_t"]
    OBS --> QW["冻结 Qwen3-VL 隐状态 → N_I 个可学习 query 得到当前语义 token"]
    QW --> CAIR["CAIR：L 层 cross-attention，当前语义 token 为 query、R_t 为 key/value"]
    DINOH --> CAIR
    CAIR --> INTENT["short-horizon intent tokens I_t"]
    OBS --> CTX["上下文：T5(ℓ) + 本体 token"]
    CTX --> MOT
    MOT --> VF["视觉未来专家 Wan2.2 Video DiT：去噪未来 VAE latent（仅训练）"]
    MOT --> SF["语义未来专家：去噪未来 DINO 特征（仅训练）"]
    MOT --> AE["动作专家：flow matching 去噪动作块 a_t:t+H-1"]
    INTENT -.->|"仅注入动作专家的 cross-attention"| AE
    AE --> OUT["推理时仅保留动作分支，输出动作块"]
```

图依据：论文 §Methodology（Problem Formulation / Dual-Space Future Experts / Current-Anchored Intent Retrieval / Joint Flow-Matching Objective）与 Fig. 2、Fig. 3。

## 核心机制（归纳）

### 策展导读要点

Rather than correcting the predicted futures, we propose Semantic-Temporal WAM (ST-WAM) to improve action robustness by using DINOv3 as a shared semantic representation for future prediction and history retrieval while retaining fine-grained VAE dynamics. It achieves 98.7% on LIBERO and 92.8% on RoboTwin 2.0; more i...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `Thu-WangMX/ST-WAM-Semantic-Temporal-World-Action-Model` 提供模型推理/评测/部署入口 `experiments/robotwin/fastwam_policy/deploy_policy.py`、`scripts/train.py` 与 `scripts/train_zero1.sh`（代码检出 `main`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as experiments/robotwin/fastwam_policy/deploy_polic
    participant SRV as scripts/train.py
    participant MOD as scripts/train_zero1.sh
    participant ROB as numpy
    CLI->>SRV: Start policy runner via main
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model CoreModule
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 476/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2607.28993> |
| 代码/项目 | <https://github.com/Thu-WangMX/ST-WAM-Semantic-Temporal-World-Action-Model> |
| 子类 / 象限 | 潜空间预测与JEPA · 记忆与长时序 · 高效推理与实时控制 · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.28993) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「ST-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2607_28993_st-wam-semantic-temporal-world-action-mo.md`](../../sources/papers/rcl_awesome_wam_2607_28993_st-wam-semantic-temporal-world-action-mo.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2607.28993>
- [arXiv PDF](https://arxiv.org/pdf/2607.28993)：已通读方法部分（实验与附录以略读为准）：Introduction、Methodology（Problem Formulation、DSFE、CAIR、Joint Flow-Matching Objective）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2607.28993)
