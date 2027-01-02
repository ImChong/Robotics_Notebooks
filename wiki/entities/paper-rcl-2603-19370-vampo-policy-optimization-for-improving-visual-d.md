---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2603.19370"
venue: "2026"
code: "https://github.com/OpenHelix-Team/VAMPO"
summary: "RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2603_19370_vampo-policy-optimization-for-improving.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2603_19370_vampo-policy-optimization-for-improving.md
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
  - "Zirui Ge"
  - "Pengxiang Ding"
  - "Baohua Yin"
  - "Qishen Wang"
  - "Zhiyong Xie"
  - "Yemin Wang"
  - "Jinbo Wang"
  - "Hengtao Li"
  - "Runze Suo"
  - "Wenxuan Song"
  - "Han Zhao"
  - "Shangke Lyu"
  - "Zhaoxin Fan"
  - "Haoang Li"
  - "Ran Cheng"
  - "Cheng Chi"
  - "Huibin Ge"
  - "Yaozhi Luo"
  - "Donglin Wang"
---

# VAMPO

**VAMPO: Policy Optimization for Improving Visual Dynamics in Video Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 513/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2603.19370v1 作者元数据](https://arxiv.org/abs/2603.19370v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["条件 c_v = 观测 o 与语言指令 l"] --> B["视频预测模型 VPM<br/>SVD 潜空间扩散，EDM 式采样"]
    B --> C["首个去噪步取预测视觉表征 h"]
    C --> D["动作生成模型 AGM<br/>以 h 与 l 为条件，输出动作序列"]
    B --> E["VAMPO 后训练：去噪过程视作 MDP"]
    E --> F["Euler Hybrid 采样<br/>仅首步 SDE 注入噪声，其余步确定性 ODE"]
    F --> G["每个条件采样 G 个未来潜表征"]
    G --> H["可验证奖励<br/>与专家未来潜表征的 L1 与余弦相似度"]
    H --> I["组内归一化优势 → GRPO 更新 VPM"]
    I --> B
```

图依据：论文 §2.2、§3.1–3.3 / Algorithm 1（VPM→AGM 的连接取自 §2.2 的两阶段范式）

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `OpenHelix-Team/VAMPO` 提供模型推理/评测/部署入口 `scripts/train_policy.sh`、`policy_evaluation/utils.py` 与 `policy_training/training.py`（代码检出 `load_class, load_evaluation_checkpoint, get_checkpoint_i_from_dir`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as scripts/train_policy.sh
    participant SRV as policy_evaluation/utils.py
    participant MOD as policy_training/training.py
    participant ROB as cv2
    CLI->>SRV: Start policy runner via load_class
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model load_evaluation_checkpoint
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 513/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2603.19370> |
| 代码/项目 | <https://github.com/OpenHelix-Team/VAMPO> |
| 子类 / 象限 | 策略后训练与WM-RL · 视觉规划与IDM · Q4 · Dual-system × IDM |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.19370) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「VAMPO」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2603_19370_vampo-policy-optimization-for-improving.md`](../../sources/papers/rcl_awesome_wam_2603_19370_vampo-policy-optimization-for-improving.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2603.19370>
- [arXiv PDF](https://arxiv.org/pdf/2603.19370)：已通读方法部分（实验与附录以略读为准）：§2.2 潜空间范式实例化、§3 方法（问题形式化、Euler Hybrid 采样、GRPO 与奖励）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2603.19370)
