---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2603.17808"
venue: "2026"
code: "https://github.com/RobbinW/EVA"
summary: "RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2603_17808_eva-aligning-video-world-models-with-exe.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2603_17808_eva-aligning-video-world-models-with-exe.md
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
  - "Ruixiang Wang"
  - "Qingming Liu"
  - "Yueci Deng"
  - "Guiliang Liu"
  - "Zhen Liu"
  - "Kui Jia"
---

# EVA: Inverse Dynamics Rewards for Video World Models（arXiv:2603.17808）

**EVA: Aligning Video World Models with Executable Robot Actions via Inverse Dynamics Rewards** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 335/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2603.17808v3 作者元数据](https://arxiv.org/abs/2603.17808v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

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
    A["观测窗口 o 与语言指令 ℓ"] --> B["flow-matching 视频生成器 p_θ<br/>VAE 潜空间，LoRA 微调"]
    B --> C["每个条件采样 G 条候选视频"]
    D["冻结 IDM f_φ<br/>由视频窗口回归关节位置指令<br/>（在机器人数据上监督训练）"] --> E
    C --> E["IDM 解码出关节指令序列<br/>计算速度 / 加速度 / jerk"]
    E --> F["Executability 奖励<br/>Huber 平滑惩罚 + 速度加速度限幅惩罚"]
    F --> G["组内归一化优势<br/>Flow-GRPO + KL 正则，仅更新 LoRA"]
    G --> B
    B --> H["部署：视频规划<br/>IDM 解码为机器人动作，执行后重规划"]
```

图依据：论文 §3、§4.1–4.3 / Fig.2

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `RobbinW/EVA` 提供基准运行与评测脚本 `main.py`、`flow_grpo/diffusers_patch/wan_pipeline_with_logprob.py` 与 `algorithms/wan/modules/clip.py`（检出入口符号 `QuickGELU, LayerNorm, SelfAttention`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as main.py
    participant HARN as flow_grpo/diffusers_patch/wan_pipeline_with_logp
    participant AGT as algorithms/wan/modules/clip.py
    participant MET as hydra
    RUN->>HARN: Load benchmark manifest and task suite via run_local
    HARN->>AGT: Dispatch task observation and query QuickGELU
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 335/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2603.17808> |
| 代码/项目 | <https://github.com/RobbinW/EVA> |
| 子类 / 象限 | 策略后训练与WM-RL · 视觉规划与IDM · Q4 · Dual-system × IDM |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.17808) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EVA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2603_17808_eva-aligning-video-world-models-with-exe.md`](../../sources/papers/rcl_awesome_wam_2603_17808_eva-aligning-video-world-models-with-exe.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2603.17808>
- [arXiv PDF](https://arxiv.org/pdf/2603.17808)：已通读方法部分（实验与附录以略读为准）：§3 问题设定、§4 Executable Video Alignment（4.1–4.3）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2603.17808)
