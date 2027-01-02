---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.07468"
code: "https://github.com/H-EmbodVis/SimWAM"
summary: "We present SimWAM, a simple yet effective WAM that leverages future-video prediction as a training-time supervision signal. Our SimWAM achieves 91.5 PDMS on NAVSIM, surpasses state-of-the-art WAM-based planners with subs"
original: ../../sources/papers/rcl_awesome_wam_2608_07468_simwam-a-simple-world-action-model-for-e.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_07468_simwam-a-simple-world-action-model-for-e.md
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
  - "Zongchuang Zhao"
  - "Xin Zhou"
  - "Tianyang Xu"
  - "Zhengyang Sun"
  - "Kaixuan Zhou"
  - "Yu Wu"
  - "Honglin Li"
  - "Dingkang Liang"
  - "Xiang Bai"
---

# SimWAM

**SimWAM: A Simple World Action Model for End-to-End Autonomous Driving** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 481/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.07468v5 作者元数据](https://arxiv.org/abs/2608.07468v5)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We present SimWAM, a simple yet effective WAM that leverages future-video prediction as a training-time supervision signal. Our SimWAM achieves 91.5 PDMS on NAVSIM, surpasses state-of-the-art WAM-based planners with substantially lower latency, and transfers zero-shot to nuScenes.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We present SimWAM, a simple yet effective WAM that leverages future-video prediction as a training-time supervision signal. Our SimWAM achieves 91.5 PDMS on NAVSIM, surpasses state-of-the-art WAM-based planners with substantially lower latency, and transfers zero-shot to nuScenes.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["前视相机当前帧 o_t + 自车状态 s_t + 导航指令 l"] --> VAEc["视频 VAE 编码当前帧 z(o_t)，作为干净条件"]
    IN --> T5["T5 文本编码器编码导航指令，经 cross-attention 注入"]
    IN --> MLP["自车状态经小 MLP 嵌入"]
    VAEc --> VDIT["视频专家 Video DiT（Wan2.2-5B 初始化）"]
    T5 --> VDIT
    FUT["N 帧未来帧（加噪，仅训练）"] --> VDIT
    VDIT -->|"共享注意力：只传递当前帧表示"| ADIT["动作专家 Action DiT（hidden 1024，flow matching）"]
    MLP --> ADIT
    NA["带噪轨迹"] --> ADIT
    FUT -.->|"隔离注意力掩码：动作 token 看不到未来帧 token"| ADIT
    ADIT --> TRAJ["自车轨迹 a_t+1:t+H（x, y, 航向）"]
    VDIT --> LV["未来帧 flow matching 损失 L_vid"]
    ADIT --> LA["轨迹 flow matching 损失 L_act"]
    LV --> CO["联合训练：L = L_act + λ · L_vid"]
    LA --> CO
    TRAJ --> RL["强化学习：SDE 仅在去噪最后 3 步采样，G 个候选，按驾驶奖励做组相对优势（GRPO 类）+ 锚定正则"]
    RL --> ADIT
    TRAJ --> INF["推理与 RL 时不生成未来帧，直接输出轨迹"]
```

图依据：论文 §4.1 模型架构、§4.2 强化学习 / Fig.2。

## 核心机制（归纳）

### 策展导读要点

We present SimWAM, a simple yet effective WAM that leverages future-video prediction as a training-time supervision signal. Our SimWAM achieves 91.5 PDMS on NAVSIM, surpasses state-of-the-art WAM-based planners with substantially lower latency, and transfers zero-shot to nuScenes.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `H-EmbodVis/SimWAM` 提供基准运行与评测脚本 `navsim/scripts/evaluation/run_metric_caching_train.sh`、`navsim_v2/scripts/evaluation/run_npy_trajectory_agent_pdm_score_evaluation.sh` 与 `scripts/train_waymo_zero1_torchrun.sh`。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as navsim/scripts/evaluation/run_metric_caching_tra
    participant HARN as navsim_v2/scripts/evaluation/run_npy_trajectory_
    participant AGT as scripts/train_waymo_zero1_torchrun.sh
    participant MET as Checkpoint/Output
    RUN->>HARN: Load benchmark manifest and task suite via run
    HARN->>AGT: Dispatch task observation and query CoreModule
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 481/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.07468> |
| 代码/项目 | <https://github.com/H-EmbodVis/SimWAM> |
| 子类 / 象限 | 自动驾驶 · 高效推理与实时控制 · 策略后训练与WM-RL · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.07468) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「SimWAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2608_07468_simwam-a-simple-world-action-model-for-e.md`](../../sources/papers/rcl_awesome_wam_2608_07468_simwam-a-simple-world-action-model-for-e.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.07468>
- [arXiv PDF](https://arxiv.org/pdf/2608.07468)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 Preliminary、§4 Method（4.1–4.3）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.07468)
