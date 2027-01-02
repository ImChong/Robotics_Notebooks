---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.03682"
venue: "2026"
code: "https://github.com/mingti-org/phyai"
summary: "To unify them, we build PhyAI, a Physical AI inference engine with a single runtime that keeps architecture-specific conditioning, solver, cache, and output logic in model adapters while sharing graph execution, kernels,"
original: ../../sources/papers/rcl_awesome_wam_2608_03682_phyai-real-time-physical-ai-at-the-edge.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_03682_phyai-real-time-physical-ai-at-the-edge.md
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
  - "Chenghua Wang"
  - "Daliang Xu"
  - "Dongqi Cai"
  - "Duojin Sun"
  - "Hao Zhang"
  - "Haoze Qian"
  - "Huaiyuan Zhang"
  - "Jinshuo Cui"
  - "Junbo Cui"
  - "Kezhao Zhao"
  - "Longxi Gao"
  - "Mengwei Xu"
  - "Rongjie Yi"
  - "Ruixin Liu"
  - "Shangguang Wang"
  - "Tam Sikyuen"
  - "Tianyue Zhang"
  - "Weikai Xie"
  - "Xuanzhe Liu"
  - "Yingying Qin"
  - "Yiwen Lu"
  - "Yuan Yao"
  - "Yuezhi Zu"
  - "Yunhan Guo"
  - "Yuxin Zheng"
  - "Ziqi Guo"
---

# PhyAI

**PhyAI: Real-Time Physical AI at the Edge, Scalable Rollouts in the Cloud** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 212/564** 篇，分组 **Related resources**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.03682v3 作者元数据](https://arxiv.org/abs/2608.03682v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

To unify them, we build PhyAI, a Physical AI inference engine with a single runtime that keeps architecture-specific conditioning, solver, cache, and output logic in model adapters while sharing graph execution, kernels, memory management, and parallel services. PhyAI achieves 1.40x-4.65x speedups over the official...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- To unify them, we build PhyAI, a Physical AI inference engine with a single runtime that keeps architecture-specific conditioning, solver, cache, and output logic in model adapters while sharing graph execution, kernels, memory management, and parallel services. PhyAI achieves 1.40x-4.65x speedups over the official...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OPT["离线：phyai-model-optimizer 量化模型（RTN）"] -.-> MOD
    REQ["推理请求（评测 / 云端 RL rollout / 边缘服务 / 机载）"] --> PRE["phyai-utils-tools 预处理"]
    PRE --> SCH["Scheduler：把请求分配给 Model Runner<br/>配置并行策略 DP / TP / CFG，划分设备组"]
    SCH --> RUN["Model Runner：持有请求可变状态<br/>中间缓冲、KV cache、CUDA Graph bucket；推进 solver / 生成循环并组装 action chunk"]
    RUN --> MOD["无状态 Modeling modules（模型适配器）<br/>多模态前缀编码、action expert、视频-动作联合生成"]
    MOD --> LAY["Layers 接口：融合算子与分布式算子"]
    LAY --> SEL["Operator selector：按矩阵形状、数据类型、加速器、执行配置选核"]
    SEL --> KER["phyai-kernel / 框架算子 / 外部库内核"]
    KER --> HW["设备运行时与加速器硬件"]
    RUN --> POST["phyai-utils-tools 后处理 → 输出 action chunk"]
```

图依据：论文 §4.1 Overview / Fig.3（PhyAI 运行时分层与组件归属；并行执行细节见 §4.3 / Fig.4，图中未展开）。

## 核心机制（归纳）

### 策展导读要点

To unify them, we build PhyAI, a Physical AI inference engine with a single runtime that keeps architecture-specific conditioning, solver, cache, and output logic in model adapters while sharing graph execution, kernels, memory management, and parallel services. PhyAI achieves 1.40x-4.65x speedups over the official...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `mingti-org/phyai` 提供基准运行与评测脚本 `phyai-enactive/enactive/runtime/client/deploy.py`、`phyai-enactive/enactive/runtime/client/deploy_media.py` 与 `phyai-enactive/tools/training_eval_diagnostics/check_train_infer_contract.py`（检出入口符号 `run_one_episode, check_runtime_resolution`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as phyai-enactive/enactive/runtime/client/deploy.py
    participant HARN as phyai-enactive/enactive/runtime/client/deploy_me
    participant AGT as phyai-enactive/tools/training_eval_diagnostics/c
    participant MET as numpy
    RUN->>HARN: Load benchmark manifest and task suite via run_one_episode
    HARN->>AGT: Dispatch task observation and query check_runtime_resolution
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 212/564 |
| 分组 | Related resources |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2608.03682> |
| 代码/项目 | <https://github.com/mingti-org/phyai> |
| 子类 / 象限 | 综述与技术资源 · 训练优化与蒸馏 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.03682) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Related resources** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「PhyAI」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Related resources**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2608_03682_phyai-real-time-physical-ai-at-the-edge.md`](../../sources/papers/rcl_awesome_wam_2608_03682_phyai-real-time-physical-ai-at-the-edge.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.03682>
- [arXiv PDF](https://arxiv.org/pdf/2608.03682)：已通读方法部分（实验与附录以略读为准）：摘要、§4.1–§4.3（运行时架构、优化方法、并行执行）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.03682)
