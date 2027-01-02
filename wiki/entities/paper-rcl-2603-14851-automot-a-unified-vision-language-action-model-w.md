---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2603.14851"
venue: "ICML 2026"
code: "https://github.com/OscarHuangWind/AutoMoT"
summary: "RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2603_14851_automot-a-unified-vision-language-action.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2603_14851_automot-a-unified-vision-language-action.md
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
  - "Wenhui Huang"
  - "Songyan Zhang"
  - "Qihang Huang"
  - "Zhidong Wang"
  - "Zhiqi Mao"
  - "Collister Chua"
  - "Zhan Chen"
  - "Long Chen"
  - "Chen Lv"
institutions: [ntu, harvard]
---

# AutoMoT

**AutoMoT: A Unified Vision-Language-Action Model with Asynchronous Mixture-of-Transformers for End-to-End Autonomous Driving** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 227/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2603.14851v3 作者元数据](https://arxiv.org/abs/2603.14851v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2603.14851v3 同版本原文署名区](https://arxiv.org/html/2603.14851v3)，核对论文标题；明确匹配的已注册机构：Nanyang Technological University、Harvard University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["多视角多帧 RGB + 文本 prompt<br/>LiDAR BEV 特征 + 自车状态与历史"] --> UE["Understanding Expert（UE）<br/>Qwen3-VL-4B，全程冻结<br/>场景理解与 CoT 推理"]
    UE -->|"低频更新 layer-wise K/V"| KV["共享 KV cache<br/>C_τ(t)"]
    IN --> AE["Action Expert（AE，约 1.6B，从头训练）<br/>action queries + RGB + BEV<br/>在共享注意力空间内 joint attention"]
    KV -->|"拼接 UE 的 K/V 与 AE 的 K/V"| AE
    AE --> D["语义 meta-action 决策<br/>未来 3 s，1 s 间隔"]
    AE --> TP["时间 waypoints 与空间 route points 提议"]
    TP --> AR["Action Refiner：DiT + Mixture-of-Attention<br/>以 AE 轨迹为先验，截断反向去噪"]
    AE -->|"latent decision states"| AR
    IN -->|"BEV 特征"| AR
    AR --> OUT["精修后的轨迹"]
```

图依据：论文 §3.1 Network Architecture / Fig.2-4，§3.3 异步推理与 KV caching（公式 4-5）。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `OscarHuangWind/AutoMoT` 提供模型推理/评测/部署入口 `Automot/evaluation/inference.py`、`leaderboard/scripts/run_evaluation.sh` 与 `leaderboard/scripts/run_evaluation_route.sh`（代码检出 `InterleaveInferencer, NpcAgent, release`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as Automot/evaluation/inference.py
    participant SRV as leaderboard/scripts/run_evaluation.sh
    participant MOD as leaderboard/scripts/run_evaluation_route.sh
    participant ROB as PIL
    CLI->>SRV: Start policy runner via release
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model InterleaveInferencer
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 227/564 |
| 分组 | VLA |
| 出处 | ICML 2026 |
| 论文 | <https://icml.cc/virtual/2026/poster/64489> |
| 代码/项目 | <https://github.com/OscarHuangWind/AutoMoT> |
| 子类 / 象限 | 分层与双系统VLA · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://icml.cc/virtual/2026/poster/64489) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「AutoMoT」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **VLA**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2603_14851_automot-a-unified-vision-language-action.md`](../../sources/papers/rcl_awesome_wam_2603_14851_automot-a-unified-vision-language-action.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://icml.cc/virtual/2026/poster/64489>
- [arXiv PDF](https://arxiv.org/pdf/2603.14851)：已通读方法部分（实验与附录以略读为准）：§3 AutoMoT（3.1 Network Architecture、3.2 Training Strategy、3.3 Asynchronous Inference）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://icml.cc/virtual/2026/poster/64489)
