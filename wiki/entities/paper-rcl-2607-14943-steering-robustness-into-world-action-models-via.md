---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2607.14943"
code: "https://github.com/trustworthyrobotics/steering_robustness_WAMs"
summary: "World Action Models (WAMs) enable semantically- and physically-informed control but are brittle under distribution shift. In this work, we use mechanistic interpretability to study how robustness-relevant perturbations a"
original: ../../sources/papers/rcl_awesome_wam_2607_14943_steering-robustness-into-world-action-mo.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2607_14943_steering-robustness-into-world-action-mo.md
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
  - "Jihoon Hong"
  - "Julian Skifstad"
  - "Qiyue Dai"
  - "Alice Chan"
  - "Glen Chou"
---

# Steering Robustness into World Action Models via Mechanistic Interpretability...

**Steering Robustness into World Action Models via Mechanistic Interpretability and Optimal Control** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 486/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.14943v1 作者元数据](https://arxiv.org/abs/2607.14943v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

World Action Models (WAMs) enable semantically- and physically-informed control but are brittle under distribution shift. In this work, we use mechanistic interpretability to study how robustness-relevant perturbations are represented in WAM activation space.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- World Action Models (WAMs) enable semantically- and physically-informed control but are brittle under distribution shift. In this work, we use mechanistic interpretability to study how robustness-relevant perturbations are represented in WAM activation space.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["对比输入对 ξ+ / ξ-<br/>干净 vs 扰动（相机位姿 / 初始夹爪位置 / 高斯噪声）"] --> B["完整前向传播<br/>收集 DiT 各层 l、去噪步 t 的激活"]
    B --> C["机理分析：激活 token 平均池化<br/>对比方向 d = x+ - x-，取前 3 个 PCA 主成分"]
    C --> D["线性 SVM + hinge loss<br/>判断线性可分性（可转向性诊断）"]
    D --> E["开环 ActAdd<br/>平均对比方向 a 乘强度 γ 加到激活"]
    D --> F["WA-LQR 降维<br/>流式随机 SVD 得低维对比子空间 P，潜在激活 z = P x"]
    F --> G["特征设定点<br/>特征强度目标 = λ 倍对比方向范数"]
    G --> H["每个 chunk 索引 τ 与去噪步 t<br/>对 L 个 DiT 块求解 LQR，得增益 K"]
    H --> I["推理时在 DiT 块内加反馈控制 u<br/>x_(l+1) = φ(x_l) + u"]
    E --> J["DiT 块输出 → 调度器 STEP → 下一去噪步"]
    I --> J
```

图依据：论文 §3（式 3–5）、§4（式 6–7）、§5.1（式 8–10）、§5.2（式 11–14）

## 核心机制（归纳）

### 策展导读要点

World Action Models (WAMs) enable semantically- and physically-informed control but are brittle under distribution shift. In this work, we use mechanistic interpretability to study how robustness-relevant perturbations are represented in WAM activation space.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `trustworthyrobotics/steering_robustness_WAMs` 提供模型推理/评测/部署入口 `LingBot-VA_steering/LingBot-VA-Modification-lingbot-clean/wan_va/utils/Simple_Remote_Infer/deploy/websocket_client_policy.py`、`LingBot-VA_steering/LingBot-VA-Modification-lingbot-clean/wan_va/utils/Simple_Remote_Infer/deploy/websocket_policy_server.py` 与 `LingBot-VA_steering/LingBot-VA-Modification-lingbot-clean/evaluation/libero/launch_client.sh`（代码检出 `WebsocketClientPolicy, WebsocketPolicyServer`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as LingBot-VA_steering/LingBot-VA-Modification-ling
    participant SRV as LingBot-VA_steering/LingBot-VA-Modification-ling
    participant MOD as LingBot-VA_steering/LingBot-VA-Modification-ling
    participant ROB as websockets
    CLI->>SRV: Start policy runner via main
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model WebsocketClientPolicy
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 486/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2607.14943> |
| 代码/项目 | <https://github.com/trustworthyrobotics/steering_robustness_WAMs> |
| 子类 / 象限 | 泛化与动作对齐 · 高效推理与实时控制 · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.14943) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Steering Robustness into World Action Models via Mechanistic Interpretability...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2607_14943_steering-robustness-into-world-action-mo.md`](../../sources/papers/rcl_awesome_wam_2607_14943_steering-robustness-into-world-action-mo.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2607.14943>
- [arXiv PDF](https://arxiv.org/pdf/2607.14943)：已通读方法部分（实验与附录以略读为准）：摘要、§1–§5（含 §3 预备知识、§4 机理分析、§5 ActAdd 与 WA-LQR）；§6 仅读了开头

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2607.14943)
