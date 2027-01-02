---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.15631"
code: "https://github.com/jeongeun980906/ReCAP-Cosmos-Policy"
summary: "On PushT, we study how retrieval provides a reusable high-level motion prior for cross-embodiment generalization to unseen goal angles, while on RoboTwin 2.0 our method outperforms cross-embodiment baselines on unseen ta"
original: ../../sources/papers/rcl_awesome_wam_2606_15631_retrieve-don-t-retrain-extending-vision.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_15631_retrieve-don-t-retrain-extending-vision.md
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
  - "Jeongeun Park"
  - "Juhan Park"
  - "Taekyung Kim"
  - "Sungjoon Choi"
  - "Dongyoon Han"
  - "Sangdoo Yun"
institutions: [korea-university]
---

# Retrieve, Don't Retrain

**Retrieve, Don't Retrain: Extending Vision Language Action Models to New Tasks at Test Time** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 464/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.15631v1 作者元数据](https://arxiv.org/abs/2606.15631v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2606.15631v1 同版本原文署名区](https://arxiv.org/html/2606.15631v1)，核对论文标题；明确匹配的已注册机构：Korea University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

On PushT, we study how retrieval provides a reusable high-level motion prior for cross-embodiment generalization to unseen goal angles, while on RoboTwin 2.0 our method outperforms cross-embodiment baselines on unseen tasks, and we additionally demonstrate the method on a real robot.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- On PushT, we study how retrieval provides a reusable high-level motion prior for cross-embodiment generalization to unseen goal angles, while on RoboTwin 2.0 our method outperforms cross-embodiment baselines on unseen tasks, and we additionally demonstrate the method on a real robot.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    Q["当前 query 观测 / 状态 s_t^query"] --> R["检索：在池 D_pool 中取 t′ = argmin d(s_t, s_t′)<br/>先按 ψ0 取 top-K 轨迹，再算加权距离"]
    DB["池数据库 D_pool<br/>（训练：配对池；测试：新池示范，可随时扩充）"] --> R
    R --> CH["检索到的池 chunk<br/>(s_pool, a_pool)(t′:t′+H)"]
    CH --> ENC["与当前帧一起编码为干净 latent 帧<br/>沿时间轴前置作条件"]
    Q --> ENC
    LG["语言指令 → cross-attention"] --> WAM
    ENC --> WAM["Cosmos Policy 骨干：query 侧未来动作与未来观测<br/>作为一段视频从噪声去噪（冻结，不更新参数）"]
    WAM --> RES["残差动作：â = a_pool + Δa"]
    WAM --> NS["预测下一观测 ŝ_(t+H)"]
    RES --> OUT["执行 query 动作块 â(t:t+H)"]
```

图依据：论文 §3、§4.1–4.2 / Fig.2

## 核心机制（归纳）

### 策展导读要点

On PushT, we study how retrieval provides a reusable high-level motion prior for cross-embodiment generalization to unseen goal angles, while on RoboTwin 2.0 our method outperforms cross-embodiment baselines on unseen tasks, and we additionally demonstrate the method on a real robot.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `jeongeun980906/ReCAP-Cosmos-Policy` 提供模型推理/评测/部署入口 `cosmos_policy/_src/predict2/distill/inference/eval_distilled_predict2p5_model_cli_single.py`、`cosmos_policy/experiments/robot/pusht_ret/run_eval.py` 与 `cosmos_policy/experiments/robot/pusht/run_pusht_eval.py`。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as cosmos_policy/_src/predict2/distill/inference/ev
    participant SRV as cosmos_policy/experiments/robot/pusht_ret/run_ev
    participant MOD as cosmos_policy/experiments/robot/pusht/run_pusht_
    participant ROB as torch
    CLI->>SRV: Start policy runner via main
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model CoreModule
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 464/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2606.15631> |
| 代码/项目 | <https://github.com/jeongeun980906/ReCAP-Cosmos-Policy> |
| 子类 / 象限 | 联合视频动作建模 · 泛化与动作对齐 · 记忆与长时序 · Q1 · One Model × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.15631) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Retrieve, Don't Retrain」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2606_15631_retrieve-don-t-retrain-extending-vision.md`](../../sources/papers/rcl_awesome_wam_2606_15631_retrieve-don-t-retrain-extending-vision.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.15631>
- [arXiv PDF](https://arxiv.org/pdf/2606.15631)：已通读方法部分（实验与附录以略读为准）：§3 Problem Formulation、§4 Proposed Method（4.1–4.2）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.15631)
