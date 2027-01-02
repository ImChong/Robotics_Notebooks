---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2607.15207"
code: "https://github.com/LiQiiiii/BadWAM"
summary: "We introduce BadWAM, a unified framework for modeling and evaluating World-Action Drift Attacks: a new class of WAM-specific adversarial attacks that use small visual perturbations to break the alignment between what a W"
original: ../../sources/papers/rcl_awesome_wam_2607_15207_badwam-when-world-action-models-dream-ri.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2607_15207_badwam-when-world-action-models-dream-ri.md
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
  - "Qi Li"
  - "Xingyi Yang"
  - "Xinchao Wang"
---

# BadWAM

**BadWAM: When World-Action Models Dream Right but Act Wrong** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 196/564** 篇，分组 **Related resources**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.15207v2 作者元数据](https://arxiv.org/abs/2607.15207v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We introduce BadWAM, a unified framework for modeling and evaluating World-Action Drift Attacks: a new class of WAM-specific adversarial attacks that use small visual perturbations to break the alignment between what a WAM imagines and what it executes.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We introduce BadWAM, a unified framework for modeling and evaluating World-Action Drift Attacks: a new class of WAM-specific adversarial attacks that use small visual perturbations to break the alignment between what a WAM imagines and what it executes.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["每个 replan 步：观测 o_t + 语言指令 g（WAM 冻结，视作可查询的输入输出系统）"] --> CLEAN["干净参照查询：得到干净动作块 a 与干净想象未来 z / v"]
    OBS --> DELTA["有界视觉扰动 δ，约束 ||δ||∞ ≤ ε"]
    DELTA --> QUERY["扰动输入查询 WAM：得到被攻击的动作块 a_δ 与想象未来 z_δ / v_δ"]
    CLEAN --> SCORE["打分 J"]
    QUERY --> SCORE
    SCORE --> OBJ["action-only：J = D_act(a_δ, a)，最大化动作偏差；imagination-preserving：J = D_act − λ·D_img，同时压低想象漂移"]
    OBJ --> ZO["零阶优化：随机方向 u_i 正负查询的有限差分估计梯度（SPSA 式，不反传、不访问参数）"]
    ZO --> UPD["更新 δ 并投影回 ℓ∞ 球"]
    UPD --> BEST["在查询预算 B 内保留最优扰动"]
    BEST --> ADV["最终对抗观测 → WAM 输出被攻击动作块"]
    ADV --> EXEC["机器人闭环执行动作块，下一次 replan 重新攻击"]
    EXEC --> OBS
```

图依据：论文 §4 BadWAM（§4.1 Design Motivation、§4.2 Action-Only Attack、§4.3 Imagination-Preserving Attack、§4.4 Query-Based Online Optimization、§4.5 Closed-Loop Execution）与 Fig. 3。

## 核心机制（归纳）

### 策展导读要点

We introduce BadWAM, a unified framework for modeling and evaluating World-Action Drift Attacks: a new class of WAM-specific adversarial attacks that use small visual perturbations to break the alignment between what a WAM imagines and what it executes.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `LiQiiiii/BadWAM` 提供仿真训练与策略运行入口 `experiments/libero/run_num_inference_steps_sweep.sh`、`experiments/robotwin/fastwam_policy/deploy_policy.py` 与模块 `scripts/train.py`（检出类/函数 `main`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as experiments/libero/run_num_inference_steps_sweep
    participant ENV as experiments/robotwin/fastwam_policy/deploy_polic
    participant POL as scripts/train.py
    participant SIM as numpy
    CLI->>ENV: Parse args & initialize environment via main
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via CoreModule and log rollout/checkpoint
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 196/564 |
| 分组 | Related resources |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2607.15207> |
| 代码/项目 | <https://github.com/LiQiiiii/BadWAM> |
| 子类 / 象限 | 评测协议与诊断 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.15207) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Related resources** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「BadWAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2607_15207_badwam-when-world-action-models-dream-ri.md`](../../sources/papers/rcl_awesome_wam_2607_15207_badwam-when-world-action-models-dream-ri.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2607.15207>
- [arXiv PDF](https://arxiv.org/pdf/2607.15207)：已通读方法部分（实验与附录以略读为准）：§4 BadWAM（§4.1–§4.5）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2607.15207)
