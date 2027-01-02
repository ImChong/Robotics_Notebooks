---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2307.12388"
venue: "62nd IEEE Conference on Decision and Control (CDC)"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Transition / Grounding Methods。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2307_12388_uncertainty-aware-grounded-action-transf.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2307_12388_uncertainty-aware-grounded-action-transf.md
authors:
  - "Longchao Da"
  - "Hao Mei"
  - "Romir Sharma"
  - "Hua Wei"
---

# Uncertainty-aware Grounded Action Transformation towards Sim-to-Real Transfer...

**Uncertainty-aware Grounded Action Transformation towards Sim-to-Real Transfer for Traffic Signal Control** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 124/139** 篇，分组 **Transition / Grounding Methods**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2307.12388v3 作者元数据](https://arxiv.org/abs/2307.12388v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Transition / Grounding Methods。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Transition / Grounding Methods。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    PRE["预训练策略 π 于仿真 E_sim，共 M 轮"] --> ROLL["每个迭代：π 分别在 E_sim 与 E_real 中 rollout<br/>数据存入 D_sim、D_real"]
    ROLL --> UPD["更新动作变换函数 g<br/>前向模型 f 用 D_real，MSE 损失<br/>逆向模型 h 用 D_sim，交叉熵损失"]
    UPD --> LOOP
    subgraph LOOP["策略训练 E 轮"]
        direction TB
        A["策略给出动作 a_t = π(s_t)"] --> G["g 输出 grounded 动作 â_t 与不确定性 u_t<br/>â_t = h(f(s_t, a_t), s_t)，EDL 为默认不确定性估计"]
        G --> CHK{"u_t 小于 grounding rate α ?"}
        CHK -->|"是"| TAKE["在 E_sim 中执行 â_t"]
        CHK -->|"否"| REJ["拒绝 â_t，执行原动作 a_t"]
        TAKE --> RL["强化学习更新策略 π"]
        REJ --> RL
    end
    LOOP --> ALPHA["用最近 E 轮记录的 u_t 均值更新 α"]
    ALPHA -.-> ROLL
    ALPHA --> DEP["部署：策略迁移到真实环境 E_real"]
```

图依据：论文 §III Methods（A. Vanilla GAT、B. Uncertainty-aware GAT、C. Training Algorithm）/ Algorithm 1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 124/139 |
| 分组 | Transition / Grounding Methods |
| 出处 | 62nd IEEE Conference on Decision and Control (CDC) |
| 论文 | <https://arxiv.org/abs/2307.12388> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Transition / Grounding Methods。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2307.12388) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Transition / Grounding Methods** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Uncertainty-aware Grounded Action Transformation towards Sim-to-Real Transfer...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Transition / Grounding Methods**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)

- [强化学习](../methods/reinforcement-learning.md)：了解基于奖励的策略学习。
- [策略优化](../methods/policy-optimization.md)：了解策略训练与优化。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2307_12388_uncertainty-aware-grounded-action-transf.md`](../../sources/papers/lc_awesome_sim2real_2307_12388_uncertainty-aware-grounded-action-transf.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2307.12388>
- [arXiv PDF](https://arxiv.org/pdf/2307.12388)：已通读方法部分（实验与附录以略读为准）：§I-II 背景、§III Methods（含 Algorithm 1）；§IV 实验仅略读

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2307.12388)
