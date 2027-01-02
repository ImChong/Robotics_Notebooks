---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2307.07666"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Uncertainty。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2307_07666_efficient-action-robust-reinforcement-le.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2307_07666_efficient-action-robust-reinforcement-le.md
authors:
  - "Guanlin Liu"
  - "Zhihan Zhou"
  - "Han Liu"
  - "Lifeng Lai"
---

# Efficient action robust reinforcement learning with probabilistic policy exec...

**Efficient action robust reinforcement learning with probabilistic policy execution uncertainty** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 023/139** 篇，分组 **Action / Action Uncertainty**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2307.07666v2 作者元数据](https://arxiv.org/abs/2307.07666v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Uncertainty。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Uncertainty。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    INIT["初始化乐观估计 Q_up 与悲观估计 Q_low<br/>以及奖励、转移计数"] --> EP
    subgraph EP["每个 episode k"]
        direction TB
        P1["第 1 部分：采样轨迹并更新模型估计"] --> POL["对每一步 h：<br/>agent 策略 π = argmax Q_up<br/>对手策略 π_adv = argmin Q_low"]
        POL --> MIX["行为策略 = 以 1 减 ρ 的概率用 π<br/>以 ρ 的概率用对手动作"]
        MIX --> STEP["执行动作 观察奖励与下一状态<br/>更新计数 N、经验奖励、经验转移 P_hat"]
        STEP --> CERT["输出策略 π^k 及 certificate<br/>区间 V_up(s1) 与 V_low(s1)<br/>若区间更小则更新 π_out"]
        CERT --> P2["第 2 部分：由 P_hat 做带 bonus 的价值迭代<br/>h 从 H 倒推到 1"]
        P2 --> VAL["更新 Q_up 与 Q_low<br/>V = 1 减 ρ 加权的 agent 动作 Q 加 ρ 加权的对手动作 Q"]
    end
    VAL -.->|"下一 episode"| EP
    EP --> OUT["输出 π_out"]
```

图依据：论文 §5 Algorithm and main results、§5.1 Algorithm description / Algorithm 1 ARRLC

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 023/139 |
| 分组 | Action / Action Uncertainty |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2307.07666> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Uncertainty。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2307.07666) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Action / Action Uncertainty** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Efficient action robust reinforcement learning with probabilistic policy exec...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Action / Action Uncertainty**；本页不自行推导新结论。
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

- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，了解动作不确定性下的策略优化。
- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2307_07666_efficient-action-robust-reinforcement-le.md`](../../sources/papers/lc_awesome_sim2real_2307_07666_efficient-action-robust-reinforcement-le.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2307.07666>
- [arXiv PDF](https://arxiv.org/pdf/2307.07666)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 Problem formulation、§4 Action robust Bellman 方程、§5 Algorithm and main results（含 Algorithm 1）；§6 证明概要、实验与附录仅略读

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2307.07666)
