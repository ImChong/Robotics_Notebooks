---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-12
arxiv: "1705.10528"
summary: "将奖励与成本分开建模，用局部回报和成本近似、以及 KL 信赖域来求策略更新；单约束情况下，如果局部约束不可行，恢复步主要降低成本。"
related:
  - ../methods/policy-optimization.md
  - ../methods/reinforcement-learning.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/primary_pai_1705_10528.md
  - ../../sources/papers/pai_awesome_1705_10528_constrained-policy-optimization-achi.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/primary_pai_1705_10528.md
---

# Constrained Policy Optimization (Achiam et al.) · CPO：带约束的信赖域策略优化

## 一句话定义

将奖励与成本分开建模，用局部回报和成本近似、以及 KL 信赖域来求策略更新；单约束情况下，如果局部约束不可行，恢复步主要降低成本。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| CMDP | Constrained Markov Decision Process，带约束马尔可夫决策过程 |
| KL | Kullback–Leibler divergence，KL 散度 |

## 为什么重要

它使约束限额成为优化问题的一部分，而不是把所有安全要求藏在一个奖励权重里。

## 流程总览

```mermaid
flowchart TD
    A["当前策略 π_k（参数 θ_k）"] --> B["采样轨迹 D ~ π_k"]
    B --> C["由 D 估计 g、b、H、c<br/>目标梯度 / 约束梯度 / KL Hessian（FIM）/ 约束余量"]
    C --> D{"近似 CPO 更新<br/>可行？"}
    D -->|"可行"| E["求解对偶问题 (12) 得 λ*、ν*<br/>(H⁻¹g、H⁻¹b 用共轭梯度)"]
    E --> F["策略提案 θ* = θ_k + H⁻¹(g − Bν*)/λ*  (13)"]
    D -->|"不可行"| G["恢复步：沿降低约束代价方向<br/>θ* = θ_k − √(2δ/bᵀH⁻¹b)·H⁻¹b  (14)"]
    F --> H["回溯线搜索<br/>使样本估计的约束满足 (10)"]
    G --> H
    H --> I["π_{k+1}（参数 θ_{k+1}）"]
    I --> A
```

图依据：§3–7、图 1、附录的性能界与线性约束子问题。这是论文方法图，不是源码运行时序图。

## 评测与指标

Fig. 1 并列显示回报和成本；Point 系列使用 5 个种子，其他实验 10 个。成本约束面向期望折扣累计量，不能解释成每条轨迹都不会碰撞。

## 工程实践

把成本预算、折扣、约束估计和回溯线搜索接收条件写进复现实验记录，同时报告逐回合超限比例。

## 源码运行时序图

[作者仓 Point-Gather 入口](https://github.com/jachiam/cpo/blob/master/experiments/CPO_point_gather.py) 中，`run_experiment_lite` 调用 `run_task`，后者构造 PointGather、回报基线和以 `safety_returns` 为目标的独立成本基线，并将约束交给 CPO。示例脚本是种子 1、路径长度 15、成本阈值 0.1，不能用来代替论文全种子复现。以下是读取公开 master 文件后的静态入口图，未运行旧版 rllab/MuJoCo。

```mermaid
sequenceDiagram
    participant Run as run_experiment_lite
    participant Task as run_task
    participant Env as PointGatherEnv
    participant Base as GaussianMLPBaseline
    participant Train as CPO
    Run->>Task: 进入种子 1 的实验
    Task->>Env: 建立奖励与炸弹成本
    Task->>Base: 构造回报和 safety_returns 成本基线
    Task->>Train: 传入策略、约束和优化参数
    Task->>Train: train()
```

## 局限与复现状态

论文没有安全认证；作者代码入口 jachiam/cpo，可见实验声明，未核实冻结版本，不能确认当前源码与原论文逐行一致。

## 与其他工作对比

与固定惩罚系数的策略梯度不同，CPO 直接对近似步加期望成本约束，并用信赖域限制分布改动。

## 结论

训练迭代的近似可行性不等同部署时每一步均安全。

## 关联页面

- [Policy Optimization](../methods/policy-optimization.md)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/1705.10528v1)
- [原文核对记录](../../sources/papers/primary_pai_1705_10528.md)
- [pai_awesome_1705_10528_constrained-policy-optimization-achi.md](../../sources/papers/pai_awesome_1705_10528_constrained-policy-optimization-achi.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/1705.10528v1)
- [Policy Optimization](../methods/policy-optimization.md)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)
