---
type: entity
project_id: soft-actor-critic-icml-2018
tags: [paper, reinforcement-learning, policy-optimization, manipulation, berkeley]
status: complete
updated: 2026-12-25
arxiv: "1801.01290"
venue: "ICML 2018"
code: https://github.com/haarnoja/sac
summary: "原版 SAC 在 off-policy actor-critic 中优化回报和策略熵，通过 replay、双软 Q 与独立 V 网络提高连续控制样本效率。"
original: ../../sources/papers/sac_reading_arxiv_1801_01290.md
sources:
  - ../../sources/papers/sac_reading_arxiv_1801_01290.md
  - ../../sources/repos/haarnoja-sac-original-audit.md
related:
  - ../methods/sac.md
  - ../methods/reinforcement-learning.md
  - ../comparisons/ppo-vs-sac.md
  - ./paper-proximal-policy-optimization.md
---

# Soft Actor-Critic（SAC，ICML 2018）

## 一句话定义

基于最大熵目标的 off-policy 随机 actor-critic：从历史经验回放更新软价值与策略，以奖励和熵联合衡量行为；原版保留单独的状态价值 V 网络。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SAC | Soft Actor-Critic | 最大熵随机策略 |
| RL | Reinforcement Learning | 强化学习 |
| MDP | Markov Decision Process | 马尔可夫决策过程 |
| TD | Temporal-Difference | 时序差分 |
| KL | Kullback-Leibler | 策略投影 |

## 为什么重要

真实交互相对昂贵时，能从回放池复用经验；但机器人安全仍取决于环境约束、动作限幅和物理控制层。

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Tuomas Haarnoja、Aurick Zhou、Pieter Abbeel、Sergey Levine |
| 机构 | 加州大学伯克利分校（University of California, Berkeley） |
| 正式论文 | [ICML PMLR 80](https://proceedings.mlr.press/v80/haarnoja18b.html) |
| 预印本 | [arXiv:1801.01290v2](https://arxiv.org/abs/1801.01290v2) |
| 原作者源码 | [haarnoja/sac](https://github.com/haarnoja/sac)（历史 TensorFlow 实现，README 已提示不再维护） |

## 核心原理

最大熵目标增加 $\alpha H(\pi(\cdot|s))$。原文软策略迭代交替求 $Q=r+\gamma E[V(s')]$、$V=E[Q-\log\pi]$（把温度吸收进 reward scale），并用 KL 投影将策略趋向 $\exp Q/Z$。有限动作集理论证明不自动保证深度连续实现收敛。实践用双 Q、独立 V 和其慢更新目标；重参数化 Gaussian 后 tanh 约束到 (-1,1)，log probability 必须带雅可比修正。自动熵温度与移除独立 V 属于后续论文/实现，不能视为本篇原算法。

## 流程总览

```mermaid
flowchart LR
  A["环境与随机 actor"] --> B["Replay Buffer"]
  B --> C["抽取 transition mini-batch"]
  C --> D["Q 和 V 更新"]
  C --> E["随机策略更新"]
  D --> F["目标 V 慢更新"]
  E --> A
```

## 连续控制评测与算法对比

原文 Fig1 对比 Hopper、Walker2d、HalfCheetah、Ant、Humanoid Gym 和 Humanoid rllab；每算法 5 随机种子，每 1000 环境步测一次 rollout，曲线为平均值、阴影 min/max。原版 SAC 在较难 humanoid 等任务样本效率和最终回报更好，但属于仿真，不是统一真机结论。附录D：replay 1e6、256×2 隐层、minibatch256、lr3e-4、discount .99、tau .005；环境 reward scale 5 或 10/20（人形），并非自动温度。

## 源码运行时序图

核对历史 repo 的 `examples/mujoco_all_sac.py` 和 `sac/algos/sac.py`，在原版 V 实现中 actor 重参数化分支使用 qf1，V 目标采用双 Q min；不要直接套现代实现。

```mermaid
sequenceDiagram
  participant X as run_experiment
  participant A as SAC.train
  participant B as replay buffer
  participant M as SAC._do_training
  participant T as TensorFlow session
  X->>A: 创建环境 policy Q1 Q2 V 和 replay
  A->>B: 收集与采样 transition
  B-->>A: batch
  A->>M: iteration batch
  M->>T: 执行 Q1 Q2 actor V 更新
  opt 达到 target update interval
    M->>T: 执行 V target EMA
  end
```

## 工程实践

先核对 action normalize、reward scale、replay 采样及 terminal mask；分别报告环境交互数、训练梯度步数、墙钟和真实硬件安全，不能仅凭 off-policy 推断整体更快。

## 局限与风险

旧 repo 依赖历史 TensorFlow、rllab 和旧版 MuJoCo；未实际运行原实验。2018 续作的温度自适应以及实际四足/灵巧手实验属于另一个论文口径。

## 结论

SAC 借助随机策略、软价值和重放提升数据利用，原始证明的表格条件与现代深度实现应分开理解。

## 关联页面

- [SAC 方法](../methods/sac.md) · [PPO 论文](./paper-proximal-policy-optimization.md)
- [强化学习](../methods/reinforcement-learning.md) · [PPO vs SAC](../comparisons/ppo-vs-sac.md)

## 参考来源

- [原文核对](../../sources/papers/sac_reading_arxiv_1801_01290.md)
- [官方历史源码核对](../../sources/repos/haarnoja-sac-original-audit.md)

## 推荐继续阅读

- [正式论文](https://proceedings.mlr.press/v80/haarnoja18b.html)
- [作者历史代码](https://github.com/haarnoja/sac)
