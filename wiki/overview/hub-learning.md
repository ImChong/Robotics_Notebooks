---
type: overview
tags: [hub, hub-learning, rl, il, imitation, reinforcement]
status: complete
updated: 2026-09-21
summary: "IL/RL 学习范式知识链汇总：强化学习、模仿学习、行为克隆与 model-based 路线的选型、数据需求与机器人落地注意点。"
original:
  - ../../sources/papers/intentional_streaming_rl.md
---

# IL/RL 学习范式（知识链汇总）

> **知识链汇总**：本页是相关概念/方法的统一入口；对应策展纵深见图谱 [路线视图](../../docs/graph.html?depth=imitation-learning) 与 [路线页](../../roadmap/depth-imitation-learning.md)。

## 一句话定义

**机器人学习知识链** 覆盖 **从数据或交互中习得策略** 的主要范式：强化学习（RL）、模仿学习（IL）及其与 model-based、离线 RL、基础模型的组合。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 从奖励信号学习策略 |
| IL | Imitation Learning | 从专家示范学习 |
| BC | Behavior Cloning | 监督式模仿 |
| PPO | Proximal Policy Optimization | 常用 on-policy RL 算法 |
| SAC | Soft Actor-Critic | 常用 off-policy 连续控制算法 |

## 为什么重要

- **现代机器人技能主路径**：Locomotion、WBT、操作大量依赖 RL/IL。
- **范式选型决定数据与工程成本**：有示范优先 IL，需探索用 RL，有模型走 MBRL。
- **与 Sim2Real / 安全微调强耦合**：学习只在仿真完成一半，落地还有后半段。

## 本知识链覆盖什么

| 层次 | 典型问题 | 站内入口 |
|------|----------|----------|
| 总览 | 机器人学习全景 | [Robot Learning Overview](./robot-learning-overview.md) |
| 总览 | 网络函数族选型 | [AI 架构地图](./ai-architecture-map.md) |
| 方法 | RL / IL / IRL | [Reinforcement Learning](../methods/reinforcement-learning.md)、[Imitation Learning](../methods/imitation-learning.md)、[Inverse Reinforcement Learning](../methods/inverse-reinforcement-learning.md) |
| 对比 | RL vs IL / PPO vs SAC | [RL vs IL](../comparisons/rl-vs-il.md)、[PPO vs SAC](../comparisons/ppo-vs-sac.md) |
| 概念 | 奖励设计 / 课程 | [Reward Design](../concepts/reward-design.md)、[Curriculum Learning](../concepts/curriculum-learning.md) |
| 概念 | 特权训练 / 想象 | [Privileged Training](../concepts/privileged-training.md) |
| 概念 | 训练循环编排 | [RL Runner](../concepts/rl-runner.md) — On-policy / Off-policy / 蒸馏 / 评测 |

## 架构与路线图

```mermaid
flowchart TD
    Root["IL / RL 学习范式总览 (Robot Learning Overview · AI 架构地图)"]
    P1["强化学习 RL (PPO / SAC · Model-Based vs Model-Free · Online vs Offline)"]
    P2["模仿学习 IL / 行为克隆 BC"]
    P3["逆强化学习 IRL"]
    Mech["核心机制与编排 (Reward Design · Curriculum · Privileged Training · RL Runner)"]
    Out["下游迁移 (WBT · Sim2Real · 真机安全微调)"]

    Root --> P1
    Root --> P2
    Root --> P3
    P1 --> Mech
    P2 --> Mech
    P3 --> Mech
    Mech --> Out
```

## 与其他知识链的关系

- **[Sim2Real](./hub-sim2real.md)**：学习策略如何上真机。
- **[WBT](./hub-wbt.md)**：跟踪与 AMP 大量用 RL。
- **[安全微调](./hub-safe-fine-tuning.md)**：部署后在线 RL 的安全边界。

## 关联页面

- [Model-Based vs Model-Free](../comparisons/model-based-vs-model-free.md)
- [Online vs Offline RL](../comparisons/online-vs-offline-rl.md)
- [RL Runner（训练循环编排）](../concepts/rl-runner.md)
- [Deep RL Game Milestones](../concepts/deep-rl-game-milestones.md)
- [AI 架构地图](./ai-architecture-map.md)

## 参考来源

- 本库归纳自 [Robot Learning Overview](./robot-learning-overview.md) 及 methods/comparisons 学习系列页
- [AI 架构地图](./ai-architecture-map.md) — 策略骨干函数族
- [IRL 一手论文索引](../../sources/papers/inverse_reinforcement_learning_primary_refs.md)
- [RL Runner 类型谱系](../../sources/personal/rl_runner_types.md) — 训练循环编排层
- 知识链定义：[docs/depth-filters.js](../../docs/depth-filters.js)（`learning` 命中规则）
- 上游原始资料（本链概念页共同的 ingest 来源）：[Policy Optimization：PPO / SAC / TD3 及机器人应用](../../sources/papers/policy_optimization.md)、[特权信息训练（Teacher-Student / RMA）核心论文](../../sources/papers/privileged_training.md)、[Intentional Updates for Streaming RL](../../sources/papers/intentional_streaming_rl.md)

## 核心原理
示范监督解决给定观测应做什么，交互强化学习解决要依据何种反馈改进策略；离线强化学习使用静态经验和奖励，不需要在学习阶段在线采样。模型式方法则额外利用状态转移模型，可与这些数据口径组合。

## 工程实践
先固定观测、动作、训练数据与评测任务，再比较行为克隆和强化学习。日志分列初始策略、示范数、在线环境步数与测试时的重置条件。

## 局限
已通读的流式 RL 论文是优化分支的原文锚点，不能替代整条学习链上的其他原论文；流式更新性质也不是跨环境的成功率保证。

## 推荐继续阅读
[模仿学习](../methods/imitation-learning.md) · [强化学习](../methods/reinforcement-learning.md)。
