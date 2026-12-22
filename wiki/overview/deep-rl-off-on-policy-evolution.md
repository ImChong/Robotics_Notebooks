---
type: overview
tags: [reinforcement-learning, policy-optimization, ppo, sac, td3, dqn, on-policy, off-policy, survey, locomotion]
status: complete
updated: 2026-12-22
related:
  - ../methods/reinforcement-learning.md
  - ../methods/policy-optimization.md
  - ../methods/ppo.md
  - ../methods/sac.md
  - ../comparisons/ppo-vs-sac.md
  - ../queries/ppo-vs-sac-for-robots.md
  - ../formalizations/mdp.md
  - ../formalizations/bellman-equation.md
  - ../formalizations/gae.md
  - ../overview/humanoid-rl-policy-training-five-modules.md
  - ../overview/robot-rl-motion-control-pipeline.md
original:
  - ../../sources/papers/gae_reading_arxiv_1506_02438.md
  - ../../sources/papers/ppo_reading_arxiv_1707_06347.md
  - ../../sources/papers/td3-v3-primary-audit.md
  - ../../sources/papers/sac_reading_arxiv_1801_01290.md
  - ../../sources/papers/learning_to_walk_in_minutes_reading_arxiv_2109_11978.md
sources:
  - ../../sources/papers/gae_reading_arxiv_1506_02438.md
  - ../../sources/papers/ppo_reading_arxiv_1707_06347.md
  - ../../sources/papers/td3-v3-primary-audit.md
  - ../../sources/papers/sac_reading_arxiv_1801_01290.md
  - ../../sources/papers/learning_to_walk_in_minutes_reading_arxiv_2109_11978.md
  - ../../sources/blogs/wechat_pinkrobot_off_on_policy_rl_evolution_2026-09-15.md
  - ../../sources/blogs/wechat_robotshub_ppo_locomotion_fundamentals.md
  - ../../sources/papers/policy_optimization.md
summary: "按采样策略和更新目标区分 on-policy 与 off-policy，对照 PPO、SAC 的数据复用方式和并行仿真的采样成本。"
---

# 深度 RL 两条主线：Off-policy 与 On-policy 演进

> **本页定位**：为 [PinkRobot · Off/On-policy 完整演进](https://mp.weixin.qq.com/s/gfL23ksN1FeXNTp5kpUpsw) 提供 **按问题线索组织的阅读坐标**；算法细节以 [PPO](../methods/ppo.md)、[SAC](../methods/sac.md)、[PPO vs SAC](../comparisons/ppo-vs-sac.md) 等专页为准。姊妹篇运控 PPO 数学链见 [RobotsHub 万字解析](../../sources/blogs/wechat_robotshub_ppo_locomotion_fundamentals.md)。

## 一句话定义

区分两类方法，先问数据由哪个策略采集，再看更新要评估或改进哪个策略。PPO 对新采的一批轨迹做有限轮更新，SAC 可长期复用多个旧策略采集的转移。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Off-policy | — | $\pi_b \neq \pi$，可用历史数据更新当前策略 |
| On-policy | — | $\pi_b = \pi$，数据来自当前策略 |
| DQN | Deep Q-Network | 深度 Q-learning，离散动作 off-policy 里程碑 |
| DDPG | Deep Deterministic Policy Gradient | 连续动作确定性 Actor + Q Critic |
| TD3 | Twin Delayed DDPG | 双 Q + 延迟 Actor 更新，抑制过估计 |
| SAC | Soft Actor-Critic | 最大熵 off-policy 随机 Actor |
| GAE | Generalized Advantage Estimation | PPO/TRPO 常用 Advantage 估计 |
| TRPO | Trust Region Policy Optimization | KL 约束的策略更新，PPO 前身 |

## 为什么重要

仿真步数、真实采集时间和梯度更新次数代表不同成本。复用历史轨迹可以少采样，但每条数据要做多少次更新仍会影响总耗时。

## 核心机制与数据来源

| 通俗说法 | 问题 | 严格说法 |
|----------|------|----------|
| 有 Buffer = off-policy | Buffer 也可做 on-policy 对照实验 | 看 $\pi_b$ 与 $\pi$ 是否一致 |
| 没 Buffer = on-policy | PPO 也会对同一 rollout 多轮 minibatch | 仍用当前 $\pi$ 重新采样下一批 |
| Actor-Critic = on-policy | DDPG/TD3/SAC 全是 AC | AC 是结构；Off/On 是数据关系 |

**Q-learning 为何天然 off-policy：** 行为策略可用 $\epsilon$-greedy 探索，但 TD target 用 $\max_a Q(s',a)$——数据来自 $\pi_b$，目标朝 greedy $\pi$ 更新。

## 流程总览：两条演进链

```mermaid
flowchart TB
  subgraph off ["Off-policy 路线"]
    QL["Q-learning"]
    DQN["DQN"]
    DDPG["DDPG"]
    TD3["TD3"]
    SAC["SAC"]
    QL --> DQN --> DDPG --> TD3
    DDPG --> SAC
  end
  subgraph on ["On-policy 路线"]
    RF["REINFORCE"]
    AC["Actor-Critic + Baseline"]
    GAE["GAE"]
    A3C["A3C / A2C"]
    TRPO["TRPO"]
    PPO["PPO-Clip"]
    RF --> AC
    AC --> A3C
    AC --> TRPO --> PPO
    GAE -. 优势估计 .-> PPO
  end
  AC -.->|"共享 AC 结构"| DDPG
```

> **读图注意：** SAC 与 TD3 **大致同期**，不是「TD3 加熵」的线性后继；Actor-Critic 虚线表示 **结构共享**，不表示 on-policy 专属。

## 分段检索：各算法解决什么问题

| 算法 | 主要痛点 | 关键机制 | 本库入口 |
|------|----------|----------|----------|
| Q-learning | 表格 off-policy control | Bellman max 算子 TD | [Bellman](../formalizations/bellman-equation.md) |
| DQN | 深度网络 + 非平稳目标 | Target net + Replay | [RL 方法页](../methods/reinforcement-learning.md) |
| DDPG | 连续动作无法 argmax | 确定性 Actor + Q | [policy-optimization](../methods/policy-optimization.md) |
| TD3 | Critic 过估计被 Actor 利用 | Twin Q + delayed policy | 同上 |
| SAC | 探索与 off-policy 稳定性 | 最大熵目标与随机策略，原版固定温度 | [SAC](../methods/sac.md) |
| REINFORCE | 直接优化策略 | Monte Carlo PG | [policy-optimization](../methods/policy-optimization.md) |
| GAE | Advantage 方差大 | $\lambda$ 权衡 bias–variance | [GAE](../formalizations/gae.md) |
| TRPO | 一步更新过大 | KL trust region + 二阶 | [PPO](../methods/ppo.md) §与 TRPO 关系 |
| PPO | TRPO 难并行 / 难实现 | Clip surrogate + 一阶 SGD | [PPO](../methods/ppo.md) |

## 机器人场景选型

| 条件 | 更常选 | 原因 |
|------|--------|------|
| 真机 / 低并行 / 高保真单次交互贵 | **SAC / TD3** 等 off-policy | 同一 transition 多轮复用 |
| GPU 大规模并行仿真（数千 env） | **PPO** 等 on-policy | 采样便宜；结构简单；易与向量化仿真结合 |
| 需要显式调节熵与回报的权衡（连续控制） | **SAC** | 熵正则 + 随机 Actor 内生探索 |
| 运控默认骨干 + AMP/跟踪奖励栈 | **PPO** | 社区默认；[humanoid-rl-policy-training-five-modules](./humanoid-rl-policy-training-five-modules.md) |

以《Learning to Walk in Minutes》§4.1 的配置为例，4096 个环境各采 24 步，一批有 98,304 条转移。

## 常见误区澄清

### PPO 多 epoch 仍是 on-policy

采样时保存旧策略 $\pi_{old}$ 的动作对数概率。优化时固定这批样本，用新旧动作概率之比构造裁剪目标。第一步更新以后，两者已经可能不同。多轮更新结束后丢弃这批轨迹，用更新后的策略重新采样。

### SAC ≠ TD3 + entropy

SAC 根基是 **最大熵 RL + soft policy iteration + 随机 Actor**；现代实现也用 Twin Q，与 TD3 **工程结构相似但理论出发点不同**。

### Off-policy 稳定性三连

Function approximation + bootstrapping + off-policy data → 易出现 **deadly triad** 类不稳定；TD3/SAC 的 twin Q、target smoothing、熵正则等都是在回应这一问题。

## 机器人 PPO 的常见组合

PPO 本身不解决动力学或约束，但作为 **稳定可并行的 policy optimization backbone**，常与以下技术叠加：

- [Domain Randomization](../concepts/domain-randomization.md)
- [Privileged / Asymmetric Actor-Critic](../concepts/privileged-training.md)
- Curriculum、AMP / Motion Tracking、[Sim2Real](../concepts/sim2real.md)
- Teacher–Student 蒸馏、对称增广

## 工程实践

在同一任务上，分别记录达到目标回报所用的环境步数、更新次数和墙钟时间。PPO 留下采样时的对数概率，核对下一批是否重新采样。SAC 另外记录回放池中样本的年龄和每次交互对应的更新次数。

## 局限

并行数增加会缩短固定批量下每条轨迹的时间跨度。四足行走论文中的批量选择依赖具体任务和硬件，不能当成其他控制周期下的最优设置。

## 关联页面

- **算法专页：** [PPO](../methods/ppo.md)、[SAC](../methods/sac.md)、[Policy Optimization](../methods/policy-optimization.md)
- **选型对比：** [PPO vs SAC](../comparisons/ppo-vs-sac.md)、[Query: ppo-vs-sac-for-robots](../queries/ppo-vs-sac-for-robots.md)
- **运控训练闭环：** [humanoid-rl-policy-training-five-modules](./humanoid-rl-policy-training-five-modules.md)
- **Mimic/AMP 线（正交维度）：** [mimic-control-evolution-lineage](./mimic-control-evolution-lineage.md)

## 推荐继续阅读

- [OpenAI Spinning Up](https://spinningup.openai.com/)
- [Schulman et al., PPO, 2017](https://arxiv.org/abs/1707.06347)
- [Haarnoja et al., SAC, ICML 2018](https://proceedings.mlr.press/v80/haarnoja18b.html)
- [Isaac Lab RL 文档](https://isaac-sim.github.io/IsaacLab/main/source/overview/reinforcement-learning/rl_existing_scripts.html)

## 参考来源

公众号提供选题线索。下列一手材料有独立通读记录，按各自版本核对机制和实验。

[GAE](../../sources/papers/gae_reading_arxiv_1506_02438.md) · [PPO](../../sources/papers/ppo_reading_arxiv_1707_06347.md) · [TD3](../../sources/papers/td3-v3-primary-audit.md) · [SAC](../../sources/papers/sac_reading_arxiv_1801_01290.md) · [四足并行训练](../../sources/papers/learning_to_walk_in_minutes_reading_arxiv_2109_11978.md)

- [PinkRobot Off/On-policy 完整演进](../../sources/blogs/wechat_pinkrobot_off_on_policy_rl_evolution_2026-09-15.md)
- [RobotsHub PPO 运控万字解析](../../sources/blogs/wechat_robotshub_ppo_locomotion_fundamentals.md)
- [policy_optimization.md ingest 档案](../../sources/papers/policy_optimization.md)
