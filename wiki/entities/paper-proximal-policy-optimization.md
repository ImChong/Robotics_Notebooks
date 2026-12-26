---
type: entity
project_id: proximal-policy-optimization-2017
tags: [paper, openai, reinforcement-learning, policy-optimization, locomotion]
status: complete
updated: 2026-12-25
arxiv: "1707.06347"
code: https://github.com/openai/baselines
summary: "PPO 用概率比裁剪或自适应 KL 惩罚构造策略更新代理目标；在新采样数据上多 epoch 优化，兼顾第一阶实现与经验稳定性。"
original: ../../sources/papers/ppo_reading_arxiv_1707_06347.md
sources:
  - ../../sources/papers/ppo_reading_arxiv_1707_06347.md
  - ../../sources/repos/openai-baselines-ppo-audit.md
related:
  - ../methods/ppo.md
  - ../methods/reinforcement-learning.md
  - ../comparisons/ppo-vs-sac.md
  - ./paper-soft-actor-critic.md
---

# Proximal Policy Optimization Algorithms（PPO，2017）

## 一句话定义

在每轮用旧策略收集样本后，PPO 通过截断新旧策略的概率比构造保守的代理目标，对同一批样本进行多个 SGD/Adam epoch 后再重新采样。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 近端策略优化 |
| TRPO | Trust Region Policy Optimization | 信赖域策略优化 |
| GAE | Generalized Advantage Estimation | 广义优势估计 |
| KL | Kullback-Leibler Divergence | 分布差异度量 |

## 为什么重要

训练足式机器人时可在并行环境里高吞吐采集新策略数据，将更新稳定性与样本利用率做折中；不能由仿真结果推断真机稳定性。

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | John Schulman、Filip Wolski、Prafulla Dhariwal、Alec Radford、Oleg Klimov |
| 机构 | OpenAI |
| 原文 | [arXiv:1707.06347v2](https://arxiv.org/abs/1707.06347v2)，2017 |
| 作者组织源码 | [OpenAI Baselines](https://github.com/openai/baselines)（公开历史实现；不是现代 GPU RL 框架） |

## 核心原理

定义 $r_t=\pi_\theta(a_t|s_t)/\pi_{old}(a_t|s_t)$，裁剪目标为 $E[\min(r_t\hat A_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t)]$。正优势禁止靠无限提高概率比获益，负优势禁止靠无限降低比值获益，但不等于所有动作概率比都必然被约束在区间内。原文同时给出自适应 KL 惩罚变体。Actor-critic 可加价值误差与熵奖励；截断 GAE 利用末状态 value bootstrap。

## 流程总览

```mermaid
flowchart LR
  A["冻结旧策略概率"] --> B["N 个环境采样 T 步"]
  B --> C["奖励、价值、旧 log probability"]
  C --> D["计算 GAE 与返回"]
  D --> E["多 epoch mini-batch 更新"]
  E --> F["新策略"]
  F --> A
```

## 连续控制与 Atari 评测的算法对比

7 个 MuJoCo 环境各 100 万步、每个设置 3 seeds，21 个 run 平均归一化得分；无裁剪/惩罚 -0.39，clip 0.1/0.2/0.3 为 0.76/0.82/0.70（表1，随机=0、最佳=1，并非成功率）。Roboschool 人形前进、转向与起身均为仿真。Atari 49 游戏、三次实验：PPO 在全训练期平均奖励赢 30 个，最后 100 episode 平均奖励赢 19 个；ACER 分别 18、28（表2）。

## 源码运行时序图

核对 Baselines 的 `ppo2.py`、`runner.py`、`model.py`；此实现额外包含 advantage 标准化、value clip 和梯度裁剪，不能与论文默认值混为一谈。

```mermaid
sequenceDiagram
  participant L as ppo2.learn
  participant R as Runner.run
  participant M as Model
  participant E as VecEnv
  L->>R: 采集 nsteps
  loop 每个环境步
    R->>M: step(obs)
    M-->>R: action value neglogp
    R->>E: step(action)
    E-->>R: obs reward done infos
  end
  R->>M: value(last_obs)
  R-->>L: returns masks actions values neglogp
  loop noptepochs 和 mini-batch
    L->>M: train(lr, cliprange, batch)
    M-->>L: loss entropy approximate KL clipfrac
  end
```

## 工程实践

记录环境步数、更新数、每次 rollout 的时间窗、GAE terminal mask、reward 和动作界限。原论文 MuJoCo 超参（表3）为 horizon 2048、lr 3e-4、epochs 10、batch64、gamma=.99、lambda=.95；不能直接照抄给 G1 大规模并行仿真。

## 局限与风险

论文未验证真实机器人。clip 只是代理目标，不是硬约束或安全保证；不同环境吞吐、奖励、动作空间会改变算法排序。历史代码依赖旧 TensorFlow/Gym，本次静态通读未执行训练。

## 结论

PPO 的独特贡献是无需二阶求解即可让策略在受控代理目标上复用近期数据。机器人上选用 PPO 应根据吞吐、样本预算、奖励和控制接口重新验收。

## 关联页面

- [PPO 方法](../methods/ppo.md) · [SAC 论文](./paper-soft-actor-critic.md)
- [强化学习](../methods/reinforcement-learning.md) · [PPO vs SAC](../comparisons/ppo-vs-sac.md)

## 参考来源

- [原文核对](../../sources/papers/ppo_reading_arxiv_1707_06347.md)
- [官方历史源码核对](../../sources/repos/openai-baselines-ppo-audit.md)

## 推荐继续阅读

- [arXiv v2](https://arxiv.org/abs/1707.06347v2)
- [OpenAI Baselines PPO2](https://github.com/openai/baselines/tree/master/baselines/ppo2)
