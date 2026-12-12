---
type: method
tags: [rl, model-based, mbpo, sample-efficiency, sac, world-model]
status: complete
updated: 2026-12-12
summary: "MBPO 让模型从真实回放状态起步生成短分支，再混合真实与合成转移训练 SAC，不对动力学做策略梯度反传。"
related:
  - ./model-based-rl.md
  - ../formalizations/mdp.md
  - ./sac.md
  - ./ppo.md
  - ./td3.md
  - ../concepts/bptt.md
  - ../concepts/latent-imagination.md
  - ../comparisons/model-based-vs-model-free.md
  - ../entities/paper-dreamer-latent-imagination.md
  - ../entities/paper-pets-probabilistic-dynamics-mpc.md
  - ../entities/paper-supermimic.md
sources:
  - ../../sources/papers/mbpo_reading_arxiv_1906_08253_reading_mbrl.md
  - ../../sources/blogs/wechat_senlanke_supermimic_model_based_bptt_review_2026-10-29.md
  - ../../sources/papers/model_based_rl.md
original:
  - ../../sources/papers/mbpo_reading_arxiv_1906_08253_reading_mbrl.md
---

# MBPO（模型式策略优化）

## 一句话定义

**MBPO** 把集成动力学作为短分支数据生成器，将合成与真实转移一起供 [SAC](./sac.md) 更新；不在模型里规划部署动作，也不穿模型反传策略梯度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MBPO | Model-Based Policy Optimization | 真实状态分支的模型式策略优化 |
| SAC | Soft Actor-Critic | 用于更新 actor 与 critic 的异策 RL |

## 为什么重要

模型不必精确预测整回合才能改善真实环境样本效率。论文的保守误差界不能证明任何模型都有用；是否值得用取决于模型对新策略访问分布的泛化误差。

## 主要技术路线与核心机制


```mermaid
flowchart LR
  E["环境交互"] --> D["环境回放"]
  D --> M["拟合概率动力学集成"]
  D --> S["取环境状态作为分支起点"]
  M --> R["执行当前策略并做短模型 rollout"]
  S --> R
  R --> V["合成回放"]
  D --> U["混合批次更新 SAC"]
  V --> U
  U --> E
```

- §4.2 保守界倾向不用模型；§4.3 用经验估计策略偏移下的模型泛化误差，解释何时存在非零 rollout 长度。
- 算法 2 在环境回放上拟合集成模型，用当前策略从真实状态分支。模型合成的转移并非真机或仿真器真实交互。论文 Hopper 消融中，固定单步保留很多收益，长预测轨迹可让策略优化变差。
- Ant 的约 30 万交互步接近 SAC 300 万交互步回报是特定 MuJoCo 曲线比较，不是所有任务都有十倍，也不是墙钟加速。

## 工程实践

报告环境步和优化步两种预算；把 rollout 长度、真实采样比例、模型 holdout 与真实环境回报独立记录。对照保持相同梯度预算的 model-free SAC。官方 README 依赖旧 MuJoCo 1.50 与对应依赖，不承诺在现代环境不改即可运行。

### 源码运行时序（作者实现，静态核对）

```mermaid
sequenceDiagram
  participant A as MBPO._train
  participant D as Env pool
  participant F as FakeEnv
  participant R as Model pool
  participant S as SAC updates
  A->>D: _train_model 取真实转移拟合集成
  A->>A: _set_rollout_length 与 _reallocate_model_pool
  A->>D: sampler.random_batch 抽分支起点
  A->>F: _rollout_model 用当前策略动作预测下一状态与奖励
  F-->>A: 随机集成成员输出及任务终止判断
  A->>R: 写入预测转移，仅未终止样本继续
  A->>D: _do_sampling 写新环境数据
  A->>S: _training_batch 按 real_ratio 混合两种来源
```

作者 Hopper 配置每 250 步更新模型，模型 rollout 长度日程从 1 到 15，`real_ratio=0.05`；这些是该配置的参数，不是 MBPO 的定义。未跑训练。

## 局限

短分支只能限制而不能消除模型偏差。模型误差随策略访问分布变化；论文实验是 MuJoCo 状态输入，不能直接外推视觉或真机部署，样本效率也不等于计算或墙钟效率。

## 推荐继续阅读

§4 三个边界与 §6.2 实验消融应一起看；再用 [PETS](../entities/paper-pets-probabilistic-dynamics-mpc.md) 和 [Dreamer](../entities/paper-dreamer-latent-imagination.md) 对照模型用于规划或梯度传播的不同方式。

## 关联页面

- [MDP](../formalizations/mdp.md)
- [Model-Based RL](./model-based-rl.md) · [SAC](./sac.md)
- [Latent Imagination](../concepts/latent-imagination.md) · [Model-Free vs Model-Based](../comparisons/model-based-vs-model-free.md)

## 参考来源

- [MBPO 原文及源码核对](../../sources/papers/mbpo_reading_arxiv_1906_08253_reading_mbrl.md)
