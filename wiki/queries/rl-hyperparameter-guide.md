---
type: query
tags: [rl, ppo, sac, hyperparameter, locomotion, training]
related:
  - ../methods/policy-optimization.md
  - ../concepts/reward-design.md
  - ../concepts/curriculum-learning.md
  - ../methods/model-predictive-control.md
  - ../tasks/locomotion.md
  - ../methods/ppo.md
  - ../methods/gae.md
original: ../../sources/papers/ppo-sac-rl-hyperparameters-originals.md
sources:
  - ../../sources/papers/ppo-sac-rl-hyperparameters-originals.md
  - ../../sources/papers/policy_optimization.md
  - ../../sources/papers/reward_design.md
  - ../../sources/blogs/wechat_robotshub_ppo_locomotion_fundamentals.md
summary: "RL 超参数调节指南（locomotion 专用）"
updated: 2026-12-12
---

# RL 超参数调节指南（locomotion 专用）

> **Query 产物**：本页由问题「locomotion RL 训练超参数如何选择和调节？」触发。
> Query 类型：操作指南
> 生成日期：2026-04-15
> 问题：训练腿式机器人 locomotion 策略时，PPO/SAC 的关键超参数如何调节？

---

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| SAC | Soft Actor-Critic | 连续控制常用的 off-policy 最大熵算法 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| Reward | Reward Function | 塑造强化学习策略行为的标量反馈 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| MDP | Markov Decision Process | 状态–动作–奖励–转移的标准序贯决策建模框架 |

## 背景

locomotion RL 的超参数调节与标准游戏 RL 有显著差异：仿真并行度高、observation/action 空间维度大、reward 稀疏性问题突出、sim2real gap 要求训练出鲁棒的策略。

---

## PPO 超参数 Checklist

### 核心超参数

下表是工程试跑范围，不是 PPO 论文的人形默认值。先固定环境、控制周期、训练步数与并行采样数；比较效果时对齐环境步和试验预算，不能只看迭代数。

| 参数 | locomotion 推荐范围 | 说明 |
|------|------------------|------|
| `num_envs` | 2048–8192 | 并行仿真数量；受资源和样本相关性影响，增大不保证更稳 |
| `num_steps` | 24–64 | 每次 rollout 的步数（影响采样跨度、bootstrap 和策略更新频率，不能仅按长短推断训练质量） |
| `batch_size` | `num_envs × num_steps / num_minibatches` | 典型 4096–16384 |
| `num_minibatches` | 4–8 | 每批 rollout 的 minibatch 数量 |
| `update_epochs` | 4–10 | 每批数据的训练轮次 |
| `clip_range` (ε) | 0.1–0.2 | PPO clip；locomotion 通常用 0.2，精细任务用 0.1 |
| `value_loss_coef` | 0.5–2.0 | value function 损失权重 |
| `entropy_coef` | 0.001–0.01 | 探索熵正则化；locomotion 中不宜过大 |
| `gamma` (折扣因子) | 0.97–0.99 | locomotion 长程任务用 0.99；**按步数计**，控制频率升高时同样 $\gamma$ 覆盖的真实时间变短 |
| `lambda` (GAE) | 0.90–0.97 | bias-variance 折中；0.95 是默认起点。$\gamma$ 管看多远，$\lambda$ 管信不信 critic |
| `lr` (学习率) | 1e-4–3e-4 | Adam 优化器；可用线性 decay |
| `max_grad_norm` | 0.5–1.0 | 梯度裁剪，稳定训练 |

### 调参优先级

```
1. num_envs × num_steps → 数据吞吐量（最影响训练速度）
2. gamma + lambda → reward 传播（最影响收敛方向）
3. clip_range + update_epochs → 更新稳定性
4. entropy_coef → 探索 vs 利用
```

---

## SAC 超参数 Checklist

| 参数 | locomotion 推荐范围 | 说明 |
|------|------------------|------|
| `replay_buffer_size` | 1e6–5e6 | 样本重用率高，需要大 buffer |
| `batch_size` | 256–4096 | 依赖任务、更新数据比和采样预算；先用同一实验配置比较 |
| `lr_actor/critic` | 3e-4–1e-3 | 独立学习率；critic 可稍大 |
| `tau` (软更新) | 0.005–0.01 | target network 更新速率 |
| `alpha` (温度) | 自动调节 | 使用自动 entropy tuning（SAC paper 推荐） |
| `target_entropy` | `-dim(action)` | 通常取 `-action_dim`，是连续动作任务常见启发，不保证适合有不同动作归一化或控制约束的机器人 |
| `update_frequency` | 1–4 | 每步环境交互后的梯度更新次数 |

---

### 两篇原文的可比较口径

PPO 的 clip 作用在新旧策略似然比的代理目标，不是 KL 硬约束或真实动作限幅；SAC 的自动温度更新是目标熵约束的对偶优化。跨控制频率比较时，若希望保持同一指数时间尺度，从旧步长换到新步长可用旧折扣的步长比次幂作起点；优势估计、截断和奖励积分还要独立核对。

## Reward 函数调参 Checklist

### 常见 reward 项权重范围（locomotion）

| Reward 项 | 推荐权重 | 说明 |
|----------|---------|------|
| 前进速度奖励 | 1.0（归一化基准） | 任务核心信号 |
| 姿态稳定惩罚 | -0.1 ~ -0.5 | 防止躯干倾斜 |
| 能量/扭矩惩罚 | -0.01 ~ -0.1 | 减少能耗，泛化更好 |
| 关节速度惩罚 | -0.001 ~ -0.01 | 防止抖动，sim2real 关键 |
| 接触力惩罚 | -0.01 ~ -0.1 | 防止硬接触；改善地形适应 |
| 足端滑移惩罚 | -0.1 ~ -1.0 | 防止打滑；sim2real 必须项 |
| 存活奖励 | 0.1 ~ 1.0 | 防止策略"坐下" |

### 调参规则

1. **先调任务奖励，再调正则惩罚**：确认策略能完成任务后再加惩罚项
2. **惩罚项权重从小开始**：初始设 0.01–0.05，观察是否抑制主任务学习
3. **能量惩罚 = sim2real 利器**：减少关节抖动和扭矩尖峰，是最廉价的 sim2real 改善手段
4. **课程学习优先于奖励 shaping**：难以 shape 的任务改用渐进式课程

---

## 常见问题诊断

| 现象 | 可能原因 | 解决方案 |
|------|---------|---------|
| 策略不动（reward ≈ 0） | entropy 太低 / reward 太稀疏 | 提高 entropy_coef / 添加进度奖励 |
| 训练不稳定（reward 剧烈振荡） | lr 过大 / clip_range 过大 | 降低 lr / 降至 0.1 / 增加 max_grad_norm |
| 策略在真机上抖动 | 关节速度 / 扭矩惩罚不足 | 提高关节速度惩罚权重 |
| 策略速度快但步态奇怪 | 缺少步态对称性约束 | 添加脚频约束 / air time reward |
| 训练后期无提升（平台期） | 数据探索不足 | 增加 entropy / 降低课程难度 |
| clip fraction 接近 0 或过高 | 更新太保守或太猛 | 过低：升 lr / 加 epoch；过高：降 lr、收紧 $\varepsilon$、KL early stop |
| value loss 在降但 return 不动 | critic 拟合当前（可能很差的）策略 | 别把 value loss 当进度条；查 reward hacking / 探索塌缩 / clip 把更新压死 |
| 提高控制频率后策略变短视 | $\gamma$ 未随频率调整 | 有效视野是 $1/(1-\gamma)$ **步**；想看同样秒数就加大 $\gamma$ |

---

## 流程与架构图

```mermaid
flowchart TD
    P1["1. 数据吞吐: 设 num_envs x num_steps (或 SAC buffer_size)"] --> P2["2. Reward 传播: 按控制频率设 gamma 有效视野 + GAE lambda"]
    P2 --> P3["3. 更新稳定性: clip_range + update_epochs + max_grad_norm"]
    P3 --> P4["4. 探索与正则: 先调任务奖励, 再从小加入能量/速度惩罚与 entropy_coef"]
    P4 --> Diag{"训练与真机现象诊断"}
    Diag -->|"策略不动 (reward 接近 0)"| F1["提高 entropy_coef / 补进度奖励或课程"]
    Diag -->|"训练剧烈振荡"| F2["降低 lr / clip_range 降至 0.1 / 增大 max_grad_norm"]
    Diag -->|"真机抖动"| F3["提高关节速度与扭矩惩罚权重"]
    Diag -->|"clip fraction 异常或 value loss 降但 return 不动"| F4["排查 reward hacking / 探索塌缩 / 调 lr 与 KL early stop"]
    Diag -->|"收敛且稳定"| Done["导出策略验证"]
```

---

## 关联页面
- [策略优化方法](../methods/policy-optimization.md)
- [Reward 设计](../concepts/reward-design.md)
- [课程学习](../concepts/curriculum-learning.md)
- [Locomotion 任务](../tasks/locomotion.md)
- [GAE（广义优势估计）](../formalizations/gae.md) — λ 超参数直接对应 GAE 的 bias-variance 折中
- [PPO](../methods/ppo.md) — clip / `old_log_prob` / 有效视野
- [MDP（马尔可夫决策过程）](../formalizations/mdp.md) — RL 超参数的数学基础框架

## 参考来源
- [PPO 与 SAC 原文及参数作用范围](../../sources/papers/ppo-sac-rl-hyperparameters-originals.md)
- [policy_optimization.md](../../sources/papers/policy_optimization.md)
- [reward_design.md](../../sources/papers/reward_design.md)
- [RobotsHub：万字解析运控 PPO](../../sources/blogs/wechat_robotshub_ppo_locomotion_fundamentals.md) — $\gamma$ 与控制频率、clip fraction、value loss 陷阱
