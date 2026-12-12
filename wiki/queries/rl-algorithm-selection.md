---
type: query
tags: [rl, locomotion, policy-optimization, humanoid]
status: complete
summary: "> **Query 产物**：本页由以下问题触发：「在足式/人形机器人里，PPO / SAC / TD3 怎么选？」"
updated: 2026-12-12
original:
  - ../../sources/papers/ppo-sac-rl-hyperparameters-originals.md
  - ../../sources/papers/td3-v3-primary-audit.md
sources:
  - ../../sources/papers/ppo-sac-rl-hyperparameters-originals.md
  - ../../sources/papers/td3-v3-primary-audit.md
  - ../../sources/papers/policy_optimization.md
  - ../../sources/personal/rl_runner_types.md
  - ../../sources/papers/inverse_reinforcement_learning_primary_refs.md
---

> **Query 产物**：本页由以下问题触发：「在足式/人形机器人里，PPO / SAC / TD3 怎么选？」
> 综合来源：[Reinforcement Learning](../methods/reinforcement-learning.md)、[Policy Optimization](../methods/policy-optimization.md)、[Locomotion](../tasks/locomotion.md)、[Sim2Real](../concepts/sim2real.md)

# RL 算法选型指南：足式机器人中的 PPO / SAC / TD3

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| SAC | Soft Actor-Critic | 连续控制常用的 off-policy 最大熵算法 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| legged_gym | Legged Gym | 足式机器人 RL 训练的常用开源框架 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| ANYmal | ANYbotics Quadruped | ANYbotics 的四足机器人研究平台 |
| RMA | Rapid Motor Adaptation | 从历史轨迹隐式估计环境参数的快速运动自适应 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| JAX | JAX | 支持自动微分与 XLA 编译的数值计算库 |
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |
| Reward | Reward Function | 塑造强化学习策略行为的标量反馈 |
| TRPO | Trust Region Policy Optimization | 带信赖域约束的策略优化算法，PPO 的前身 |

## 核心结论（先看这里）

| 场景 | 起点 | 用什么指标改选 |
|---|---|---|
| 并行仿真吞吐高、目标是先跑通 | PPO | 同代码栈下到目标回报的墙钟、稳定性和三个以上独立种子的离散程度 |
| 交互预算昂贵、能建立可靠回放 | SAC 或 TD3 | 相同交互步数的学习曲线，再看计入优化时间后的成本；不拿更新次数代替真机交互 |
| 需要随机策略和可调熵约束 | SAC | 温度、回放分布与恢复行为，不默认熵更大就更稳 |
| 希望用确定性策略和可单独控制的探索噪声 | TD3 | 区分收集噪声与目标策略平滑；比较低速接触、接近约束边缘的实际行为 |

BPO、AMP 和 AWR 作为延伸阅读，不把不同奖励、任务或硬件配置下的结果当作这三种优化器的对照。

## 算法对比

### PPO（Proximal Policy Optimization）

**类型**：On-policy，Policy Gradient，随机策略

**原理**：用 clip 约束削弱继续放大优势方向概率比的收益；并非对所有动作概率比或 KL 的硬限制。

$$L^{CLIP} = \mathbb{E}_t \left[\min\left(r_t(\theta)\hat{A}_t,\ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$

**适合足式机器人的原因**：
- 大规模并行仿真（8192+ envs）下 on-policy 收集非常高效
- 在相同采样协议下便于建立基线；稳定性依赖奖励尺度、优势估计和更新步数
- 多个 legged_gym / Isaac Lab 示例以 PPO 做基线；不是硬件系列的统一算法

**缺点**：
- 样本效率低（on-policy，当前批次可重复若干轮，但不把长期历史混作当前 rollout）
- 不适合真实机器人少样本场景

---

### BRRL / BPO（Bounded Policy Optimization, 2026）

**类型**：On-policy / Off-policy 兼容，有界 Ratio 框架

**原理**：将 PPO 的启发式 clip 解释为对“有界重要性比最优策略”的逼近。通过 BPO 损失函数，理论保证依赖论文假设和目标，不能推出有限样本神经策略每轮都变好。

**适合足式机器人的原因**：
- **稳定性**：在 Isaac Lab 人形行走等复杂任务中，比 PPO 更不易出现性能骤降
- **理论范围**：要核对定理使用的边界、估计误差和优化条件，不能当作硬件安全保证
- **性能**：在多个 benchmark 中报告了优于 PPO 的最终性能和收敛速度

**缺点**：
- 作为新算法（2026），生态支持（如 Stable Baselines3）可能尚不如 PPO 成熟
- 引入了有界比率参数，虽有理论指导，仍需微调

---

### SAC（Soft Actor-Critic）

**类型**：Off-policy，Actor-Critic，最大熵框架，随机策略

**原理**：最大化奖励 + 策略熵，自动在探索和利用间平衡。

$$J(\pi) = \sum_t \mathbb{E}\left[r(s_t, a_t) + \alpha \mathcal{H}(\pi(\cdot|s_t))\right]$$

**适合足式机器人的原因**：
- 样本效率高（off-policy，经验回放）
- 熵正则化天然鼓励探索，不易陷入局部最优
- 可在昂贵交互条件下作为候选；须有可用回放、足够安全的探索协议
- 自动温度调节：不需要手调 entropy coefficient

**缺点**：
- 超参数（replay buffer、batch size、温度 α）比 PPO 多
- 大规模并行仿真优势不如 PPO（off-policy 的并行化收益递减）
- 策略的训练分布和部署时执行模式须分别记录

**对「足式里 SAC 能否吃满 GPU 并行」的公开反例/进展：** [LIFT](../entities/lift-humanoid.md)（arXiv:2601.21363）在 **MuJoCo Playground** 上报告 **大 batch + 较高 UTD** 的 JAX SAC 人形预训练，并作为后续 **物理知情世界模型微调** 的统一 backbone；工程前提与任务分布强相关，不宜直接外推到所有 Isaac 栈配置。

**关键超参数**：
- `buffer_size`: 1M（足够大）
- `batch_size`: 256
- `learning_rate`: 3e-4
- `tau`: 0.005（软更新）

---

### TD3（Twin Delayed Deep Deterministic Policy Gradient）

**类型**：Off-policy，Actor-Critic，确定性策略

**原理**：在 DDPG 基础上用双 Critic 减少 Q 值过估计，延迟策略更新。

$$\tilde{a} = \pi_{\theta'}(s') + \text{clip}(\epsilon, -c, c), \quad y = r + \gamma \min_{i=1,2} Q_{\theta_i'}(s', \tilde{a})$$

**适合足式机器人的原因**：
- 确定性策略便于独立管理数据采集时加的探索噪声
- 双 Critic 减少 Q 值过估计，训练更稳定
- 与 SAC 的交互效率差异取决于任务、回放与更新配置

**缺点**：
- 确定性策略探索能力弱（需要额外噪声）
- 地形与接触鲁棒性需要单独对照，不能从算法名推断
- 超参数调节仍复杂

---

### AWR（Advantage-Weighted Regression）

**类型**：Off-policy，回归式策略优化

**原理**：不直接计算策略梯度，而是用优势函数的指数权重 $\exp(A/\beta)$ 对动作做加权监督回归，把策略优化转成监督学习。

**适合足式机器人的原因**：
- 实现极简，不需要信赖域 / clip，调参负担小
- 离策兼容，可无缝吃人类演示或历史回放缓冲区数据
- 作为"调参时间有限"或"有离线/演示数据"场景的备选路径

**缺点**：
- 不能由回归式更新推出相对 PPO/SAC 的渐近排序
- 价值基准网络质量直接决定优势估计的可靠性

详见 [AWR 方法页](../methods/awr.md)。

---

## 足式机器人 RL 实践要点

### 如何做公平对照

固定机器人、动作边界、奖励、终止、域随机配置和评测种子。记录每轮环境步数和更新步数：PPO 记录每批 rollout 的重复轮数，SAC/TD3 记录回放规模与更新采样比；再同时报告样本预算、墙钟、失稳和干预率。在样本受限时，原论文支持比较回放与熵机制，但**不支持通用的 10–100 倍真机优势**。

AMP 增加判别器提供的动作风格信号，不能从此推出用任何动作数据都自然，也不是 PPO 与 SAC 算法本体的同协议对照。参照 [运动先验方法脉络](../methods/reinforcement-learning.md) 的训练与动作库范围。

## 常见错误

把 PPO clip 当硬上界、把 SAC 温度自动调整当成无需验收、把 TD3 目标平滑的噪声与真机探索噪声合并汇报，都会导致错误归因。评价真实部署必须另记失稳、饱和和人工接管。

## 流程与架构图

```mermaid
flowchart TD
    A["固定机器人、奖励、终止和评测协议"] --> B{"交互数据容易获得吗"}
    B -->|"并行仿真吞吐高"| P["PPO：当前 rollout 轮内重用"]
    B -->|"交互昂贵且适合回放"| R{"适合哪种策略接口"}
    R -->|"随机分布和可调熵"| S["SAC：回放与温度"]
    R -->|"确定性动作和独立探索噪声"| T["TD3：回放、双 Q 与目标平滑"]
    P --> E["同样本预算和墙钟比较，并单列失稳与干预"]
    S --> E
    T --> E
```

---

## 关联页面

- [Policy Optimization](../methods/policy-optimization.md) — PPO/SAC/TD3 算法详细说明
- [TD3](../methods/td3.md) — 双 Q 取小、延迟策略更新、目标策略平滑三招修正 DDPG 的确定性 off-policy 基线
- [RL Runner（训练循环编排）](../concepts/rl-runner.md) — 先选循环形态（on/off-policy、离线、蒸馏），再选具体损失
- [AWR](../methods/awr.md) — 优势加权回归，离策/演示数据场景的回归式备选
- [Reinforcement Learning](../methods/reinforcement-learning.md) — RL 方法全景
- [Reward Design](../concepts/reward-design.md) — reward 设计是算法选型之后的核心问题
- [Inverse Reinforcement Learning](../methods/inverse-reinforcement-learning.md) — 从演示学 $r$；风格模仿优先 AMP，要可迁移奖励才用 AIRL
- [Sim2Real](../concepts/sim2real.md) — 仿真训练后如何迁移到真实机器人
- [Locomotion](../tasks/locomotion.md) — 足式 locomotion 任务定义与挑战

## 参考来源

- [PPO 与 SAC 原文：目标、实验、实现附录](../../sources/papers/ppo-sac-rl-hyperparameters-originals.md)
- [TD3 v3 原文：Algorithm 1 与消融](../../sources/papers/td3-v3-primary-audit.md)

- Schulman et al., *Proximal Policy Optimization Algorithms* (2017) — PPO 原论文
- Haarnoja et al., *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning* (2018) — SAC 原论文
- Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods* (TD3, 2018)
- Peng et al., *AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control* (2021)
- Ao et al., *Bounded Ratio Reinforcement Learning* (2026) — BRRL / BPO 原论文
- **ingest 档案：** [sources/papers/policy_optimization.md](../../sources/papers/policy_optimization.md) — PPO/SAC/TD3/TRPO/BRRL 核心论文摘录
