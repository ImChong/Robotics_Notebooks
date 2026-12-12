---
type: method
tags: [rl, policy-optimization, ppo, sac, locomotion]
status: complete
related:
  - ../comparisons/robot-control-eight-paradigms-taxonomy.md
  - ../overview/robot-control-paradigm-rl-intelligent-control.md
  - ./ppo.md
  - ./sac.md
  - ./flashsac.md
  - ./intentional-updates-streaming-rl.md
  - ./reinforcement-learning.md
  - ../entities/paper-stabilizing-rl-with-llms.md
  - ./imitation-learning.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
  - ../formalizations/mdp.md
  - ../formalizations/bellman-equation.md
  - ../queries/rl-hyperparameter-guide.md
  - ../concepts/cartpole.md
original:
  - ../../sources/papers/ppo_reading_arxiv_1707_06347.md
sources:
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
  - ../../sources/blogs/wechat_robotshub_ppo_locomotion_fundamentals.md
  - ../../sources/blogs/wechat_pinkrobot_off_on_policy_rl_evolution_2026-09-15.md
  - ../overview/deep-rl-off-on-policy-evolution.md
summary: "Policy Optimization 汇总 PPO、SAC、TD3 等主流策略更新方法，是机器人 RL 的算法核心。"
updated: 2026-12-12
---

# Policy Optimization

**策略优化**：通过直接对策略参数做梯度上升或近似优化，使期望累积奖励最大化的一类强化学习方法。

## 一句话定义

不学值函数再推策略，而是**直接优化"在每个状态下该怎么行动"的参数**，用梯度或近似梯度做更新。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PO | Policy Optimization | 直接优化策略参数的 RL 算法族 |
| PPO | Proximal Policy Optimization | 机器人 loco 最常用 on-policy 算法 |
| TRPO | Trust Region Policy Optimization | 信任域约束的策略梯度先驱 |
| RL | Reinforcement Learning | 策略优化是 model-free RL 核心 |
| MDP | Markov Decision Process | 策略优化的标准问题形式 |

## 为什么重要

机器人控制的动作空间通常是**连续高维**的（30+ 自由度的关节力矩），Q-learning 类方法在离散动作空间里很强，但对连续动作空间扩展困难。

Policy Optimization 天然适合连续动作空间：
- 策略直接输出连续动作
- 梯度来自 reward 信号，不需要显式建模状态转移
- PPO、SAC 是人形机器人 RL 训练中使用最广泛的两类算法

从 **行为策略 vs 目标策略** 视角梳理 Q-learning→SAC 与 REINFORCE→PPO 完整演进，见 [深度 RL Off/On-policy 技术地图](../overview/deep-rl-off-on-policy-evolution.md)。

## 核心思想

### Policy Gradient 定理

策略梯度的核心等式：

$$\nabla_\theta J(\pi_\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_t \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot G_t \right]$$

其中：
- $\theta$：策略参数
- $G_t$：从时刻 $t$ 起的累积折扣奖励
- $\pi_\theta(a|s)$：参数化策略

直觉：**让"好的动作"概率变高，让"坏的动作"概率变低。**

### Advantage Function

用优势函数 $A(s,a)$ 替代 $G_t$，降低方差：

$$A(s,a) = Q(s,a) - V(s)$$

> "这个动作比平均水平好多少？"——而不是它的绝对回报。估计方法见 [Generalized Advantage Estimation (GAE)](./gae.md)，它通过 λ 权衡偏差与方差。

## 核心原理

```mermaid
flowchart LR
  P["参数化策略 pi_theta(a|s)"] -->|"环境交互 / 并行仿真"| R["采样轨迹 tau & 计算优势 A_hat(s,a) (GAE)"]
  R --> B{"步长约束 / 更新机制"}
  B -->|"On-policy (PPO / TRPO)"| C["clip 概率比或 KL 信赖域限制单步偏移"]
  B -->|"Off-policy (SAC / FlashSAC)"| O["回放池 + 双 Q + 最大熵正则"]
  C & O -->|"梯度上升更新参数"| P
```

策略优化的主线是"采样 → 估计优势 → 限制步长地更新"：策略梯度给出方向（见上文 Policy Gradient 定理），优势函数降方差，信赖域 / clip / 熵正则控制每步更新幅度。PPO 原文（Schulman et al., 2017）指出：对同一批轨迹反复优化未约束的策略梯度目标会造成破坏性的过大更新；裁剪概率比的代理目标是未裁剪目标的悲观下界，只用一阶优化即可对同一批数据做多 epoch 小批量更新。

## 主要分类

| 算法 | 类型 | 特点 | 机器人使用场景 |
|------|------|------|--------------|
| **PPO** | On-policy | 稳定、易调参、clip 约束防止更新过猛 | locomotion 训练主流 |
| **SAC** | Off-policy | 最大熵、样本效率高、自动调温度 | 操作类任务、样本受限场景 |
| **FlashSAC** | Off-policy | SAC + scaling 少更新 + 范数约束；高 DoF sim-to-real 墙钟领先 PPO | 人形/灵巧手高维控制、G1 盲行走 |
| **TRPO** | On-policy | 用 KL 约束保证策略更新安全 | 理论意义大，工程不常用 |
| **AWR** | Off-policy | 用 advantage 加权行为克隆 | IL 与 RL 混合场景 |

### PPO（Proximal Policy Optimization）

当前人形 locomotion RL 中使用最广泛的算法：

$$L^{CLIP}(\theta) = \mathbb{E}_t \left[ \min \left( r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t \right) \right]$$

- $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$：重要性采样比
- $\epsilon$：clip 范围（通常 0.1～0.2）

PPO 的核心思想：**每次更新不要步子太大**，clip 机制防止策略崩溃。

### SAC（Soft Actor-Critic）

最大熵强化学习代表：

$$J(\pi) = \sum_t \mathbb{E}_{(s_t,a_t)\sim\rho_\pi} [r(s_t,a_t) + \alpha \mathcal{H}(\pi(\cdot|s_t))]$$

- $\mathcal{H}$：策略熵
- $\alpha$：温度参数（可自动调节）

SAC 优势：Off-policy，样本效率高；熵正则化鼓励探索；适合精细操作任务。

### FlashSAC（2026）

[FlashSAC](./flashsac.md) 在 SAC 上针对 **高维机器人控制** 做工程化 scaling：1024 并行 env、10M replay、2.5M 参数网络、极低 UTD，并联合 weight/feature/gradient 范数约束与统一熵探索。在 60+ 仿真任务与 **Unitree G1** sim-to-real 盲行走上，墙钟可较 PPO 缩短约一个数量级，同时保持真机稳定——适合「高并行仿真 + 高 DoF + 追墙钟」场景，详见 [PPO vs SAC](../comparisons/ppo-vs-sac.md)。

## 在人形机器人中的典型应用

### 1. Locomotion 训练

最常见的使用方式：
- 在 Isaac Gym / Isaac Lab 中并行启动 4096+ 个环境
- 用 PPO 收集 rollout，更新策略
- 训练数小时获得鲁棒行走策略

代表工作：
- Rudin et al., *Learning to Walk in Minutes* — legged_gym + PPO
- Kumar et al., *RMA* — 适应性策略 + PPO

### 2. 操作任务

SAC 常用于：
- 机械臂抓取
- 灵巧手操作
- 接触丰富的精细任务

### 3. IL 初始化 + RL 微调

先用 BC / AWR 从演示数据初始化策略，再用 PPO / SAC 在线优化，兼顾样本效率和最终性能。

## 新进展：BRRL / BPO（2026）

**Bounded Ratio Reinforcement Learning (BRRL)** 给 PPO 的 clip 目标提供了一个更“可解释”的理论视角：  
在有界重要性比约束下，先定义解析形式的最优策略，再通过 **BPO（Bounded Policy Optimization）** 损失逼近该最优策略。

对工程实践的价值：
- 为 “为什么 PPO 通常有效” 提供了更明确的解释框架（不仅是经验现象）
- 在 MuJoCo / Atari / IsaacLab 报告了与 PPO 对比下更平滑或更高的收敛表现
- 对机器人 RL 来说，尤其适合关注 **训练稳定性** 与 **可解释策略更新** 的场景

当前可将其视为 PPO 家族的一个值得跟踪的新方向：  
**默认 baseline 仍可用 PPO，但在不稳定任务上可以把 BPO 作为对照实验项。**

## 流式设定：Intentional Policy Gradient（2026）

工业界常见的 PPO 实现依赖 **minibatch 与（可选）replay** 来平均梯度噪声。若策略更新必须在 **batch=1、无 replay** 的严格流式条件下进行，固定学习率往往难以控制「策略在概率意义上这一步改了多少」。

**Intentional Policy Gradient**（Sharifnassab et al., 2026）用采样动作的 **$\Delta\log\pi$ 意图** 反解标量步长，使典型策略位移幅度由超参 $\eta$ 标定，小步下与局部 KL 尺度相关，可视为信任域思想在流式优化器上的轻量实例。细节与 TD($\lambda$) 侧对称构造见 [Intentional Updates for Streaming RL](./intentional-updates-streaming-rl.md) 与 [来源笔记](../../sources/papers/intentional_streaming_rl.md)。

## 常见问题和调参技巧

### Reward Shaping
奖励设计是 Policy Optimization 成功的关键：
- 太稀疏：策略难以收敛
- 太密集：容易出现 reward hacking
- 常见组合：存活奖励 + 速度跟踪 + 姿态惩罚 + 关节力矩惩罚

### 观测空间设计
- 包含足够信息（关节角、速度、IMU、接触状态、指令）
- 不要包含仿真中存在但真实环境没有的信息
- Sim2Real 友好的观测设计

### 超参数建议（PPO）
- `num_envs`：4096+（GPU 并行）
- `n_steps`：24～64 步
- `clip_range`：0.1～0.2
- `learning_rate`：3e-4（可衰减）

## 工程实践

- PPO 原文在 MuJoCo 上的默认配置：T=2048、Adam 3e-4、10 epoch、minibatch 64、γ=0.99、λ=0.95；ε=0.2 在其替代目标对比中最佳（ε=0.1 / 0.3 稍差）。
- 并行 actor 各采 T 步再合并为 N·T 的批次是原文算法的标准结构，与上文 Isaac 大规模并行环境的做法一致。
- 策略与价值共享参数时，总损失需加价值误差项与熵奖励项（原文式 9）。
- 机器人侧的 reward 设计、观测设计与超参起点见上文"常见问题和调参技巧"。

## 局限

- on-policy 方法（PPO、TRPO）样本利用率低，依赖大规模并行仿真；样本受限场景更适合 off-policy（SAC 等）。
- PPO 原文自述的结果主要来自 MuJoCo / Roboschool / Atari 基准；Atari 上按末 100 回合成绩 ACER 略占优（PPO 学得快、终局性能不一定最优）。
- 无裁剪无惩罚的目标在其实验中表现明显变差，说明更新幅度约束不可省；clip 只是信赖域的近似，并非严格保证（推断，见 BRRL 对其理论的补充讨论）。
- 超参（ε、epoch 数、minibatch）对不同任务敏感，需按任务调参。

## 参考来源

- Schulman et al., *Proximal Policy Optimization Algorithms* (2017) — PPO 原论文
- Haarnoja et al., *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning* (2018) — SAC 原论文
- Rudin et al., *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning* (2022) — locomotion + PPO 代表
- Ao et al., *Bounded Ratio Reinforcement Learning* (2026) — BRRL/BPO，新近策略优化理论与算法
- Sharifnassab et al., *Intentional Updates for Streaming Reinforcement Learning* (2026) — 流式意图策略梯度与步长反解
- **ingest 档案：** [sources/papers/policy_optimization.md](../../sources/papers/policy_optimization.md)
- [RobotsHub：万字解析运控 PPO](../../sources/blogs/wechat_robotshub_ppo_locomotion_fundamentals.md) — clip 是信赖域的廉价一阶近似；`old_log_prob`
- **ingest 档案：** [sources/papers/intentional_streaming_rl.md](../../sources/papers/intentional_streaming_rl.md)

## 关联页面

- [Maco-RL](../entities/paper-maco-rl.md)：软件智能体长期交互的跨域策略优化，按环境配额混合更新，并独立按任务掌握程度分配采样预算。

- [稳定 LLM 强化学习：MiniRL / IS / MoE Routing Replay](../entities/paper-stabilizing-rl-with-llms.md) — 训练—推理分布偏差与策略陈旧的另一种形式化；论文验证对象是语言模型数学推理而非机器人运控。
- [PPO（Proximal Policy Optimization）](./ppo.md) — clip 代理目标的 on-policy 主力算法
- [SAC（软演员-评论家）](./sac.md) — 最大熵 off-policy 主力
- [FlashSAC](./flashsac.md) — 高维机器人 scaling 式 off-policy（2026）
- [REFINE-DP（论文实体）](../entities/paper-loco-manip-161-157-refine-dp.md) — DPPO（去噪增广 MDP 上的 PPO）+ 低层 PPO 联合微调
- [Reinforcement Learning](./reinforcement-learning.md)
- [Imitation Learning](./imitation-learning.md)
- [Locomotion](../tasks/locomotion.md)
- [Sim2Real](../concepts/sim2real.md)
- [Formalizations: MDP](../formalizations/mdp.md)
- [Formalizations: Bellman 方程](../formalizations/bellman-equation.md)
- [Formalizations: GAE](../formalizations/gae.md) — PPO 使用 GAE 作为优势估计标准实现
- [Intentional Updates for Streaming RL](./intentional-updates-streaming-rl.md) — 无 minibatch 时的策略位移控制
- [SDPG（视觉 RL）](../entities/paper-sdpg-visual-rl-stochastic-decoupled.md) — 随机平滑轨迹梯度 + decoupled 观测的策略改进（arXiv:2605.26478）
- [SDPG（LLM RLVR）](../entities/paper-sdpg-self-distilled-policy-gradient.md) — GRPO + 全词表 privileged 自蒸馏（arXiv:2606.04036；与视觉 SDPG 同名不同物）
- [GRPO（Group Relative Policy Optimization）](./grpo.md) — 组内相对 advantage；[LightNav-0](../entities/paper-lightnav-0.md) 第三阶段在线 RL
- [Query：RL 超参数调参指南](../queries/rl-hyperparameter-guide.md)
- [Cartpole 问题](../concepts/cartpole.md) — 先在 CartPole-v1 / Isaac-Cartpole-v0 跑通 PPO 再选型

## 推荐继续阅读

- [机器人论文阅读笔记：Proximal Policy Optimization Algorithms](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/PPO_Proximal_Policy_Optimization/PPO_Proximal_Policy_Optimization.html)
- Schulman et al., [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347) — PPO 原论文
- Haarnoja et al., [*Soft Actor-Critic*](https://arxiv.org/abs/1801.01290) — SAC 原论文
- Andrychowicz et al., [*Learning dexterous in-hand manipulation*](https://arxiv.org/abs/1808.00177) — 灵巧手操作 PPO 经典
- Ao et al., [*Bounded Ratio Reinforcement Learning*](https://arxiv.org/abs/2604.18578) — BRRL / BPO 原论文
- Sharifnassab et al., [*Intentional Updates for Streaming Reinforcement Learning*](https://arxiv.org/abs/2604.19033) — 流式意图 TD / Q / Policy Gradient 原论文

## 一句话记忆

> Policy Optimization 直接优化策略参数，PPO 和 SAC 是机器人 RL 里最常用的两把刀：PPO 稳定、适合大批量 locomotion 训练；SAC 样本效率高、适合精细操作。
