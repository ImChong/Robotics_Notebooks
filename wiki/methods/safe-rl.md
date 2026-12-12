---
type: method
tags: [rl, safety, control, cmdp, optimization]
status: complete
updated: 2026-12-12
related:
  - ./reinforcement-learning.md
  - ../concepts/control-barrier-function.md
  - ../concepts/safety-filter.md
  - ../formalizations/cmdp.md
  - ../queries/robot-policy-debug-playbook.md
  - ../entities/paper-importance-sampling-pca-av-failures.md
  - ../entities/paper-pac-man-perceptive-cbf-rl.md
  - ../entities/isaac-rl-two-wheel-legged-bot.md
original: ../../sources/papers/brunke_safe_learning_robotics_arxiv_2108_06266.md
sources:
  - ../../sources/papers/privileged_training.md
  - ../../sources/papers/importance_sampling_pca_av_failures_arxiv_2607_18106.md
  - ../../sources/papers/pac_man_perceptive_cbf_rl_arxiv_2607_28623.md
summary: "安全强化学习（Safe RL）旨在满足显式安全约束的前提下优化策略，常用方法包括 Lagrangian 优化、受限策略投影和安全层屏蔽。它是机器人部署至物理世界的必经之路。"
---

# Safe RL（安全强化学习）

**安全强化学习（Safe Reinforcement Learning, Safe RL）** 是近年来强化学习领域发展最快、在机器人实体部署中最为核心的一个分支。其根本宗旨在于：在智能体（Agent）持续试错、学习和最大化任务奖励（Reward）的过程中，能够**提供数学或经验层面上的绝对安全保证**，确保其行为永远不违反预定义的物理边界或致命约束。

## 一句话定义

**Safe RL（安全强化学习）** 在策略优化与在线探索中显式约束状态与执行器物理边界（经 CMDP 期望约束、控制屏障惩罚/终止或外置安全过滤器），确保机器人训练与真机部署可控而不致硬件损伤。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Reward | Reward Function | 塑造强化学习策略行为的标量反馈 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| CMDP | Constrained Markov Decision Process | 带代价约束的 MDP，安全强化学习的标准形式 |
| MDP | Markov Decision Process | 状态–动作–奖励–转移的标准序贯决策建模框架 |
| SAC | Soft Actor-Critic | 连续控制常用的 off-policy 最大熵算法 |
| QP | Quadratic Programming | 将 WBC/控制问题写成二次规划的标准求解形式 |
| CBF | Control Barrier Function | 用前向不变集保证安全约束的控制屏障函数 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |

## 为什么重要（为何需要 Safe RL）

在传统的无模型强化学习（Vanilla Model-Free RL）中，处理约束最常见的手法是**奖励塑形（Reward Shaping）**——即在奖励函数中直接减去违反规则的惩罚项（例如：$R = r_{task} - 100 \times \text{撞墙}$）。然而，这种软性惩罚在复杂的具身智能应用中存在难以逾越的障碍：

1. **不可预知的权衡（Reward Hacking）**：如果目标奖励过高，机器人可能宁愿承受一定惩罚（擦墙走）也要完成任务；如果惩罚极高，策略可能直接崩溃，学习到“只要我不动，就不会犯错”的次优解。
2. **缺乏硬边界（No Hard Guarantees）**：普通的策略梯度优化（如 PPO）没有任何机制保证下一步动作绝对安全，在真实硬件（如机械臂、双足机器人）的训练和部署中，这意味着必然发生的撞击毁损风险。
3. **探索期的危险性**：强化学习在早期依赖高方差的随机动作探索空间，这就决定了它不可能在零样本、纯黑盒的情况下安全地在物理世界直接试错。

## 核心原理：受限马尔可夫决策过程 (CMDP)

Safe RL 在理论上主要构建于 **Constrained MDP (CMDP)** 之上。在 CMDP 中，除了标准的奖励函数 $R(s, a)$ 外，还显式引入了一组独立的代价函数 $C_i(s, a)$ 和对应的阈值 $\hat{c}_i$。优化的核心目标从“无底线最大化”变为了严谨的带约束优化问题：
$$ \max_{\pi} J_R(\pi) \quad \text{s.t.} \quad J_{C_i}(\pi) \leq \hat{c}_i \quad \forall i $$

详情请参阅：[Constrained MDP 形式化](../formalizations/cmdp.md)

## 主要分类

为了求解 CMDP 并实现实机部署，学术界和工业界沉淀了以下四条核心技术路线：

```mermaid
flowchart LR
  S["CMDP 问题 max J_R(pi) s.t. J_C(pi) <= c_hat"] --> R{"约束执行层次"}
  R -->|"训练期对偶 / 信赖域"| LAG["Lagrangian 对偶或 CPO 投影<br/>(保证期望或更新步安全)"]
  R -->|"执行期安全屏蔽"| SH["Safety Filter (CBF / MPC)<br/>将动作投影至安全可行集"]
  R -->|"临界接管恢复"| REC["Recovery RL<br/>鉴别边界并切换至救场策略"]
```

### 1. 拉格朗日对偶法 (Lagrangian Methods / Reward Penalty)
最广泛使用的入门级方法。它将带约束的优化问题通过拉格朗日乘子 $\lambda$ 转化为无约束的 Min-Max 博弈问题。
- **机制**：当策略违反安全约束时，自动调大 $\lambda$（相当于加重惩罚权重）；当策略非常安全时，自动调小 $\lambda$ 以鼓励任务探索。
- **代表作**：PPO-Lagrangian, SAC-Lagrangian。
- **优缺点**：实现成本极低，极易与现有算法结合。但 $\lambda$ 的自动更新常常导致训练曲线剧烈震荡（Oscillation），且这种方法依然只能保证“训练收敛后的期望代价”是安全的，无法保证单步（Step-wise）绝对安全。

### 2. 受限策略优化 (Constrained Policy Optimization, CPO)
CPO 是一种更为严谨的自然梯度法。它在每次更新策略参数 $\theta \to \theta'$ 时，都在当前点处进行泰勒展开，将非线性的 CMDP 局部化为一个带有 KL 散度约束（信任域）和线性安全代价约束的**二次规划（QP）问题**。
- **机制**：确保每一次参数更新产生的旧新策略偏差，不仅不会使得性能崩塌，更保证更新后的新策略严格停留在可行安全域内。
- **代表作**：CPO, PCPO。
- **优缺点**：理论保证强，单调改进。但在高维连续动作空间中，求解 Hessian 矩阵及其逆矩阵的计算开销极大。

### 3. 安全层屏蔽器 (Safety Layers / Shielding)
这是一种被广泛应用于工业机器人落地的架构：把“学习”和“安全”彻底解耦。RL 策略网络完全自由地最大化任务奖励；但在网络输出 $a_{raw}$ 后，拦截并通过一个基于底层控制理论的**安全过滤器（Safety Filter）**。
- **机制**：利用控制屏障函数（CBF, Control Barrier Functions）或模型预测控制（MPC）。如果 $a_{raw}$ 会导致机器人进入危险状态，过滤器会通过 QP 求解将其投影到安全空间内最近的动作 $a_{safe}$ 上再执行。
- **优缺点**：这是目前唯一能提供微秒级**硬约束（Hard Constraint）**绝对保障的方法，非常适合直接在实机上跑。但由于拦截动作改变了环境反馈，可能导致上层 RL 产生严重的偏差（即屏蔽器隐瞒了世界的真实样貌）。

### 4. 恢复强化学习 (Recovery RL)
这种框架通常训练两套相互独立的策略。
- **Task Policy**：专注于最高效率完成任务。
- **Recovery Policy**：一套经过专门离线数据训练的“救场策略”。一旦系统基于某个鉴别器（如到达了危险边界的临界区），鉴别器会强制剥夺 Task Policy 的控制权，将控制权交给 Recovery Policy，由它引导机器人返回安全地带后再交还控制权。

## 典型实机应用场景

- **四足与双足机器人**：保证质心投影始终在可恢复区域内，避免侧翻损伤结构。
- **机械臂柔性人机协作**：在接触丰富（Contact-rich）或有人类工程师协同装配的场景中，保证任何非预期动作下的力矩突变不会造成人员伤害。
- **自动驾驶**：在变道、并线模型中设定无法逾越的安全距离。
- **验证侧互补：** 在线 Safe RL / 安全层管「部署时别越界」；商业栈上用 AST/DiFS + PCA 挖稀有碰撞与 eigenfailures 见 [Importance Sampling + PCA（商业 AV）](../entities/paper-importance-sampling-pca-av-failures.md)（离线验证，不替代硬约束）。
- **感知感知 CBF-RL：** [PAC-MAN](../entities/paper-pac-man-perceptive-cbf-rl.md) 把全身 Link-CBF 写进训练奖励、部署去掉运行时滤波，在 Unitree G1 上用机载掩膜深度零样本躲避球（19/20）。

## 工程实践

- **从确定性仿真走向不确定真机（Brunke et al., arXiv:2108.06266v2 § 4）**：纯奖励罚或期望 CMDP 在训练未收敛前仍会出现违例；实际足式与人形真机常联合采用「约束即终止 + PAC-MAN/SafeWBC 类感知-安全过滤 + 物理级阻尼急停」。

## 局限与常见误区

- 算法级期望安全约束无法替代功能安全级硬保护（参见 Fail-Passive Gap）；域随机化外推失败时仍需要独立保护策略接管。

## 关联页面

- [人形机器人视觉闪避与姿态恢复](../entities/paper-humanoid-boxing-defense.md) — 用安全到达目标合并过程约束和最终站姿，通过仿真与小样本真机实验分开核对。

- [SAE DQN 换道决策（摘要核验）](../entities/paper-sae-lane-change-dqn-2022.md)：公开摘要提到台架和实车，不能据此推出安全保证。- [Reinforcement Learning](./reinforcement-learning.md)
- [Control Barrier Function](../concepts/control-barrier-function.md)
- [Safety Filter](../concepts/safety-filter.md)
- [Constrained MDP](../formalizations/cmdp.md)
- [Query：机器人策略排障手册](../queries/robot-policy-debug-playbook.md)
- [Importance Sampling + PCA（商业 AV 失败挖掘）](../entities/paper-importance-sampling-pca-av-failures.md)
- [PAC-MAN（感知感知 CBF-RL 躲避球）](../entities/paper-pac-man-perceptive-cbf-rl.md)
- [lab.flamingo](../entities/isaac-rl-two-wheel-legged-bot.md) — CaT（约束即终止）在双轮足 Isaac Lab 任务上的实现

## 参考来源
- [brunke_safe_learning_robotics_arxiv_2108_06266.md](../../sources/papers/brunke_safe_learning_robotics_arxiv_2108_06266.md) — Brunke et al., *Safe Learning in Robotics* (arXiv:2108.06266v2 全文综述)
- [机器人论文阅读笔记：RMA](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/RMA_Rapid_Motor_Adaptation/RMA_Rapid_Motor_Adaptation.html)
- Achiam, J., et al. (2017). *Constrained Policy Optimization*.
- Ray, A., et al. (2019). *Benchmarking Safe Deep Reinforcement Learning*.
- [sources/papers/privileged_training.md](../../sources/papers/privileged_training.md)
- [PAC-MAN 论文策展](../../sources/papers/pac_man_perceptive_cbf_rl_arxiv_2607_28623.md)

## 推荐继续阅读

- [CMDP 形式化](../formalizations/cmdp.md) — 约束优化数学底座
- [Safety Filter](../concepts/safety-filter.md) — 运行时硬投影安全壳
