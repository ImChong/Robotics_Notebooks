---
type: method
tags: [rl, model-based, planning, locomotion, sample-efficiency, horizon-robotics]
status: complete
updated: 2026-12-29
related:
  - ../entities/paper-ma-bptt.md
  - ../entities/paper-yanling.md
  - ./mbpo.md
  - ../concepts/bptt.md
  - ./td3.md
  - ../comparisons/robot-control-eight-paradigms-taxonomy.md
  - ../concepts/rl-runner.md
  - ../overview/robot-control-paradigm-rl-intelligent-control.md
  - ../methods/gaussian-process-control.md
  - ../entities/richard-sutton.md
  - ../entities/paper-navwam-goal-conditioned-visual-navigation-wam.md
  - ../concepts/world-action-models.md
  - ../concepts/latent-imagination.md
  - ../entities/paper-shenlan-wm-13-dreamerv3.md
  - ../entities/open-dreamer.md
  - ../overview/world-models-route-03-virtual-sandbox.md
  - ../entities/paper-online-mbrl-robot-control.md
  - ../entities/paper-td-mpc2.md
  - ../entities/paper-lucid.md
  - ../entities/paper-motus2.md
  - ../entities/paper-muzero-planning-latent-dynamics.md
sources:
  - ../../sources/blogs/wechat_senlanke_supermimic_model_based_bptt_review_2026-10-29.md
  - ../../sources/papers/world-model-consultation-study.md
  - ../../sources/repos/robot-world-model-study.md
  - ../../sources/personal/rl_runner_types.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
  - ../../sources/blogs/sutton_one_step_trap.md
  - ../../sources/sites/incompleteideas-net-rich-sutton.md
  - ../../sources/repos/open-dreamer.md
  - ../../sources/papers/online_mbrl_robot_control_arxiv_2510_18518.md
  - ../../sources/papers/lucid_arxiv_2608_07746.md
  - ../../sources/papers/motus2_arxiv_2608_30237.md
original:
  - ../../sources/papers/mbpo_reading_arxiv_1906_08253_reading_mbrl.md
summary: "Model-Based RL 借助环境模型提升样本效率，在机器人控制中常与规划和世界模型结合。"
---

# Model-Based RL（基于模型的强化学习）

**Model-Based RL（MBRL）**：在强化学习中，智能体显式学习或利用环境的动力学模型，通过在模型中规划或生成虚拟经验来提升样本效率。

## 一句话定义

> 先学会世界是怎么运作的（模型），再用这个模型来练技能——而不是只靠和真实环境反复试错。

---

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MBRL | Model-Based Reinforcement Learning | 先学/用环境模型再规划或想象 rollout |
| RL | Reinforcement Learning | 与 model-free 对照的总称 |
| MDP | Markov Decision Process | 状态–动作–转移的标准建模 |
| MPC | Model Predictive Control | 与 learned model 结合的规划实例 |
| Dreamer | Dreamer (World Models) | 潜空间想象训练的 MBRL 代表 |

## 为什么重要

Model-Free RL 的核心问题：**样本效率低**。

在机器人任务中：
- 真实机器人每次交互有物理成本（时间、硬件损耗）
- 仿真虽然可以并行加速，但高保真度仿真依然慢
- 复杂操作任务需要大量探索

MBRL 的价值：
- **样本效率**：利用模型生成虚拟经验（Model Rollouts），减少真实交互
- **规划能力**：有了模型可以做前向搜索/轨迹优化
- **迁移性**：模型可以跨任务复用（学一次世界模型，解多个任务）

---

## 主要分类

```mermaid
flowchart LR
  E["真实交互样本"] --> M["学习动力学/世界模型 f_hat(s,a)"]
  M -->|"范式 1: Dyna / MBPO"| V["短 rollout 虚拟经验 -> 更新价值与策略"]
  M -->|"范式 2: 在线规划"| P["MPC / MPPI / CEM 前瞻搜索动作"]
  M -->|"范式 3: 潜空间想象梯度"| D["Dreamer / BPTT 穿模优化 Actor"]
  V & P & D --> E
```

### 范式 1：Dyna 架构（经典）

$$\text{真实经验} \rightarrow \text{学习模型} \rightarrow \text{模型生成虚拟经验} \rightarrow \text{更新策略}$$

- 与真实环境交互收集少量数据
- 学习动力学模型 $\hat{f}(s, a) \rightarrow s'$
- 用模型采样大量虚拟轨迹
- 用真实 + 虚拟经验更新 value function / 策略

### 范式 2：基于规划的 MBRL

直接在模型中做轨迹优化，不显式学习策略。

代表：MPC（Model Predictive Control）、MPPI、CEM。

**导航世界模型对照：** 传统 **navigation world model**（如 NWM、Cosmos Predict 2）常在预测未来后用 **CEM** 在动作空间搜索轨迹；[NavWAM](../entities/paper-navwam-goal-conditioned-visual-navigation-wam.md) 把 **未来观测、value 与 action** 绑进 **同一扩散策略**，默认 **policy 模式** 直接输出 action chunk，在 go stanford image-goal 与真机上相对 **NWM+CEM** 报告增益（arXiv:2606.13494）——可视作 **learned model + 内嵌策略** 相对 **learned model + 外置 CEM** 的工程对照。

**可控视频 WM 基座（后训练入口）：** [Astronex-World 1.0](../entities/paper-astronex-world-1.md)（arXiv:2609.20034）预留 **64-D action I/O**，可作 imagined rollout 的视觉层；robotics post-train 仍待单独验收。

$$a^* = \arg\max_{\{a_t\}_{t=0}^{H}} \sum_{t=0}^{H} r(s_t, a_t)$$

每步都重新规划，不需要预先学好的策略。

### 范式 3：世界模型（World Model）

在潜空间中学习紧凑的世界表示，在潜空间中规划和想象。

代表：Dreamer 系列。

**与人形硬件相关的另一条公开路线（非 RSSM）：** [LIFT](../entities/lift-humanoid.md) 在 **显式刚体动力学** 上学习 **接触/耗散残差**，并把 **随机策略探索** 主要限制在 **模型 rollout**，以便在 **分钟级** 实机数据预算下讨论微调稳定性；与潜空间世界模型互补而非替代。

$$s_t \sim q_\phi(s_t | s_{t-1}, a_{t-1}, o_t), \quad \hat{o}_t \sim p_\theta(\hat{o}_t | s_t)$$

---

[DiffDreamer](../entities/paper-diffdreamer-quadrotor.md) 将外部动态的潜空间想象与四旋翼可微物理 rollout 同步，用分解奖励训练敏捷控制策略。

## 代表性算法

先按「模型学在哪、动作从哪出」定位，再读下面各节：

| 算法 | 模型形式 | 动作来源 | 主要适用面 |
|------|----------|----------|------------|
| [Dreamer / DreamerV3](#dreamer-dreamerv3-hafner-et-al) | RSSM 潜空间 | 想象轨迹训 Actor-Critic | 通用基准、样本稀缺 |
| [MBPO](#mbpo-model-based-policy-optimization-janner-et-al-2019) | 神经网络集成 | 短 rollout 混合训 SAC | 连续控制、样本效率 |
| [PETS](#pets-probabilistic-ensembles-with-trajectory-sampling-chua-et-al-2018) | 概率集成 | CEM 在线规划（无策略） | 真机操作、数据极少 |
| [TD-MPC / TD-MPC2](#td-mpc-td-mpc2) | 隐式潜空间 | MPPI 规划 + TD 价值截断 | 操作 + locomotion |
| [RWM / RWM-U](#rwm-rwm-u-eth-rsl-工程参考) | 集成 RNN + 特权头 | 想象 rollout 训策略 | 腿足速度跟踪工程栈 |
| [Online MBRL](#online-mbrl-via-online-optimization-真机一阶更新) | 真机缓冲在线学 | 真实轨迹一阶策略梯度 | 液压/软体等难仿真平台 |
| [WAM 内嵌 MBRL](#wam-内嵌-mbrl-共享参数-gwm) | 联合 video–action 模型 | 同一模型自问自答 | 灵巧操作闭环 |

### Dreamer / DreamerV3（Hafner et al.）

**核心思想**：学习一个紧凑的循环世界模型（RSSM），在潜空间中想象未来，用想象轨迹训练 Actor-Critic。

#### RSSM（Recurrent State Space Model）结构

RSSM 将潜状态分为两部分：
- **确定性状态** $h_t$（循环部分，GRU 输出）：携带历史依赖
- **随机状态** $z_t$（随机部分）：表示模型不确定性

```
# RSSM 前向过程（简化伪代码）
h_t = GRU(h_{t-1}, z_{t-1}, a_{t-1})      # 确定性状态转移
z_t ~ p_θ(z_t | h_t)                        # 先验（预测）：从历史预测
z_t ~ q_φ(z_t | h_t, o_t)                  # 后验（观测更新）：用当前观测修正

# 解码
o_t_hat = Dec(h_t, z_t)                     # 重建观测（用于训练）
r_t_hat = Rew(h_t, z_t)                     # 预测奖励
```

#### Latent Imagination 训练流程

```
Phase 1：世界模型学习（真实数据）
  1. 收集真实 trajectories (o_t, a_t, r_t)
  2. 编码观测: o_t → z_t（后验）
  3. 最小化 ELBO = 重建损失 + KL 散度（先验 vs 后验）

Phase 2：Actor-Critic 在潜空间训练（想象数据）
  1. 从任意状态 (h_t, z_t) 出发
  2. 用 RSSM 先验 rollout 未来 H 步：
     (h_{t+1}, z_{t+1}) = RSSM_prior(h_t, z_t, Actor(h_t, z_t))
  3. 用 Critic 估计每步价值，反向传播更新 Actor
  4. 无需真实环境交互！
```

#### DreamerV3 关键改进（Hafner et al., 2023）

| 改进项 | 描述 |
|--------|------|
| 对数变换奖励 | $r → \text{symlog}(r)$ 处理稀疏/大量程奖励 |
| KL 平衡 | 分离 prior/posterior KL 的权重，稳定训练 |
| Free Nats | 设置 KL 最小值，防止后验过度接近先验 |
| 固定学习率 | 跨任务无需调参 → 真正的通用性 |

优点：
- 极高样本效率，几乎在所有任务上优于 Model-Free
- DreamerV3 实现了真正的通用性（Atari/DMControl/Minecraft/机器人）

局限：
- 机器人真实部署的精度要求难以保证（模型误差累积）
- 高频控制（>100Hz）下潜空间动力学不稳定
- 连续高维观测（点云/深度图）的 RSSM 训练仍不稳定

#### Dreamer 4 与开源复现（Open Dreamer）

Dreamer 4（Hafner et al., 2025，[arXiv:2509.24527](https://arxiv.org/abs/2509.24527)）把可扩展交互式视频世界模型推到 Minecraft 级，并强调在世界模型内训练智能体。[Open Dreamer](../entities/open-dreamer.md) 提供 JAX/Flax 的 **tokenizer → dynamics → FVD** 管线与实时 demo；截至入库日 **完整 BC/RL agent 训练环仍在 roadmap**——读 MBRL 时把它当作「可玩的 WM 沙盒复现」，勿默认 agent 环已齐。

#### 人形技能级想象对照（LUCID）

[LUCID](../entities/paper-lucid.md)（arXiv:2608.07746）把 Dreamer 式 actor–critic 接到 **冻结的结构化 latent LLC** 上：世界模型预测的是 **宏步任务状态变化**（物体进度旗标等），不是关节/像素逐步动力学。适合读「分层技能 + 想象 HLC」与标准 RSSM MBRL 的时间尺度差异。

### MBPO（Model-Based Policy Optimization, Janner et al. 2019）

**核心思想**：用神经网络集成模型（Ensemble of Neural Networks）生成短 rollout，与真实数据混合训练 SAC。

- 集成模型（5~7 个网络）检测不确定区域，避免过度利用错误模型
- 短 rollout（1~5 步）避免模型误差累积
- 真实数据 + 模型数据混合训练

在连续控制基准上，MBPO 用约 5% 的 SAC 样本量达到相同性能。

### PETS（Probabilistic Ensembles with Trajectory Sampling, Chua et al. 2018）

**核心思想**：不显式学习策略，直接用模型集成做 CEM（交叉熵方法）规划。

- 模型：概率神经网络集成（捕获认知不确定性 + 偶然不确定性）
- 规划：CEM 在模型中优化动作序列
- 无需策略训练，只需模型 + 规划器

特别适合数据稀少的真实机器人操作场景。

### TD-MPC / TD-MPC2

**核心思想**：结合 Temporal Difference（TD）价值学习和 Model Predictive Control。

- 学习隐空间动力学模型 + 价值函数
- 规划时用 [MPPI](./mppi.md) 在潜空间搜索，用价值函数截断规划 horizon
- 在机器人操作和 locomotion 上都有强结果

### RWM / RWM-U（ETH RSL 工程参考）

**核心思想**：用 **集成 RNN** 学习足式机器人 **状态–动作** 转移与若干 **特权监督头**，再在 **学习到的动力学** 上做 **自回归想象 rollout** 训练策略；官方实现分支为 **在线想象**（仿真持续采数、与 MBPO 叙事相近）与 **纯离线想象**（冻结模型 + 初始状态集、与 MOPO / RWM-U 叙事相近），并以 **Isaac Lab + ANYmal D** 为主参考，另提供 **无仿真 Lite** 仓库降低上手成本。

- 与上文 MBPO / PETS 同属 **「神经动力学 + rollout」** 工具箱，但面向 **腿足速度跟踪** 任务族做了端到端脚本与扩展封装
- 双仓对比、流程图与论文链接见 [Robotic World Model（ETH RSL）](../entities/robotic-world-model-eth-rsl.md)

### Online MBRL via Online Optimization（真机一阶更新）

**核心思想**：对液压/软体等难仿真平台，用真机缓冲在线学 \(f_\theta\)，再用模型 Jacobian 在**真实轨迹**上估计闭环策略梯度并做预条件更新——**不**靠大量想象 rollout 或采样式 MPC。

- HEAP 真机约 **2.5 h** 达 **2.7 cm** 跟踪；同超参迁到缆驱软臂约 **30 episode**
- 仿真对照中相对 [TD-MPC2](../entities/paper-td-mpc2.md) / [DreamerV3](../entities/paper-shenlan-wm-13-dreamerv3.md) 强调「真实代价 + 一阶更新」的稳定与精度
- 实体页与开源状态（确认未开源）：[Online MBRL via Online Optimization](../entities/paper-online-mbrl-robot-control.md)

### QWM（世界模型仅用于 test-time Q 搜索）

[QWM](../entities/paper-qwm.md) 在 **EXPO / RLPD** 等 Q-learning 栈上叠 **学习到的世界模型**：每步用 WM 展开短视界搜索树、**Q 函数打分选动作**，但 **策略与 critic 只在真实转移上更新**——想象轨迹 **不进训练环**，避免经典 MBRL 在 model rollout 上的复合偏差。Robomimic（state）与 LIBERO（pixel）上样本效率与成功率显著优于 TD-MPC2 等；截至 2026-09-21 官方代码 **待发布**（arXiv:2608.17163）。

### WAM 内嵌 MBRL（共享参数 GWM）

[Motus2](../entities/paper-motus2.md) 把 **policy / simulator / evaluator** 做成同一 video–action 模型的三种查询模式：策略提议 action chunk，仿真器想象视觉后果，价值模型评估相对任务进度；**DiffusionNFT** 用 evaluator 信号更新动作通路，**Best-of-N** 在测试时对候选分支排序。失败与次优真机轨迹进入 simulation / evaluation 监督而非动作模仿——与经典「外置动力学 + CEM」MBRL 不同，闭环完全在 **联合 WAM** 内完成（arXiv:2608.30237；截至 2026-10-05 官方 GitHub 仓已建立但仅有路线图 README，代码与权重**尚未发布**）。

---

### NDM Gym（状态动力学的训练与规划评测）

[NDM Gym](../entities/ndm-gym.md) 在同一物理采集管线中比较 SuperTrack 的可微跟踪损失与 SuperMimic 的可微回报目标，并单独计时用模型替代 RoboKit / mbrl-lib 候选步进的收益。它适合做受控系统对照：训练时间、模型步吞吐、端到端规划和误差各有不同口径。

---

## MBRL vs Model-Free RL 对比

| 维度 | MBRL | Model-Free RL |
|------|------|---------------|
| 样本效率 | ✅ 高（可用模型生成数据） | ❌ 低（需大量真实交互） |
| 渐近性能 | ⚠️ 受模型精度限制 | ✅ 理论上可达最优 |
| 实现复杂度 | ❌ 高（需学模型 + 策略） | ✅ 低 |
| 计算效率 | ❌ 推理时规划开销大 | ✅ 策略直接查询 |
| 在机器人上的应用 | 操作任务、真实机器人 | Locomotion（高频控制） |
| 代表算法 | Dreamer, MBPO, PETS, RWM/RWM-U, Online MBRL（真机一阶） | PPO, SAC, TD3 |

---

## 在机器人中的应用场景

### 适合 MBRL 的场景
- **操作任务**：接触动力学复杂，需要精细规划；数据稀少（真实机器人）
- **未知环境适应**：RMA 的 Adaptation Module 本质是隐式的模型识别
- **低频控制**：规划 horizon 不需要太长，模型误差不累积
- **样本稀缺的真实机器人学习**：PETS 类方法

### 不适合 MBRL 的场景
- **高频 locomotion 控制**（200~1000 Hz）：规划开销无法实时
- **高维视觉输入 + 接触丰富**：模型难以精确，误差在 rollout 中爆炸
- **需要极高渐近性能**：模型误差有上界，Model-Free 可以做到更好

### Sutton「一步陷阱」视角（一手批判）

[Richard Sutton](../entities/richard-sutton.md) 在 [*The One-Step Trap*](../../sources/blogs/sutton_one_step_trap.md)（2024）中批评：学 **单步转移模型** 再迭代 rollout 得长期预测，在单步误差非零时 **误差复合** 且随机环境下计算复杂度 **对 horizon 指数级**；**POMDP / 贝叶斯 belief 展开** 亦面临同类指数分支（见 [Bayesian Belief Analysis](../concepts/bayesian-belief-analysis.md)）。他主张用 **options + [GVFs](../concepts/generalized-value-functions.md)** 构建时序抽象模型，而非 naive 物理式一步模拟器。读当代「世界模型 + 想象 rollout」管线时，应区分：**短 horizon MBPO 式混合** vs **长 horizon 单步模型 rollout** 的可行边界。

---

## 核心原理

MBRL 的共同骨架是「真实交互 → 拟合模型 → 在模型里规划或生成虚拟经验 → 更新策略」循环；各算法差别只在 **模型放在哪（像素/潜空间/状态）** 与 **模型输出怎么用（训练数据 / 在线规划 / 价值目标）**。原文级依据（MBPO，arXiv:1906.08253，已通读，见 [归档](../../sources/papers/mbpo_reading_arxiv_1906_08253_reading_mbrl.md)）：

- **回报下界**：η[π] ≥ η̂[π] − C(ε_m, ε_π)，模型泛化误差 ε_m 与策略偏移 ε_π 共同决定"模型里的改进能否在真环境兑现"；完整 rollout 下误差随 1/(1−γ) 二次放大。
- **分支短 rollout**：从真实 replay 状态出发、只在模型里走 k 步（Dyna 是 k=1 特例）。保守常数下理论界会得出"别用模型"，加入经验测得的"数据越多、模型越耐策略偏移"后才得到 k*>0——即 **有限且非零的模型使用** 是合理折中。
- **不确定性处理**：概率网络集成（偶然不确定性）+ bootstrap（认知不确定性），降低策略利用模型漏洞的风险。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant R as replay 批次
  participant A as Agent.train
  participant W as RSSM
  participant P as 策略 head
  participant O as 优化器
  R->>A: 提供观测和动作序列
  A->>W: 编码观测并估计动力学后验
  W->>A: 返回轨迹特征与起始潜状态
  A->>W: imagine 从起始状态滚动
  loop 想象步
    W->>P: 从想象特征采样动作
    P->>W: 返回潜动力学的动作输入
  end
  W->>A: 返回想象特征与动作
  A->>O: 对模型和 imag_loss 相关目标执行梯度更新
```

以官方 DreamerV3 为例。策略学习使用想象轨迹，已发生的环境转移仍从 replay 读取。

> 核对依据（2026-12-07，静态阅读）：[`danijar/dreamerv3@e01491fa`](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c) 的 [`dreamerv3/main.py`](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/main.py)、[`dreamerv3/agent.py`](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/agent.py)。

## 工程实践

- **优先短 rollout 混合真实数据**：MBPO 实验里 k=1 已保留大部分收益；Hopper 最优为 k 由 1 线性增至 15，200 步仍可训练但更差，500 步失效（原文 §6.2）。
- **模型数据换更高更新比**：短 rollout 可大量生成，使每环境步可做 20–40 次策略更新（model-free 通常不稳定）。
- **监控模型与真环境回报相关性**：原文用二者相关性判断是否"模型利用"。
- **按任务选路线**：数据极稀的真机/难仿真平台可参考 PETS、Online MBRL；高维观测用潜空间（Dreamer / TD-MPC2）；高频 locomotion 多仍用 model-free（见上文「不适合 MBRL 的场景」）。
- 推断（非原文）：真机部署需额外评估规划延迟，MBPO 基准是仿真 MuJoCo，未直接验证高频足式/人形。

## 局限

- **模型误差上限渐近性能**：原文指出模型精度是策略质量瓶颈，长 rollout 不确定性快速增长（MBPO Fig.4）。
- **MBPO 结论的适用范围**：实验仅在状态输入的 MuJoCo 标准基准上，且依赖 SAC；视觉输入、接触丰富真机的结论需另行验证（推断）。
- **理论界偏保守**：回报下界需配合经验估计的泛化率才能支持用模型，不能直接给出实用 k（原文 §4.3）。
- **一步模型的长程问题**：见上文 Sutton「一步陷阱」。

## 关联页面

- [ContactForge](../entities/paper-contactforge.md)：在共享的接触动力学模型内优化独立灵巧操作策略。
- [MBPO](./mbpo.md) / [TD3](./td3.md) / [BPTT](../concepts/bptt.md) — senlanke 复习文章点名的独立详情节点

### 先读：定位与选型

- [Reinforcement Learning](./reinforcement-learning.md) — MBRL 是 RL 大类下的子方向，与 Model-Free 并列
- [Model-Based vs Model-Free 对比](../comparisons/model-based-vs-model-free.md) — 两种范式的多维对比与选型建议
- [Optimal Control (OCP)](../concepts/optimal-control.md) — MBRL 的数学基础，动力学模型 + 代价函数
- [RL Runner（训练循环编排）](../concepts/rl-runner.md) — Model-based Runner：真交互训模型 → 想象 rollout → 更新策略

### 模型怎么被用：规划与想象

- [Model Predictive Control (MPC)](./model-predictive-control.md) — 基于模型规划的经典控制方法，MBRL 的"控制论版"
- [Trajectory Optimization](./trajectory-optimization.md) — MBRL 规划阶段常用轨迹优化作为求解器
- [Latent Imagination](../concepts/latent-imagination.md) — Dreamer 系核心机制

### 代表实现与工程参考

- [DreamerV3](../entities/paper-shenlan-wm-13-dreamerv3.md) — 潜空间想象 MBRL 里程碑
- [Open Dreamer](../entities/open-dreamer.md) — Dreamer 4 开源训练/推理/demo
- [TD-MPC2](../entities/paper-td-mpc2.md) — 隐式 latent MPC 对照
- [Robotic World Model（ETH RSL，RWM / RWM-U）](../entities/robotic-world-model-eth-rsl.md) — Isaac Lab 扩展与 Lite 离线管线
- [Online MBRL via Online Optimization](../entities/paper-online-mbrl-robot-control.md) — 真机缓冲学模型 + 真实轨迹一阶策略更新
- [LUCID](../entities/paper-lucid.md) — 人形技能级 macro-dynamics 想象控制
- [Motus2](../entities/paper-motus2.md) — 共享参数 WAM 内嵌 DiffusionNFT MBRL + Best-of-N 灵巧操作
- [PointCast](../entities/paper-pointcast-point-set-world-model.md) — 冻结 **19.8M** 点集 WM + 采样 MPC；rigid/deformable/articulated 四任务（arXiv:2609.28393）
- [WCM](../entities/paper-wcm-world-critic-model.md) — 反例式对照：世界模型只做 **critic 表征的辅助监督**，不参与想象 rollout 或规划
- [MuZero](../entities/paper-muzero-planning-latent-dynamics.md) — 潜空间动力学、奖励与价值联合训练驱动 MCTS 规划，树内无需环境规则模拟

### 长程预测的理论边界

- [Richard Sutton](../entities/richard-sutton.md) — Options/GVF 与一步陷阱一手论述
- [Generalized Value Functions (GVFs)](../concepts/generalized-value-functions.md) — Horde 与 span-independent 长期预测
- [Bayesian Belief Analysis](../concepts/bayesian-belief-analysis.md) — belief 展开与一步陷阱对照

### 下游应用

- [Sim2Real](../concepts/sim2real.md) — MBRL 的样本效率优势直接帮助真实机器人学习
- [Imitation Learning](./imitation-learning.md) — 可以和 IL 结合：用演示数据初始化模型

## 相关研究：仿真先验与真实适配

- [SGFT：仿真价值引导真机微调](../entities/paper-sgft.md)：冻结仿真价值函数作为势函数，缩短在线真实RL的有效搜索视野，以短模型滚动适应低层动力学错设。
- [SimDist：仿真蒸馏世界模型与快速真实适应](../entities/paper-simdist.md)：将仿真专家及混合质量轨迹蒸馏到规划型潜世界模型，在真实数据上冻结表征奖励价值与策略先验，仅微调潜动力学。

## 参考来源

- Hafner et al., *Mastering Diverse Domains through World Models*（DreamerV3, 2023）— [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)；世界模型通用化
- Hafner et al., *Training Agents Inside of Scalable World Models*（Dreamer 4, 2025）— [arXiv:2509.24527](https://arxiv.org/abs/2509.24527)；开源复现 [open-dreamer](../../sources/repos/open-dreamer.md)
- Janner et al., *When to Trust Your Model: Model-Based Policy Optimization*（MBPO, 2019）— [arXiv:1906.08253](https://arxiv.org/abs/1906.08253)；短 rollout 混合训练
- Chua et al., *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models*（PETS, 2018）— [arXiv:1805.12114](https://arxiv.org/abs/1805.12114)；集成模型 + CEM 规划
- Hansen et al., *TD-MPC2: Scalable, Robust World Models for Continuous Control*（2023）— [arXiv:2310.16828](https://arxiv.org/abs/2310.16828)；潜空间规划 + TD 价值
- Sutton, *Dyna, an Integrated Architecture for Learning, Planning, and Reacting*（1991）— [ACM](https://dl.acm.org/doi/10.1145/122344.122377)；MBRL 经典框架
- [The One-Step Trap 原始资料](../../sources/blogs/sutton_one_step_trap.md) — Sutton 对单步模型 rollout 的一手批判；索引见 [incompleteideas.net](../../sources/sites/incompleteideas-net-rich-sutton.md)
- **ingest 档案：** [sources/papers/model_based_rl.md](../../sources/papers/model_based_rl.md) — 上述五条核心论文的摘录归档
- [sources/papers/lucid_arxiv_2608_07746.md](../../sources/papers/lucid_arxiv_2608_07746.md) — LUCID：技能级世界模型想象的人形 loco-manipulation
- [sources/papers/online_mbrl_robot_control_arxiv_2510_18518.md](../../sources/papers/online_mbrl_robot_control_arxiv_2510_18518.md) — 真机在线 MBRL（Jacobian-on-real-trajectory；HEAP / 软臂）
- [sources/papers/wm_robot_survey_arxiv_2605_00080.md](../../sources/papers/wm_robot_survey_arxiv_2605_00080.md) — World Model for Robot Learning 综述（生成式世界模型 + WAM + Model-Based RL 八层栈站位）
- [robotic_world_model（Isaac Lab 扩展）](../../sources/repos/leggedrobotics_robotic_world_model.md) 与 [robotic_world_model_lite](../../sources/repos/leggedrobotics_robotic_world_model_lite.md) — RWM / RWM-U 双仓

## 推荐继续阅读

- [H-JEPA 分层视觉规划世界模型](../entities/paper-h-jepa-visual-planning.md) — 独立潜空间的 action-conditioned JEPA 与由粗到细的视觉规划

- [DreamerV3 论文（arXiv:2301.04104）](https://arxiv.org/abs/2301.04104) — RSSM + 潜空间想象的完整算法与 150+ 任务证据
- [danijar/dreamerv3 官方实现](https://github.com/danijar/dreamerv3) — 想读代码先看这份 JAX 参考
- [TD-MPC2 项目页](https://www.tdmpc2.com) — 潜空间 MPC + TD 价值的交互式结果与 [代码](https://github.com/nicklashansen/tdmpc2)
- [The One-Step Trap（Sutton, 2024）](http://incompleteideas.net/IncIdeas/OneStepTrap.html) — 读完上面任一想象 rollout 管线后必读的反方论证

## 一句话记忆

> Model-Based RL 用"学习的世界模型"代替部分真实交互，通过在想象中规划和练习大幅提升样本效率——代价是模型精度的上限和更高的实现复杂度。


## 世界模型是否值得在线咨询？

[World Model Consultation Study](../entities/paper-world-model-consultation-study.md) 在模拟导航与 Push-T 中直接比较未来状态预测和同候选动作评分：部分导航条件受益，但 Push-T 未显示预测器稳定胜过评分器。它强调把收益、任务条件与推理代价一起评测，结论目前限于模拟。

- [MA-BPTT](../entities/paper-ma-bptt.md)：复制共享可微单体动力学、对团队回报沿时间及智能体交互路径反传，区分模型吞吐与跨智能体梯度贡献；全为仿真评测。
- [YanLing](../entities/paper-yanling.md)：以移动表面局部锚点与接触时间窗协调G1+O6重定向、布局变体与物体反馈；区分参考、独立电机回放、真实任务。
