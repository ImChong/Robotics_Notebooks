---
type: method
tags: [rl, imitation-learning, gan, motion-prior, humanoid]
status: complete
updated: 2026-12-08
related:
  - ../entities/paper-fmp-humanoid.md
  - ../overview/jason-peng-flexible-motion-skill-learning.md
  - ../entities/mimickit.md
  - ../entities/protomotions.md
  - ../entities/paper-amp-survey-08-more.md
  - ../entities/paper-tramp-vision-assisted-bipedal-locomotion.md
  - ../entities/paper-adp.md
  - ../entities/paper-pac-man-perceptive-cbf-rl.md
  - ./imitation-learning.md
  - ./inverse-reinforcement-learning.md
  - ./beyondmimic.md
  - ./hil-hybrid-imitation-learning.md
  - ../entities/paper-hil-hybrid-imitation-learning.md
  - ../tasks/humanoid-soccer.md
original:
  - ../../sources/papers/amp_reading_arxiv_2104_02180_r7.md
sources:
  - ../../sources/papers/amp.md
  - ../../sources/papers/unified_walk_run_recovery_sdamp_arxiv_2605_18611.md
  - ../../sources/papers/more_mixture_residual_experts_arxiv_2506_08840.md
  - ../../sources/papers/adp_arxiv_2607_03454.md
  - ../../sources/papers/pac_man_perceptive_cbf_rl_arxiv_2607_28623.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
  - ../../sources/blogs/wechat_human_five_jason_peng_flexible_motion_skills.md
  - ../../sources/papers/motion_control_projects.md
summary: "AMP (Adversarial Motion Prior) 通过判别器奖励引导机器人学习自然、平滑的动作风格，而 HumanX 进一步将接触图引入 AMP 框架以解决复杂的交互任务。"
---

# AMP & HumanX: 判别器驱动的风格学习

在机器人动作模仿中，单纯的轨迹跟踪奖励（如关节角度 MSE）往往会导致机器人出现高频抖动、抽搐或不自然的步态。**AMP** 引入了生成对抗的思想来提升运动质量，而 **HumanX** 将其扩展到了包含接触关系的物体交互场景。

## 一句话定义

AMP 把「像不像参考动作」交给一个在**状态转移 (s, s')** 上训练的判别器，其输出作为任务无关的风格奖励，与简单任务奖励线性相加后用 PPO 训练策略；HumanX 在此基础上再加接触图监督。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP | Adversarial Motion Prior | 判别器约束状态转移接近专家分布 |
| GAN | Generative Adversarial Network | AMP 对抗训练的范式来源 |
| RL | Reinforcement Learning | 任务 reward 与风格 reward 联合优化 |
| ADD | Adversarial Differential Discriminator | 差分判别、减碎片 reward 的演进 |
| HOI | Human–Object Interaction | HumanX 扩展的接触图交互场景 |

## 为什么重要

- 跟踪式模仿需要手工位姿误差度量，并需规划器或相位变量为每个时刻选参考片段；AMP 只学「风格」，不必逐帧跟踪（Peng et al., SIGGRAPH 2021）。
- 任务奖励（what）可以很简单，风格（how）来自动捕数据，换数据集即换风格；这是后续人形 AMP 系方法（SD-AMP、ADP、TRAMP 等）的共同出发点。

## 核心原理

```mermaid
flowchart LR
  R["MoCap 参考状态转移 (s, s')"] --> D["最小二乘判别器 D<br/>(真样本 +1 / 策略 -1 + 梯度惩罚)"]
  G["策略 rollout 转移 (s, s')"] --> D
  D -->|"风格奖励 r^S = max(0, 1 - 0.25*(D-1)^2)"| ADD["总奖励 r = w^G r^G + w^S r^S"]
  TG["任务目标奖励 r^G"] --> ADD
  ADD --> PPO["PPO + GAE 更新策略"]
  PPO --> G
```

- **奖励分解**：\(r = w^G r^G + w^S r^S\)，原文各任务取 \(w^G=w^S=0.5\)。
- **判别器训练**：状态转移 \((s,s')\) 输入（动捕无动作），最小二乘损失，真样本回归 +1、策略样本回归 −1；风格奖励 \(r^S=\max(0,\,1-0.25(D-1)^2)\)，有界于 [0,1]。
- **稳定化**：仅对真实样本特征施加梯度惩罚（\(w_{gp}=10\)，消融中最关键）、判别器观测含速度特征、回放缓冲区防止对最新数据过拟合。
- **训练闭环**：PPO + GAE 更新策略，判别器与策略联合训练；沿用参考状态初始化与早停。

## 工程实践

- 判别器观测只取与任务无关的特征（根速度、关节局部旋转与速度、末端位置，局部坐标系），同一先验可复用于不同任务。
- 原文设定：策略 30 Hz、PD 目标动作，每策略约 1–3 亿样本；上述数值是论文的仿真角色设定，迁移到真机人形时的权重与终止条件需自行调（推断）。
- 去掉速度特征时，滚翻类技能会退化为「趴着不动」；缺梯度惩罚则训练波动大——排查风格奖励失效时优先检查这两项。

## 局限

- 易模式坍塌：数据集很大时可能只模仿其中一部分行为。
- 先验每个策略从头训练，跨任务迁移未解决；先验数据由特定任务策略产生，可能带入任务依赖。
- 对高难单 clip 技能（如前空翻）可能陷入局部最优（向前蹭步），且跟踪法的偏离早停不适用；单 clip 精度总体弱于带相位的跟踪法。
- 实验以时间组合为主，同时多技能的空间组合仅初步验证，手抬高等情形仍有不自然动作。

## AMP: 对抗性动作先验

**AMP (Adversarial Motion Prior)** 的核心在于不显式定义“什么是好动作”，而是让神经网络去“悟”。

### 1. 核心架构
- **判别器 (Discriminator)**：输入一段运动片段（当前状态与历史状态），尝试区分它是来自“参考动作数据集”还是“仿真中策略生成的动作”。
- **策略 (Policy)**：作为生成器，除了最大化任务奖励外，还要最大化判别器的误判率（即让判别器认为自己生成的动作是真实的）。

### 2. 优势
- **自然度**：判别器能捕捉到人类动作中微妙的时序特征和协调性。
- **无需繁琐调参**：减少了对关节速度惩罚、平滑惩罚等启发式奖励的依赖。
- **任务 + 风格分解**：[Peng 归纳](../../sources/blogs/wechat_human_five_jason_peng_flexible_motion_skills.md) 将 **task objective**（走到目标、击打等）与 **style objective**（判别器约束自然行为）并列，使策略在无「走向并击打」等组合示例时仍能组合已有行为——详见 [灵活运动技能学习技术地图](../overview/jason-peng-flexible-motion-skill-learning.md)。

### 3. 选择性 AMP (Selective AMP)
在多步态学习 (Multi-Gait Learning) 中，AMP 的作用并非总是正面的。研究表明：
- **周期性、稳定性要求的步态**（如 walking, goose-stepping, stair climbing）：应用 AMP 可加速收敛，抑制不规律动作，提升动作质量。
- **高动态步态**（如 running, jumping）：故意省略 AMP。因为在高度动态的过程中，AMP 的正则化会过度约束运动，反而阻碍动作的学习。
这种**选择性应用 AMP** 的策略，可以在统一的 RL 框架下实现多样化步态的控制。

### 4. 场景条件 AMP：[HIL](./hil-hybrid-imitation-learning.md)

[HIL](./hil-hybrid-imitation-learning.md)（[TOG 2026](../entities/paper-hil-hybrid-imitation-learning.md)，arXiv:2505.12619）将 AMP style reward 与 **motion tracking** 并行训练，并把 **场景点云** 送入判别器，使风格奖励同时约束「像参考」与「适配当前障碍」。这是 AMP 在人–场景跑酷动画中的代表性扩展；后人形 [MTRG](./mtrg-reference-goal-driven-rl.md) 则完全去掉对抗分支，改用参考塑形 + goal 泛化。

### 5. 状态相关 AMP（SD-AMP，arXiv:2605.18611）

当**同一策略**需同时覆盖 **locomotion + fall recovery** 时，单一全局 AMP 先验易把行走统计与起身动力学混在一个判别器里。SD-AMP 在**训练期**用投影重力门控 $|g_z+1|>0.6$（约 37° 倾角）路由到 **recovery 判别器**，否则路由到 **速度条件 locomotion 判别器**（$\hat{v}_t$ 在 walk/run 参考间混合）；部署仍为单 ONNX、无运行时模式变量。详见 [SD-AMP 统一走跑起身实体页](../entities/paper-unified-walk-run-recovery-sdamp.md)。

### 6. 对抗动力学先验（ADP，arXiv:2607.03454）

若目标是 **推扰恢复** 而非风格自然度，[ADP](../entities/paper-adp.md) 把判别目标从关节级运动学特征换成 **SRBD-TO 导出的动力学时间窗**（CoM、质心动量、接触力/状态）。同源 TO 参考下，相对 AMP 报告更高 \(J_{80}\) 与更短恢复时间；**不**显式跟踪姿态。与 SD-AMP 的「regime 门控」正交，关注的是 **先验表示层**。

### 7. 地形相关 AMP（TRAMP，IEEE RA-L 2026）

[TRAMP](../entities/paper-tramp-vision-assisted-bipedal-locomotion.md) 在**单阶段视觉辅助人形 RL** 中，用**平地 + 楼梯**两类 locomotion 示范构造 **terrain-related adversarial motion prior**，与 **MoE actor**、层次动力学/地形潜特征联合训练。相对 [MoRE](../entities/paper-amp-survey-08-more.md) 的多判别器 + 两阶段深度栈，TRAMP 更强调**轻量单阶段**与**双地形示范**；相对 [T-GMP](../entities/paper-motion-cerebellum-t-gmp.md) 的 CVAE 生成流形，仍停留在判别式 AMP 家族。判别器是否显式条件于地形嵌入需读 RA-L 正文。

## HumanX: 扩展到物体交互与接触图

**HumanX** 是对 AMP 范式的重大增强，它认为“姿态像”是不够的，“接触像”才关键。

### 1. 接触图 (Contact Graph)
HumanX 引入了接触图的概念：
- 这是一个二进制向量，标记身体各部位（左右手、左右脚、头、躯干）是否与环境或物体接触。
- **接触模仿奖励**：计算仿真接触状态与参考数据中接触状态的一致性。

### 2. 多教师蒸馏 (Multi-teacher Distillation)
HumanX 证明了学生策略可以仅仅通过**本体感知历史**（Joint angles, velocities, IMU）来隐式估计外力：
- 训练多个专注于不同技能的特权教师（使用外力、物体位姿等特权信息）。
- 学生策略通过 RL + 行为克隆 (BC) 联合训练，在没有外力传感器的情况下学会应对推力和负载。

## 主要技术路线

| 模块 | 实现方案 | 目的 |
|------|---------|------|
| **风格判别** | AMP Discriminator | 学习参考动作的自然风格，减少抖动 |
| **接触监督** | 接触图 (Contact Graph) | 确保交互任务中肢体与物体的物理一致性 |
| **技能习得** | 特权教师蒸馏 | 将外部感知能力转化为纯本体感知策略 |

## 典型奖励设计：HumanX 接触奖励

$$
r_c = \exp\left(-\sum_j \lambda_j |c_j^{sim} - c_j^{ref}|\right)
$$
其中 $c_j$ 是第 $j$ 个身体部位的接触状态（0 或 1）。该项强制机器人在特定的动作阶段（如搬箱子的抓取瞬间）保持与专家一致的物理接触。

## 参考来源

- [FMP](../entities/paper-fmp-humanoid.md)：冻结流匹配模型，把策略运动投影成显式跟踪参考，可与 AMP 的判别器奖励对照。

- [sources/papers/motion_control_projects.md](../../sources/papers/motion_control_projects.md) — 飞书公开文档《开源运动控制项目》总结。
- [wechat_human_five_jason_peng_flexible_motion_skills.md](../../sources/blogs/wechat_human_five_jason_peng_flexible_motion_skills.md) — Peng 对对抗 IL 任务/风格分解与组合泛化的讲者归纳
- Peng et al., *AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control*.
- [HumanX 项目主页](https://github.com/wyhuai/human-x)
- [sources/repos/amp_mjlab.md](../../sources/repos/amp_mjlab.md) — AMP 在 Unitree G1 + mjlab 上的统一 locomotion+recovery 实现。
- [Multi-Gait Learning for Humanoid Robots Using Reinforcement Learning with Selective Adversarial Motion Priority](../../sources/papers/multi-gait-learning.md) — 提出了 Selective AMP 以应对多步态学习中的正则化权衡。
- [Unified Walking, Running, and Recovery…（arXiv:2605.18611）](../../sources/papers/unified_walk_run_recovery_sdamp_arxiv_2605_18611.md) — SD-AMP：双判别器 + 重力门控，G1 真机统一走跑起身。
- [SPRINT（arXiv:2605.28549）](../../sources/papers/sprint_arxiv_2605_28549.md) — 高动态冲刺场景下以频谱先验替代对抗先验的对照路线。
- [ADP（arXiv:2607.03454）](../../sources/papers/adp_arxiv_2607_03454.md) — 动力学特征对抗先验，抗扰 locomotion 相对 AMP 的对照。
- [CMP（arXiv:2608.03234）](../../sources/papers/cmp_arxiv_2608_03234.md) — 上下文相关度软重权 AMP/SMP 参考监督。

## 关联页面

- [LuBan 四足多步态](../entities/paper-luban-quadruped.md)：PPO 初始化后再展开带高度调节的风格回报。
- [InstinctMJ SuperMimic](../entities/instinctmj-supermimic.md) 与 [SuperMimic AMP](../entities/supermimic-amp-jonnyding.md)：区分参考跟踪、目标跑酷和速度／起身任务。
- [TrackerLab SuperMimic](../entities/trackerlab-supermimic.md)：区分 PhysX 参考跟踪流程与较新的命令 AMP 支线。


- [PDM](../entities/paper-pdm-legged-robots.md)：用并行生成的策略轨迹补充早期判别器的专家样本，并区分跟踪任务与无参考运动。

- [Query：人形运动跟踪方法选型](../queries/humanoid-motion-tracking-method-selection.md)
- [CMP 上下文感知运动先验](../entities/paper-cmp.md)、[SD-AMP 统一走跑起身](../entities/paper-unified-walk-run-recovery-sdamp.md)、[ADP 对抗动力学先验](../entities/paper-adp.md)、[MoRE 复杂地形多步态 AMP](../entities/paper-amp-survey-08-more.md)、[TRAMP 地形相关 AMP + 单阶段深度](../entities/paper-tramp-vision-assisted-bipedal-locomotion.md)、[SPRINT 竞技冲刺频谱先验](../entities/paper-sprint-humanoid-athletic-sprints.md)、[Heracles 扩散中间件](../entities/paper-heracles-humanoid-diffusion.md)
- [AMP / ADD / SMP 运动先验变体对比](../comparisons/amp-add-smp-motion-prior-variants.md)
- [protomotions](../entities/protomotions.md) — 提供大规模并行训练支持。
- [Imitation Learning](./imitation-learning.md)
- [Inverse Reinforcement Learning](./inverse-reinforcement-learning.md) — AMP 的对抗奖励来自 GAIL 占用匹配，不是 AIRL 式可迁移任务 $r$
- [Behavior Cloning](../formalizations/behavior-cloning-loss.md) — HumanX 学生策略训练中使用了 BC 损失。
- [BeyondMimic](./beyondmimic.md) — 同样是动作模仿，但 BeyondMimic 侧重于精确建模，AMP 侧重于风格判别。
- [AMP_mjlab](../entities/amp-mjlab.md) — AMP 在 Unitree G1 + mjlab 上的工程实现，统一 locomotion+recovery。
- [PAC-MAN](../entities/paper-pac-man-perceptive-cbf-rl.md) — AMP 正则躲避反射 + 训练期 CBF；官方仓适配 AMP_mjlab / mjlab。
- [ParkourFormer](../entities/paper-parkourformer.md) — 把预测的未来两步 AMP 状态拼进判别序列，再条件化当前动作。
- [FMP（Flow-Matched Motion Priors）](../entities/paper-fmp-motion-priors.md) — 在线 OT+flow matching 标量运动先验奖励；G1 上对照 AMP 与 barycentric OT（arXiv:2609.15631）

## 进阶：MimicKit 与 ADD

在 **[mimickit](../entities/mimickit.md)** 框架中，AMP 得到了进一步的扩展和优化：
- **[add](add.md) (Adversarial Differential Discriminator)**：通过引入差分判别器，解决了 AMP 在某些场景下的滑步和运动伪影问题。
- **[smp](smp.md) (Score-Matching Motion Priors)**：使用生成式梯度场代替传统的判别器奖励，提供了更稳定的训练信号。

## 继续阅读

- 原文通读归档：[amp_reading_arxiv_2104_02180_r7.md](../../sources/papers/amp_reading_arxiv_2104_02180_r7.md)（arXiv:2104.02180）
- 变体对比：[AMP / ADD / SMP 运动先验变体对比](../comparisons/amp-add-smp-motion-prior-variants.md)
