---
type: method
tags: [control, optimization, motion-planning, trajectory-optimization, mpc, humanoid]
status: complete
updated: 2026-12-14
related:
  - ../entities/paper-kinodynamic-planning-viewpoint.md
  - ./model-predictive-control.md
  - ../concepts/optimal-control.md
  - ../concepts/whole-body-control.md
  - ../formalizations/zmp-lip.md
  - ../comparisons/trajectory-opt-vs-rl.md
  - ../concepts/humanoid-parallel-joint-kinematics.md
  - ../entities/curobo.md
  - ../entities/schedulestream.md
  - ../entities/paper-faro-feasibility-aware-robot-motion-optimization.md
  - ../entities/paper-ahmp.md
  - ../entities/paper-prior-evolution-aerial-grasping.md
  - ../entities/paper-se3-tangent-to.md
  - ../entities/paper-hop-horizon-optimal-trajectory-planning.md
original:
  - ../../sources/papers/trajectory_optimization_kelly_reading_siam_2017_to1.md
sources:
  - ../../sources/papers/optimal_control.md
  - ../../sources/papers/mpc.md
  - ../../sources/papers/faro_arxiv_2607_18362.md
  - ../../sources/papers/ahmp_humanoids_2025.md
  - ../../sources/papers/se3_tangent_to_arxiv_2508_11520.md
summary: "轨迹优化（Trajectory Optimization）通过数值优化方法求解开环最优控制序列，是 MPC 的理论核心和机器狗/人形机器人离线运动规划的主力工具。"
---

# Trajectory Optimization（轨迹优化）

## 一句话定义

**轨迹优化 (Trajectory Optimization, TO)** 是一种基于动力学模型和约束条件，通过数值非线性规划（NLP）技术来自动搜索最优运动序列的计算方法。在足式机器人领域，不论是前空翻、跑酷等高难度极限动作的离线设计，还是在线模型预测控制（MPC）的底层计算核心，轨迹优化都是最不可或缺的工具。

它的核心理念是将“控制问题”转化为“数学优化问题”。只要你能用数学语言定义好机器人的物理模型和任务目标，剩下的就交给强大的数值求解器（Solver）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| OCP | Optimal Control Problem | MPC 每步求解的有限时域最优控制问题 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| IK | Inverse Kinematics | 满足末端/姿态约束求解关节角的运动学逆解 |
| CPU | Central Processing Unit | 中央处理器 |
| TAMP | Task and Motion Planning | 联合符号任务规划与连续运动规划 |
| LQR | Linear Quadratic Regulator | 线性系统二次型代价下的最优反馈控制器 |
| iLQR | iterative Linear Quadratic Regulator | 对非线性系统迭代线性化求解的轨迹优化方法 |
| ZMP | Zero Moment Point | 足式平衡判据，地面反力合力矩为零的点 |
| LIP | Linear Inverted Pendulum | 线性倒立摆，质心动力学的常用简化模型 |

## 为什么重要

- 它是 MPC 每一步在线求解的内核，也是前空翻、跑酷等极限动作离线设计的主力：把运动设计变成"写清模型与目标，交给求解器"（Kelly 2017 §1）。
- 输出是开环的状态 / 控制轨迹，可作 WBC 或 RL 策略的参考与初值；与动态规划给出的闭环策略互补（Kelly §9.2）。

## 核心原理：直接法转写与求解流程

```mermaid
flowchart LR
  O["连续时间 OCP<br/>(动力学 + 路径/接触约束 + 代价)"] --> D{"直接转写方案"}
  D -->|"单/多重打靶"| S["显式积分动力学状态<br/>仅优化控制 u 或分段初态"]
  D -->|"直接配点"| C["同时把节点 x_k, u_k 作变量<br/>加三次插值动力学等式"]
  S & C --> NLP["稀疏 NLP 求解器 (IPOPT / SNOPT)"]
  NLP --> REF["输出最优状态-控制轨迹 -> MPC / WBC / RL 参考"]
```

据 Kelly（2017）教程：直接法先把连续问题**转写**为 NLP，再交给 IPOPT / SNOPT 等求解器；决策变量、目标、动力学约束、路径与边界约束都在离散点上表达。

- **配点格式**：梯形配点（控制线性样条、状态二次样条）精度低但简单；Hermite–Simpson 为中阶，状态是一阶连续的三次样条，是机器人问题的常用折中。
- **与打靶的取舍**：配点法适合动力学与控制需同等精度、控制结构未知的机器人关节力矩问题；单次打靶适合控制简单、路径约束少的问题；多次打靶更稳健。
- **接触**：接触序列已知用多相法；未知用穿越接触（互补约束）法，对应下文接触隐式优化。

## 核心形式化：最优控制问题 (OCP)

轨迹优化的本质是求解一个**最优控制问题 (Optimal Control Problem, OCP)**。给定一个初始状态 $x_0$ 和目标集合 $\mathcal{X}_f$，我们需要找到一条连续的状态轨迹 $x(t)$ 和控制指令序列 $u(t)$，以最小化某种代价函数（如能耗最小、时间最短、轨迹最平滑）：

$$ \min_{x(\cdot), u(\cdot)} \int_{0}^{T} L(x(t), u(t)) dt + \Phi(x(T)) $$
$$ \text{s.t.} \quad \dot{x}(t) = f(x(t), u(t)) \quad \text{(系统动力学约束)} $$
$$ g(x(t), u(t)) \leq 0 \quad \text{(物理限位与摩擦锥等不等式约束)} $$
$$ x(0) = x_0, \quad x(T) \in \mathcal{X}_f $$

## 主要分类

将无限维的连续 OCP 转换为有限维、可供计算机求解的 NLP 问题，通常有三种经典的离散化途径（Transcription Methods）：

### 1. 单重打靶法 (Single Shooting)
这是最直观的思路。优化变量只有**控制输入 $\mathbf{u}$**。状态轨迹 $\mathbf{x}$ 则是通过给定初始状态 $x_0$，使用当前的 $\mathbf{u}$ 在动力学模拟器中前向积分（Forward Rollout）计算得出的。
- **优点**：优化变量极少（仅包含动作），物理上绝对可行。
- **缺点**：高度非线性，极易陷入局部最优；对微小的早期控制误差极其敏感（长时域下呈指数放大，即“蝴蝶效应”）；难以处理中间过程的状态硬约束（比如中途不能碰到墙壁）。

### 2. 多重打靶法 (Multiple Shooting)
将整个时间域切分为 $N$ 个短片段。在每个短片段内单独执行打靶积分，但将每个片段的初始状态 $x_k$ 也作为独立的优化变量。此时必须增加额外的等式约束（Defect Constraints）以确保前一个片段的终点与后一个片段的起点严格缝合：$x_{k+1} = \int f(x_k, u_k) dt$。
- **优点**：大幅缓解了单重打靶的非线性发散问题，容错率高；非常适合高度并行的雅可比矩阵求导。
- **缺点**：变量数量翻倍，NLP 规模变大，依赖高级稀疏求解器（如 IPOPT, SNOPT）。

### 3. 直接配点法 (Direct Collocation)
目前最强大、在复杂多接触机器人研究中最主流的方法（例如 Drake 框架的核心机制）。它不仅把 $u_k$ 当作变量，还把所有离散点上的状态 $x_k$ 都当作**独立**的优化变量。系统动力学方程被隐式地转换为节点之间的代数等式约束（如使用三次埃尔米特插值）。
- **优点**：在处理极多状态约束（如关节限位、摩擦锥限制、防碰撞）时表现极佳；初始猜测（Initial Guess）可以即使在物理上完全不可行，求解器依然能向着可行域收敛。
- **缺点**：这是一个超大规模的 NLP 问题（数万个变量与约束），求解速度通常无法达到毫秒级的闭环要求。

## 进阶：接触隐式优化 (Contact-Implicit Trajectory Optimization)

传统轨迹优化最大的痛点是**混合系统（Hybrid System）问题**：机器人脚步接触地面的瞬间，动力学方程会发生突变。以前的做法是人为预设好哪一步左脚落地、哪一步右脚落地（Mode Sequence）。

2014 年，MIT 提出了**接触隐式优化 (Contact-Implicit Optimization)**，利用互补互斥约束（Complementarity Constraints）将接触力是否产生与足端距离地面的高度绑定在一起（距离 > 0 则力 = 0；力 > 0 则距离 = 0）。这使得优化器能够**从零开始自主发现走路的步态**，而不再需要人类手工编排时序。

## 工程实践

以下据 Kelly（2017）§5、§8：

- **初值**：NLP 只保证局部最优。先用状态空间直线插值；复杂问题先简化（简单目标、少约束、纯运动学），再逐步加回约束并沿用上一解。
- **网格细化**：先粗网格 / 低阶，再加密或升阶；用动力学残差沿各段的积分估计转写误差。
- **一致性**：abs / min / max、变步长积分、迭代求根、查表插值和含接触求解器的时间步进仿真器都会让梯度不连续；改用松弛变量、平滑（需做平滑参数收敛测试）或定步长。
- **调试**：解不唯一时加小的控制正则项；报不可行时逐个移除或加回约束，并换多个初值与转写方式对比结果；避免冗余约束。
- **平滑目标**：平方力矩 / 力目标得到的解较光滑，样条逼近好、也更易被控制器稳定；最小功等目标会产生 bang-bang 解，需网格加密或多相法。

## 轨迹优化的局限与未来

- **模型依赖**：由于 TO 完全是在数学模型上计算，如果真实机器人的电机摩擦、质心分布与模型有偏差（Sim2Real Gap），算出来的轨迹在实机上立刻就会跌倒。若下肢含**并联踝 / 四杆传动**，在 OCP 中忽略 **Actuation Jacobian** 一类映射，会在极限姿态下系统性低估或高估可用力矩包络；见 [人形机器人并联关节解算](../concepts/humanoid-parallel-joint-kinematics.md) 与 arXiv:2503.22459 归纳。
- **在线与离线的结合**：因此，纯开环的 TO 轨迹必须配合底层的全身反馈控制（WBC），或者直接将 TO 本身以高频运行在滚动的时间窗口内（这就是 MPC）。
- **Learning to Optimize**：目前最前沿的趋势是利用深度强化学习（RL）来学习 TO 的价值函数（Value Function）或提供极佳的 Initial Guess，从而打破传统求解器的算力瓶颈。
- **接触显式搜索中的嵌套剪枝**：当离散接触模式序列由树搜索 / LLM / 人类给出时，不必每步都跑全动力学 TO——[FARO](../entities/paper-faro-feasibility-aware-robot-motion-optimization.md) 用 mode/edge IK → KSO → TO 的必要检验层级早停不可行分支（KSO 相对 TO 约两数量级加速，作过滤器时假阴性近零）。
- **接触发现 + 切空间配点**：不手写步态时，[AHMP](../entities/paper-ahmp.md) 用 CEM-MD 外层采样末端组合与相位时长，内层用 [SE(3) 切空间 TO](../entities/paper-se3-tangent-to.md) 在欧式 Ipopt 上评全身可行性（Talos 扶手走廊分钟级、20/20 可行）。同一内层在接触日程给定时，切空间是 G1 后空翻 / Go2 侧空翻相对欧拉与四元数的关键表示。

## 关联页面

- [DrivoR](../entities/paper-drivor.md) — 学习型候选生成与独立评分的规划实例。

- [采样式运动动力学规划观点](../entities/paper-kinodynamic-planning-viewpoint.md)：区分动态可行的局部连接、约束验证与上层采样搜索。
- [cuRobo（NVIDIA GPU 运动生成）](../entities/curobo.md) — 多 seed 并行 TO + GPU 碰撞/IK 的工业级开源栈，与经典 CPU NLP 路线互补对照
- [ScheduleStream（多臂 TAMP 与调度）](../entities/schedulestream.md) — stream 中的 **motion** 段常对接轨迹/几何规划；上层负责 **时间表** 而非单次 TO
- [FARO（可行性感知运动优化）](../entities/paper-faro-feasibility-aware-robot-motion-optimization.md) — 接触模式序列上的嵌套可行性剪枝 + 全动力学 TO
- [AHMP](../entities/paper-ahmp.md) — CEM-MD 接触发现 + SE(3) 切空间全身 TO
- [SE(3) 切空间浮动基 TO](../entities/paper-se3-tangent-to.md) — 欧拉/四元数/切空间对照；Go2 空翻开源
- [HOP：规划时域优化的快速 DDP](../entities/paper-hop-horizon-optimal-trajectory-planning.md) — 把离散规划时域一并纳入轨迹优化；不是只为 fixed-horizon 解一个最优轨迹
- [Model Predictive Control](./model-predictive-control.md)
- [π MPC](./pi-mpc.md) — parallel-in-horizon ADMM NMPC 求解器（MPC-RL 批训练后端）
- [LQR / iLQR 算法详解](./lqr-ilqr.md)
- [Optimal Control (OCP) 概念](../concepts/optimal-control.md)
- [Whole-Body Control (WBC)](../concepts/whole-body-control.md)
- [ZMP + LIP 形式化](../formalizations/zmp-lip.md)
- [对比：轨迹优化 vs RL](../comparisons/trajectory-opt-vs-rl.md)
- [人形机器人并联关节解算](../concepts/humanoid-parallel-joint-kinematics.md) — 闭链传动在 TO/MPC 中的 \(J_A\) 与电机侧约束
- [Quasi-Newton BFGS](./quasi-newton-bfgs.md) — TrajOpt NLP 常用求解内核
- [Adjoint Sensitivity Analysis](../formalizations/adjoint-sensitivity-analysis.md) — 轨迹代价梯度
- [Collision Distance Optimization](../concepts/collision-distance-optimization.md) — 避障约束与 SDF
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md) — 数值优化课程地图
- [CMU Optimal Control 2025 策展](../entities/cmu-optimal-control-curriculum.md) — Lec 11–13 非线性 / DDP / 直接法
- [cuNRTO GPU 鲁棒轨迹优化](../entities/paper-cunrto-gpu-robust-trajectory-optimization.md)
- [IROS 2026 VC 电机模式切换动态甩臂](../entities/paper-iros26-vc-motor-dynamic-arm-swing.md) — 多模式 speed–torque **并集约束** + 执行时电气模式切换


## 继续阅读

- Kelly, M. (2017) *An Introduction to Trajectory Optimization*（SIAM Review）— 本页 `original` 通读的教程，配 Matlab 库 OptimTraj。
- [LQR / iLQR 算法详解](./lqr-ilqr.md) 与 [Model Predictive Control](./model-predictive-control.md) — 向在线求解延伸。

## 参考来源
- [Kelly 教程通读归档](../../sources/papers/trajectory_optimization_kelly_reading_siam_2017_to1.md) — 直接配点转写、初始化、调试
- [lqr_ilqr_primary_refs.md](../../sources/papers/lqr_ilqr_primary_refs.md) — iLQR / DDP 一手论文索引
- Betts, J. T. (2010). *Practical Methods for Optimal Control and Estimation Using Nonlinear Programming*.
- Posa, M., Cantu, C., & Tedrake, R. (2014). *A direct method for trajectory optimization of rigid bodies through contact*.
- [sources/papers/optimal_control.md](../../sources/papers/optimal_control.md)
- [FARO 论文摘录（arXiv:2607.18362）](../../sources/papers/faro_arxiv_2607_18362.md) — 接触显式嵌套可行性剪枝
- [AHMP 论文摘录（Humanoids 2025）](../../sources/papers/ahmp_humanoids_2025.md)
- [SE(3) 切空间 TO 摘录（arXiv:2508.11520）](../../sources/papers/se3_tangent_to_arxiv_2508_11520.md)

## 声明式全身轨迹编译：AnyMotion

- [AnyMotion](../entities/anymotion.md) 用同一编译器把明确声明的接触相、目标和避障条件转成离线优化问题，再将参考交给闭环跟踪器。复用代价不等于移除约束，也不等于一套权重跨本体。
