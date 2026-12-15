---
type: query
tags: [optimization, trajectory-optimization, optimal-control, constrained-optimization, method-selection]
status: complete
updated: 2026-12-15
related:
  - ../methods/particle-swarm-optimization.md
  - ../methods/cma-es.md
  - ../methods/genetic-algorithm.md
  - ../methods/genetic-programming.md
  - ../methods/lqr-ilqr.md
  - ../methods/time-optimal-path-parameterization.md
  - ../methods/quasi-newton-bfgs.md
  - ../methods/l-bfgs.md
  - ../comparisons/second-order-optimizers.md
  - ../methods/penalty-barrier-augmented-lagrangian.md
  - ../methods/convex-relaxation-robotics.md
  - ../methods/successive-convexification.md
  - ../methods/lossless-convexification.md
  - ./optimization-software-selection.md
sources:
  - ../../sources/papers/pso_foundations_1995_2012.md
  - ../../sources/papers/genetic_algorithms_foundations.md
  - ../../sources/papers/genetic_programming_foundations.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
  - ../../sources/papers/malyuta_2021_convex_trajectory_generation_tutorial.md
summary: "机器人数值优化方法选型：按问题结构（含时序动力学 / 一般 NLP / 约束处理 / 非凸几何）在 LQR·iLQR、拟牛顿 BFGS、罚/障碍/增广拉格朗日、凸松弛四类算法间分层组合。"
original:
  - ../../sources/courses/mit_underactuated_robotics.md
  - ../../sources/courses/numerical-optimization-nocedal-wright-2006.md
  - ../../sources/courses/boyd-vandenberghe-descent-and-barrier.md
  - ../../sources/papers/topp_ra_arxiv_1707_07239.md
  - ../../sources/papers/graesdal_tight_convex_relaxations_arxiv_2402_10312.md
  - ../../sources/papers/blackmore_2010_minimum_landing_error_pdg.md
  - ../../sources/papers/szmuk_2018_scvx_6dof_free_final_time.md
  - ../../sources/papers/kennedy-eberhart-pso-icnn-1995.md
  - ../../sources/papers/cma_es_tutorial_arxiv_1604_00772.md
  - ../../sources/papers/genetic_algorithms_foundations.md
  - ../../sources/papers/genetic_programming_foundations.md
---

# Numerical Optimization Method Selection（机器人数值优化方法选型）

> **Query 产物**：本页由以下问题触发：「机器人里那么多数值优化方法——LQR/iLQR、拟牛顿、罚函数/增广拉格朗日、凸松弛——到底该按什么标准选、又怎么组合？」
> 综合来源：[LQR/iLQR](../methods/lqr-ilqr.md)、[拟牛顿 BFGS](../methods/quasi-newton-bfgs.md)、[罚/障碍/增广拉格朗日](../methods/penalty-barrier-augmented-lagrangian.md)、[凸松弛](../methods/convex-relaxation-robotics.md)。与 [优化软件选型](./optimization-software-selection.md) 互补（本页选**算法**，那页选**实现/求解器**）。

## 一句话结论

**这四类不是互斥选项，而是叠在一起的四层**：先看问题有没有「沿时间的动力学」——有就用 [LQR/iLQR](../methods/lqr-ilqr.md) 这类**结构利用型**求解器；没有结构、就是一般无约束/弱约束 NLP，用 [L-BFGS](../methods/l-bfgs.md)（或 [BFGS](../methods/bfgs.md)）当默认下降引擎；**约束怎么进目标**由 [罚/障碍/增广拉格朗日](../methods/penalty-barrier-augmented-lagrangian.md) 决定（包在前两者外面）；最小二乘子问题优先 [Gauss-Newton](../methods/gauss-newton.md) / [LM](../methods/levenberg-marquardt.md)；而当问题**本质非凸且要全局保证或好初值**时，先用 [凸松弛](../methods/convex-relaxation-robotics.md) 求下界/近似解再收紧。完整二阶族谱见 [Second-Order Optimizers 对比](../comparisons/second-order-optimizers.md)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OCP | Optimal Control Problem | 含动力学约束的轨迹优化 |
| NLP | Nonlinear Programming | 一般非线性规划 |
| DDP | Differential Dynamic Programming | iLQR 的二阶/带约束推广 |
| L-BFGS | Limited-memory BFGS | 高维 TrajOpt 默认下降 |
| ALM | Augmented Lagrangian Method | 增广拉格朗日（PHR） |
| IPM | Interior-Point Method | 内点/障碍法 |
| SDP | Semidefinite Program | 凸松弛常用形式 |
| GNC | Graduated Non-Convexity | 凸松弛中逐步收紧非凸 |
| SOCP | Second-Order Cone Program | 二阶锥规划，LCvx / SCvx 的凸子问题类型 |
| LCvx | Lossless Convexification | 无损凸化：松弛后最优解不变，一次 SOCP 求解 |
| SCvx | Successive Convexification | 序列凸化：反复线性化成凸子问题迭代求解 |

## 选型决策树

```
问题有沿时间的动力学约束（OCP / TrajOpt）？
├─ 是
│   ├─ 系统近线性、二次代价 → LQR（按时域做 Riccati 递推）
│   ├─ 非线性动力学、要轨迹 → iLQR / DDP（Crocoddyl）
│   ├─ 约束是锥/非凸几何（推力上下界、指向角），想让每步都是凸问题
│   │     ├─ 能证明松弛无损（如 3-DoF 推力下界）→ LCvx：一次 SOCP，全局最优
│   │     └─ 不能无损凸化（6-DoF 姿态、自由终端时间）→ SCvx：线性化 → SOCP 迭代
│   └─ 有硬路径约束（接触力、关节限位）
│         → iLQR/DDP 配合增广拉格朗日 / 障碍法，并检查最终约束残差
└─ 否（一般 NLP，无显式时序结构）
    ├─ 无约束 / 罚到无约束、维度高 → 拟牛顿 L-BFGS（cuRobo 默认）
    ├─ 有等式/不等式约束
    │     ├─ 想要内点 → 障碍法 / IPM
    │     └─ 想避免每步解硬 KKT → 增广拉格朗日（PHR 乘子更新）
    └─ 本质非凸（旋转、对应关系、组合）且要全局性 / 好初值
          → 凸松弛（SDP/SOCP）求下界，再 GNC / 局部细化收紧
```

## 四类方法对照

| 方法族 | 解决的核心问题 | 典型机器人场景 | 何时**不**用 |
|--------|---------------|---------------|-------------|
| [LQR / iLQR / DDP](../methods/lqr-ilqr.md) | 利用时序+动力学结构的 OCP | 足式 MPC、全身 TrajOpt（Crocoddyl） | 问题无动力学/时序结构时是杀鸡用牛刀 |
| [拟牛顿 BFGS / L-BFGS](../methods/quasi-newton-bfgs.md) | 一般高维 NLP 的快速下降 | GPU 运动生成（cuRobo）、打靶后 NLP | 强非凸需全局性时易陷局部极小 |
| [罚 / 障碍 / 增广拉格朗日](../methods/penalty-barrier-augmented-lagrangian.md) | 把约束「推进」目标的序列无约束化 | NMPC 约束处理、锥规划、接触约束 | 约束本就凸且求解器原生支持时多此一举 |
| [凸松弛](../methods/convex-relaxation-robotics.md) | 非凸问题的可解近似 / 全局下界 | 位姿估计、点云配准、抓取规划 | 实时回路里 SDP 太慢，仅作离线/初值 |

## 分层组合的常见配方

- **足式 MPC**：凸 MPC（QP）或 iLQR/DDP 为内核，硬约束由原生 QP 约束或 [增广拉格朗日](../methods/penalty-barrier-augmented-lagrangian.md) 外层处理。采用实时迭代时还要记录求解超时和可行性。
- **机械臂运动生成**：[凸松弛](../methods/convex-relaxation-robotics.md) 或采样给初值 → [L-BFGS](../methods/quasi-newton-bfgs.md) 在 GPU 上批量细化（cuRobo 范式）。
- **位姿/配准类感知**：[凸松弛](../methods/convex-relaxation-robotics.md) 求全局下界 → GNC 抗外点 → 局部 [拟牛顿](../methods/quasi-newton-bfgs.md) 精修。
- **离线全身 TrajOpt**：[iLQR/DDP](../methods/lqr-ilqr.md) 主循环 + 障碍/AL 处理接触与限位。
- **固定几何路径的时间标定**：几何路径 $q(s)$ 已定时，可用 [TOPP（时间最优路径参数化）](../methods/time-optimal-path-parameterization.md) 沿路径求满足速度/加速度约束的时间最优速度剖面（常转为 LP 或对称 SOCP 子问题，区别于路径与时间联合求解的全轨迹优化）。
- **火箭动力下降制导**：3-DoF 且推力下界可无损松弛时用 [LCvx](../methods/lossless-convexification.md) 一次 SOCP 求全局最优；6-DoF 用 [SCvx](../methods/successive-convexification.md)，每轮在上一条轨迹附近线性化成 SOCP，靠虚拟控制防人为不可行、信赖域限步长——只保证收敛到驻点，对缩放、初值与罚权敏感（见 [Malyuta 等教程](../../sources/papers/malyuta_2021_convex_trajectory_generation_tutorial.md)）。

## 补充：没有可靠梯度时的黑箱分支

上述四层主要利用目标、梯度或动力学结构；若只能调用仿真器获得分数，可将 [PSO（粒子群优化）](../methods/particle-swarm-optimization.md) 与 [CMA-ES](../methods/cma-es.md) 作为离线黑箱基线。PSO 维护粒子历史最好记忆，CMA-ES 维护高斯搜索分布；两者不替代硬约束处理，也不提供任意目标的全局最优保证。比较时统一评价预算、随机条件与可行性规则，而不是只比较迭代次数。

若决策变量是离散 / 组合编码（落脚序列、步态相位排列、机构拓扑选项），优先把 [遗传算法（GA）](../methods/genetic-algorithm.md) 作为外层搜索：编码决定合法性，适应度需同时记录稳定、力矩与能耗约束；连续且变量相关时再与 CMA-ES 对比。若要搜索的是**程序或表达式结构**本身（符号回归出的控制律、反应式规则），用 [遗传编程（GP）](../methods/genetic-programming.md)，并以独立验证场景防止表达式膨胀与过拟合。两者同样是离线、低频的外层搜索，不替代上面四层的结构利用型求解器或高频闭环控制。

| 黑箱分支 | 搜索对象 | 何时优先 |
|----------|----------|----------|
| [PSO](../methods/particle-swarm-optimization.md) | 连续向量（粒子 + 历史最好） | 低维连续参数的简单基线 |
| [CMA-ES](../methods/cma-es.md) | 连续向量上的高斯分布（协方差 + 步长） | 连续、变量强相关的控制器 / 轨迹参数 |
| [GA](../methods/genetic-algorithm.md) | 显式编码的参数、排列或组合解 | 离散 / 组合结构或自定义表示 |
| [GP](../methods/genetic-programming.md) | 可执行程序树 / 表达式 | 需要发现公式、规则或控制律结构 |

## 常见误区

- **把四类当成「四选一」**：它们在不同层（重构 / 约束处理 / 下降 / 结构利用），实际是叠加的。
- **对有动力学结构的 OCP 用通用 NLP**：丢掉 Riccati 的稀疏结构，慢且数值差——优先 [iLQR/DDP](../methods/lqr-ilqr.md)。
- **纯外点罚函数硬调权重**：病态且难收敛，改用 [增广拉格朗日](../methods/penalty-barrier-augmented-lagrangian.md) 的乘子更新。
- **把凸松弛当最终解**：松弛通常给的是下界/近似，需 GNC 或局部细化恢复非凸可行解。

## 流程与架构图

```mermaid
flowchart TD
    Start["机器人数值优化问题"] --> Grad{"有可靠梯度或解析结构?"}
    Grad -->|"否 (黑箱仿真打分)"| BB{"决策变量类型"}
    BB -->|"低维连续向量"| PSO["PSO (粒子 + 历史最优)"]
    BB -->|"连续且变量强相关"| CMA["CMA-ES (高斯协方差分布)"]
    BB -->|"离散 / 组合编码"| GA["GA (显式编码演化)"]
    BB -->|"程序树 / 表达式"| GP["GP (符号控制律搜索)"]

    Grad -->|"是"| OCP{"有沿时间的动力学约束 (OCP)?"}
    OCP -->|"是"| OCPType{"动力学与约束结构"}
    OCPType -->|"近线性 + 二次代价"| LQR["LQR (一步 Riccati 解析反馈)"]
    OCPType -->|"非线性动力学要轨迹"| ILQR["iLQR / DDP (可外套 ALM/障碍法处理硬约束)"]
    OCPType -->|"非凸几何 / 锥约束要凸子问题"| CVX{"松弛是否无损?"}
    CVX -->|"是 (如 3-DoF 推力下界)"| LCVX["LCvx (一次 SOCP 全局最优)"]
    CVX -->|"否 (如 6-DoF 姿态)"| SCVX["SCvx (线性化 -> SOCP 迭代)"]
    OCPType -->|"固定几何路径时间标定"| TOPP["TOPP (沿路径 LP/SOCP 速度剖面)"]

    OCP -->|"否 (一般 NLP)"| NLPType{"约束与凸性特征"}
    NLPType -->|"无约束 / 高维 TrajOpt"| LBFGS["拟牛顿 L-BFGS / BFGS (最小二乘用 GN/LM)"]
    NLPType -->|"等式/不等式约束"| Con{"约束处理方式"}
    Con -->|"需要内点可行"| IPM["障碍法 / IPM"]
    Con -->|"避免每步解硬 KKT"| ALM["增广拉格朗日 ALM (PHR 乘子更新)"]
    NLPType -->|"本质非凸需全局下界"| Relax["凸松弛 (SDP/SOCP) -> GNC / 局部细化"]
```

## 验收要看的量

- 最小二乘先检查残差和雅可比。Nocedal 与 Wright §10.3 区分线搜索 GN 和信赖域 LM；病态诊断先核对残差尺度与秩。
- 经过凸松弛、罚项或阶段化近似的候选，应回到原变量与原约束报告最大违反量，并区分可行解、下界和近似目标值。
- 比较黑箱外层搜索时统一有效仿真预算、初值分布和随机种子。Hansen 的 CMA-ES 教程与 Kennedy–Eberhart 的原始 PSO 用于核对两类算法的更新对象。

## 关联页面

- [LQR / iLQR](../methods/lqr-ilqr.md) — 结构利用型最优控制内核（Riccati / DDP）
- [TOPP（时间最优路径参数化）](../methods/time-optimal-path-parameterization.md) — 固定几何路径的 LP/SOCP 时间标定（课程 4.3）
- [拟牛顿 BFGS / L-BFGS](../methods/quasi-newton-bfgs.md) — 高维 NLP 默认下降引擎
- [罚 / 障碍 / 增广拉格朗日](../methods/penalty-barrier-augmented-lagrangian.md) — 约束处理与序列无约束化
- [凸松弛](../methods/convex-relaxation-robotics.md) — 非凸问题的可解近似与全局下界
- [序列凸化（SCvx）](../methods/successive-convexification.md) — 非凸 OCP 的「线性化 → SOCP」迭代解法
- [无损凸化（LCvx）](../methods/lossless-convexification.md) — 可证无损的一次性凸松弛
- [优化软件选型](./optimization-software-selection.md) — 选定算法后选求解器/框架
- [MPC 求解器选型](./mpc-solver-selection.md) — 凸 MPC / WBC 的 QP 求解器专项
- [遗传算法（GA）](../methods/genetic-algorithm.md) — 离散 / 组合编码的黑箱外层搜索
- [遗传编程（GP）](../methods/genetic-programming.md) — 演化程序 / 表达式结构的黑箱搜索

## 参考来源

- [The CMA Evolution Strategy: A Tutorial（arXiv:1604.00772）](../../sources/papers/cma_es_tutorial_arxiv_1604_00772.md)

- [Particle Swarm Optimization — ICNN 1995](../../sources/papers/kennedy-eberhart-pso-icnn-1995.md)

- [Successive Convexification for 6-DoF Mars Rocket Powered Landing with Free-Final-Time](../../sources/papers/szmuk_2018_scvx_6dof_free_final_time.md)

- [Minimum-Landing-Error Powered-Descent Guidance for Mars Landing Using Convex Optimization](../../sources/papers/blackmore_2010_minimum_landing_error_pdg.md)

- [一手资料归档](../../sources/papers/graesdal_tight_convex_relaxations_arxiv_2402_10312.md)

- [一手资料归档](../../sources/papers/topp_ra_arxiv_1707_07239.md)

- [Convex Optimization — descent directions and logarithmic barrier](../../sources/courses/boyd-vandenberghe-descent-and-barrier.md)

- [Numerical Optimization (2nd ed.) — secant updates, step length and constraint penalties](../../sources/courses/numerical-optimization-nocedal-wright-2006.md)

- [MIT Underactuated Robotics（Russ Tedrake）](../../sources/courses/mit_underactuated_robotics.md)

- [PSO 原始研究与标准报告](../../sources/papers/pso_foundations_1995_2012.md) — 黑箱粒子群分支与稳定 / 全局最优的区别
- [遗传算法基础来源](../../sources/papers/genetic_algorithms_foundations.md) — GA 编码、选择、交叉与变异的黑箱外层搜索
- [遗传编程基础来源](../../sources/papers/genetic_programming_foundations.md) — GP 程序树搜索与表达式膨胀风险
- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 数值优化基础课程（约束化、拟牛顿、最优控制、凸松弛各章）
- [Malyuta 等, Convex Optimization for Trajectory Generation](../../sources/papers/malyuta_2021_convex_trajectory_generation_tutorial.md) — LCvx / SCvx / GuSTO 序列凸规划教程
- Crocoddyl / cuRobo 官方文档（iLQR/DDP 与 GPU L-BFGS 工程实现）
