---
type: concept
tags: [optimization, constrained-optimization, mpc, wbc, numerical-methods]
status: complete
updated: 2026-12-12
summary: "约束优化在可行域内最小化目标。机器人常将离散动力学写成等式、将关节和输入限幅写成不等式；目标与约束结构共同决定求解器。"
original: ../../sources/courses/boyd-vandenberghe-convex-optimization-standard-form.md
sources:
  - ../../sources/courses/boyd-vandenberghe-convex-optimization-standard-form.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
related:
  - ../formalizations/kkt-conditions.md
  - ../formalizations/quadratic-programming.md
  - ../methods/penalty-barrier-augmented-lagrangian.md
  - ../methods/nonlinear-model-predictive-control.md
---

# Constrained Optimization（约束优化）

**约束优化**：在等式 $h(x)=0$ 与不等式 $g(x)\le 0$ 下最小化目标 $f(x)$；机器人 OCP、WBC、NMPC 的本质都是约束优化——动力学是等式，摩擦/碰撞/输入饱和是不等式。

## 一句话定义

> 机器人「能做什么」由约束定义；「做得多好」由目标定义——控制就是解这个约束优化问题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OCP | Optimal Control Problem | 动力学等式 + 状态/输入约束 |
| QP | Quadratic Programming | 线性约束 + 凸二次目标 |
| NLP | Nonlinear Programming | 一般非线性约束优化 |
| LP | Linear Programming | 线性目标与约束 |
| NMPC | Nonlinear Model Predictive Control | 滚动时域 NLP |

## 为什么重要

- 把模型可行性与性能分开：关节限位、接触约束和动力学先定义候选，跟踪误差或能耗只在候选之间排优先级。
- 建模结构决定求解器：有非线性等式的通用问题，不能仅凭二次目标就用凸 QP 解释求解保证。

## 核心机制

先取各函数的共同定义域，再检查等式与不等式。不可行、目标向下无界、有限下确界未达到，是三个不同状态。标准可微凸最小化要求目标和不等式左侧函数凸、等式仿射，不能只凭可行域看起来是凸的就归类。局部最优点如果存在，就是全局最优点；这不保证资源有限时总能找到最优点。

## 工程实践

- 把等式最大残差、不等式最大超限和求解退出状态分开记录；超时返回的迭代点须重新过可行性检查。
- 例如 WBC 可把关节力矩上下界设为硬约束，把末端跟踪误差设为软代价。若动力学与限位在当前状态不相容，增加跟踪权重无法恢复可行性。

## 形式分类与建模选型

| 类型 | 结构 | 典型算法 | 机器人例子 |
|------|------|---------|-----------|
| LP | 线性目标 + 线性约束 | 单纯形 / 内点 | 低维几何、资源分配 |
| QP | 凸二次 + 线性约束 | OSQP / active-set | WBC、凸 MPC |
| SOCP | 锥约束 | 锥内点 / ALM | 摩擦锥、TOPP |
| NLP | 非线性约束 | SQP / 非线性内点法 | 全身 TrajOpt、NMPC |
| MINLP | 含整数 | 分支定界 | 接触模式离散（混合） |

表中列的是建模类型而不是通用复杂度保证。任务多、维度高或约束接近退化时应单独测最坏或高分位求解时延。

## 三种处理约束的思路

1. **直接法**：SQP 或非线性内点法；SQP 子问题是否凸取决于所用 Hessian 近似，不由名称保证（见 [KKT](../formalizations/kkt-conditions.md)）
2. **序列无约束化**：罚函数、障碍法（见 [Penalty / Barrier / ALM](../methods/penalty-barrier-augmented-lagrangian.md)）
3. **松弛 / 投影**：凸松弛（见 [Convex Relaxation](../methods/convex-relaxation-robotics.md)）、CBF 安全滤波

## 机器人应用索引

- 控制分配 → [Control Allocation](./control-allocation.md)
- 碰撞距离 → [Collision Distance Optimization](./collision-distance-optimization.md)
- NMPC → [Nonlinear MPC](../methods/nonlinear-model-predictive-control.md)

## 机制与关系图

```mermaid
flowchart TD
    Prob["机器人优化建模: min f(x), s.t. 动力学等式 h(x)=0, 摩擦/碰撞/饱和 g(x)<=0"] --> Type["按数学结构分类"]
    Type --> T1["LP / QP (线性/二次凸, 如 WBC 与凸 MPC)"]
    Type --> T2["SOCP (锥约束, 如摩擦锥与 TOPP)"]
    Type --> T3["NLP / MINLP (非线性/混合整数, 如 NMPC 与接触切换)"]
    T1 --> Sol["约束处理思路"]
    T2 --> Sol
    T3 --> Sol
    Sol --> M1["直接法: SQP / 内点法"]
    Sol --> M2["序列无约束化: 罚函数 / 障碍法 / ALM"]
    Sol --> M3["松弛与投影: 凸松弛 / CBF 安全滤波"]
```

## 常见误区与局限

- **约束越多越好**：过紧导致 infeasible，WBC 常见。
- **忽略可行性**：NMPC 需预先验证退化路径；旧解不能默认仍满足当前硬约束。
- **LP/QP/NLP 混用术语**：结构决定算法，先分类再选型。

## 关联页面

- [Google OR-Tools](../entities/project-ortools.md)：面向离散任务调度、容量与时间窗约束的组合优化套件；与连续轨迹优化的层级不同。

- [Optimal Control](../concepts/optimal-control.md)
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md)
- [MPC Solver Selection](../queries/mpc-solver-selection.md)

## 参考来源

- [作者原书 §4.1.1、§4.2.1–4.2.2 核对记录](../../sources/courses/boyd-vandenberghe-convex-optimization-standard-form.md)

- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 3 章约束优化

## 推荐继续阅读

- [Constrained Optimization 课程地图](../entities/numerical-optimization-curriculum.md)
- Boyd, *Convex Optimization*
