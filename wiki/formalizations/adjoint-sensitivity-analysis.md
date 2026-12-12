---
type: formalization
tags: [optimization, sensitivity, trajectory-optimization, automatic-differentiation]
status: complete
updated: 2026-06-23
related:
  - ../methods/trajectory-optimization.md
  - ../methods/lqr-ilqr.md
  - ../concepts/optimal-control.md
original: ../../sources/sites/underactuated-trajopt-adjoint.md
sources:
  - ../../sources/sites/underactuated-trajopt-adjoint.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
summary: "伴随灵敏度分析：高效计算 OCP/TrajOpt 对参数或初值的梯度，是 NLP 求解与系统辨识的核心工具。"
---

# Adjoint Sensitivity Analysis（伴随灵敏度分析）

**伴随灵敏度分析**：通过反向积分伴随方程（adjoint equation），对一个标量目标只需一次前向仿真加一次反向递推，不为每个控制变量重跑。固定每步微分成本时，工作量对离散步数近似线性。

## 一句话定义

> 前向 rollout 存轨迹，反向解伴随 ODE 累积梯度——TrajOpt、NMPC 参数调优和可微仿真都依赖这一套。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OCP | Optimal Control Problem | 伴随方程来自 OCP 的 Lagrangian |
| NLP | Nonlinear Programming | 离散 OCP 即有限维 NLP |
| AD | Automatic Differentiation | 自动微分，与伴随等价或互补 |
| iLQR | iterative Linear Quadratic Regulator | 反向 pass 与伴随结构同构 |
| NMPC | Nonlinear Model Predictive Control | 实时场景需高效梯度 |

## 为什么重要

- **TrajOpt 收敛**：L-BFGS / SQP 需要准确 $\nabla J$。
- **参数辨识**：$\partial J / \partial \theta$ 用于系统 ID、代价权重学习。
- **与 iLQR 的关系**：伴随递推给一阶梯度；iLQR 的反向步还利用局部二次模型得到前馈更新和反馈增益。

## 核心原理：连续时间形式

OCP：$\min \int_0^T L(x,u) dt + \Phi(x(T))$ s.t. $\dot{x}=f(x,u)$。

其中 $J$ 为总代价泛函，$T$ 为有限时域终端时刻，$x$ 为状态、$u$ 为控制。

定义 Hamiltonian $H = L + \lambda^T f$，伴随变量 $\lambda(t)$ 满足：

$$-\dot{\lambda} = \frac{\partial H}{\partial x}, \quad \lambda(T) = \frac{\partial \Phi}{\partial x(T)}$$

梯度：

$$\frac{\partial J}{\partial u} = \frac{\partial H}{\partial u}, \quad \frac{\partial J}{\partial x_0} = \lambda(0)$$

## 离散打靶 / multiple shooting

对离散动力学 $x_{k+1}=f_d(x_k,u_k)$，用列梯度记号可写成

$$
\lambda_N=\nabla\Phi(x_N),\qquad
\lambda_k=\nabla_x\ell_k+(\partial_xf_d)^\top\lambda_{k+1},\qquad
\nabla_{u_k}J=\nabla_u\ell_k+(\partial_uf_d)^\top\lambda_{k+1}.
$$

微分的是 rollout 实际使用的一步映射 $f_d$；不能用连续右端项的 Jacobian 直接代替。多个时间步共用一个参数时，按链式法则累加。多重打靶还将分段初值设为决策变量，用等式约束接续相邻分段。

## 工程实践：函数光滑化

非光滑项（如 $\|x\|_1$、max、碰撞惩罚）常用 Huber、log-barrier、softplus 光滑化后再做伴随，否则次梯度方法或 smoothing 技巧并用。

## 机制/计算流程图

```mermaid
flowchart LR
    A["非光滑项处理: Huber / log-barrier / softplus 光滑化"] --> B["前向 rollout: 积分 dx/dt = f(x, u) 并存轨迹 x(t)"]
    B --> C["终端边界条件: lambda(T) = dPhi/dx(T)"]
    C --> D["反向积分伴随 ODE: -dlambda/dt = dH/dx, H = L + lambda^T f"]
    D --> E["提取梯度: dJ/du = dH/du, dJ/dx0 = lambda(0)"]
    E --> F["NLP 优化 / 参数辨识: L-BFGS / SQP 更新控制或参数"]
```

## 局限与常见误区

- **离散与连续的实现不同**：离散伴随是 rollout 的反向自动微分；连续伴随需要选积分和轨迹插值策略。固定积分器与离散网格，用方向有限差分检查实现。
- **忽略 checkpoint 内存**：长轨迹需存储或重算中间状态。
- **非光滑处直接 AD**：可能得到错误次梯度，需 smoothing。

## 关联页面

- [Trajectory Optimization](../methods/trajectory-optimization.md)
- [LQR / iLQR](../methods/lqr-ilqr.md)
- [Optimal Control](../concepts/optimal-control.md)
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md)

## 推荐继续阅读

- Betts, *Practical Methods for Optimal Control and Estimation Using Nonlinear Programming*
- [Crocoddyl](../entities/crocoddyl.md) — 高效 iLQR / FDDP 实现

## 参考来源

- [MIT Underactuated Robotics：轨迹优化及乘子推导](../../sources/sites/underactuated-trajopt-adjoint.md)

- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 5 章 5.1–5.2 光滑化与伴随
