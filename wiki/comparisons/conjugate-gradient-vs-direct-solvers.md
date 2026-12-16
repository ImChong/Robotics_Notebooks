---
type: comparison
tags: [optimization, conjugate-gradient, numerical-methods, linear-systems, quadratic-programming, comparison]
status: complete
updated: 2026-12-16
related:
  - ../methods/conjugate-gradient-method.md
  - ../methods/truncated-newton.md
  - ../methods/quasi-newton-bfgs.md
  - ../formalizations/quadratic-programming.md
  - ./second-order-optimizers.md
  - ../queries/numerical-optimization-method-selection.md
  - ../entities/numerical-optimization-curriculum.md
original:
  - ../../sources/papers/hestenes-stiefel-linear-conjugate-gradients-1952.md
  - ../../sources/repos/scipy-117-linear-conjugate-gradient.md
sources:
  - ../../sources/papers/hestenes-stiefel-linear-conjugate-gradients-1952.md
  - ../../sources/repos/scipy-117-linear-conjugate-gradient.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
summary: "对比共轭梯度法（CG/PCG/截断 CG）与直接分解（Cholesky/LDLᵀ）在机器人大规模 SPD 线性系统、无约束严格凸 QP 与牛顿子问题中的内存、算子接口、条件数敏感性与选型边界。"
---

# 共轭梯度法 vs 直接分解：SPD 线性系统与大型 QP 子问题选型

**背景**：机器人轨迹优化（[Truncated Newton](../methods/truncated-newton.md)）、点云配准线性化与大型无约束严格凸 [Quadratic Programming](../formalizations/quadratic-programming.md) 子问题，最终常归结为求解对称正定（SPD）线性系统 $Ax=b$。选型核心在于：**显式存矩阵并做一次直接分解**，还是**只提供矩阵–向量乘积 $Av$（matrix-free）并用 [共轭梯度法（CG）](../methods/conjugate-gradient-method.md) 迭代逼近**。

## 一句话定义

> 中小规模或可高效稀疏分解的 SPD 系统优先直接分解（Cholesky / $\text{LDL}^T$）；规模大、显式矩阵难存储或仅能提供算子 $Av$（如 Hessian–向量积）时选用 CG / PCG，且切勿把未约化的不定 KKT 矩阵直接送入标准线性 CG。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CG | Conjugate Gradient | 基于 $A$-共轭方向的线性迭代求解器 |
| PCG | Preconditioned Conjugate Gradient | 引入预条件算子 $B^{-1}$ 改善条件数的 CG |
| SPD | Symmetric Positive Definite | 对称正定矩阵，标准线性 CG 的前提条件 |
| KKT | Karush–Kuhn–Tucker | 含等式/不等式约束的鞍点系统，通常不定 |
| HVP | Hessian–Vector Product | 只算 $Hv$ 而不显式构造海森矩阵的算子接口 |

## 为什么重要

在截断牛顿内层或大规模稀疏最小二乘中，显式构造 $A^{-1}$ 或稠密分解会带来 $O(n^2)$ 存储与高昂分解开销；而直接把标准 CG 套用到病态系统（未做预条件）或不定 KKT 矩阵上，又会导致收敛停滞甚至发散。

## 核心原理（核心维度对比）

| 维度 | **线性 CG / PCG** | **截断 CG（Truncated CG）** | **直接分解（Cholesky / $\text{LDL}^T$）** |
|------|---------------------|------------------------------|------------------------------------------|
| **适用矩阵** | 严格 SPD（$A = A^T \succ 0$） | 牛顿子问题（需配合信赖域等处理负曲率） | SPD（Cholesky）或对称不定（$\text{LDL}^T$） |
| **算子要求** | 仅需矩阵–向量积 $Av$（支持 `LinearOperator`） | 仅需 HVP；按内层残差阈值 early stop | 需显式矩阵（稠密或稀疏矩阵格式） |
| **工作存储** | $O(n)$ 工作向量（不含 $A$ 与预条件器本身） | $O(n)$ 工作向量 | 稠密 $O(n^2)$；稀疏取决于 fill-in |
| **精度与退出** | 精确算术至多 $n$ 步；浮点下需核查真残差 $b-Ax$ | 仅求近似牛顿步，兼顾外层下降与开销 | 在数值稳定前提下一次分解给出机器精度解 |
| **病态敏感度** | 依赖条件数 $\kappa(A)$；需合适预条件器 $M \approx B^{-1}$ | 依赖 $\kappa$ 与信赖域/曲率截断策略 | 对中等条件数稳健；近奇异需正则化 |

## 选型决策树（Mermaid）

```mermaid
flowchart TD
  Q1{"线性系统 A 是否对称正定 (SPD)？"}
  Q1 -->|"否（如含等式约束的不定 KKT）"| KKT["不可直接用标准线性 CG<br/>先约化为 SPD 或改用 LDLᵀ / MINRES"]
  Q1 -->|"是"| Q2{"能否显式存储 A 且稀疏分解 fill-in 可控？"}
  Q2 -->|"是（中小规模 / 强稀疏带状）"| CHOL["直接分解（Cholesky）<br/>一次分解稳健、复用右侧向量快"]
  Q2 -->|"否（大规模 / 仅能算 Av 或 HVP）"| Q3{"是否作为外层牛顿法内层近似步？"}
  Q3 -->|"是"| TCG["截断 CG（Truncated Newton）<br/>按残差阈值 early stop；负曲率交信赖域"]
  Q3 -->|"否"| PCG["线性 CG / PCG<br/>如 SciPy cg(..., M=B⁻¹) + 退出后核查真残差"]
```

## 工程实践与局限

1. **SciPy `M` 参数语义**：`scipy.sparse.linalg.cg` 的 `M` 传入的是**逆预条件作用 $B^{-1}$**（`M.matvec(r)`），而非原矩阵 $B$；对比有无预条件时应在相同系统、初值和停止容差下同时记录迭代数、实测时延与相对真残差 $\|b-Ax\|/\|b\|$。
2. **显式正规方程陷阱**：求解带正则的线性最小二乘时，显式构造 $J^T J$ 会平方条件数；优先以矩阵算子形式评估 $J^T(Jv)$ 或核对正则化后的实际条件数。
3. **递推残差漂移**：有限精度下递推残差 $r_k$ 可能偏离真残差 $b-Ax_k$，尤其在迭代预算受限时，退出后必须独立重算 $b-Ax$ 并检查退出码。
4. **物理约束边界**：线性子问题达到求解容差，只说明当前线性方程残差达标，不代表外层非线性规划或控制回路中的物理约束已满足。

## 关联页面

- [Conjugate Gradient Method（共轭梯度法）](../methods/conjugate-gradient-method.md) — 线性 CG / PCG 迭代公式、SciPy 时序与适用边界。
- [Truncated Newton（截断牛顿）](../methods/truncated-newton.md) — 在外层牛顿步中用早期停止 CG 近似求解 $Hp=-g$。
- [Quasi-Newton BFGS](../methods/quasi-newton-bfgs.md) — 当不愿构造 Hessian–向量积时，以梯度差分维持拟牛顿逆近似。
- [Quadratic Programming（二次规划）](../formalizations/quadratic-programming.md) — 机器人控制中常见带约束 QP 与无约束 SPD 子问题的结构差异。
- [Second-Order Optimizers：选型对比](./second-order-optimizers.md) — 二阶与拟牛顿优化器全景谱系。
- [Numerical Optimization Method Selection](../queries/numerical-optimization-method-selection.md) — 机器人数值优化方法总选型。
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md) — 数值优化课程与基础模块索引。

## 参考来源

- [Hestenes 与 Stiefel（1952）：原文核对](../../sources/papers/hestenes-stiefel-linear-conjugate-gradients-1952.md) — 标准线性 CG 迭代定义与 $n$ 步有限终止性质。
- [SciPy 1.17.0：`scipy.sparse.linalg.cg` API 与源码](../../sources/repos/scipy-117-linear-conjugate-gradient.md) — `M` 逆预条件接口、`LinearOperator` 与回调时序。
- [数值优化基础（机器人课程讲义）](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 2 章 2.3 共轭梯度与机器人优化基础。

## 推荐继续阅读

- [Conjugate Gradient Method](../methods/conjugate-gradient-method.md)
- [Second-Order Optimizers](./second-order-optimizers.md)
- [Numerical Optimization Method Selection](../queries/numerical-optimization-method-selection.md)
