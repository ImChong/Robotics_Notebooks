---
type: formalization
tags: [optimization, constrained-optimization, kkt, numerical-methods]
status: complete
updated: 2026-12-12
related:
  - ./convex-functions.md
  - ./quadratic-programming.md
  - ../concepts/constrained-optimization.md
  - ../methods/penalty-barrier-augmented-lagrangian.md
sources:
  - ../../sources/courses/boyd-vandenberghe-convex-optimization-kkt.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
summary: "KKT 条件：约束优化问题的一阶最优性条件，是理解 QP 对偶、NMPC 拉格朗日乘子与 WBC 约束活跃集的基础。"
original: ../../sources/courses/boyd-vandenberghe-convex-optimization-kkt.md
---

# KKT Conditions（KKT 条件）

**KKT（Karush–Kuhn–Tucker）条件**：带不等式与等式约束的优化问题的一阶条件（一般问题的必要性需要约束正则性等保证；可微凸问题中 KKT 成立即证最优），将「找最优解」转化为「解代数方程组 + 互补松弛」。

## 一句话定义

> 在约束优化最优点，梯度可被约束梯度的线性组合「平衡」，且每个不等式约束的乘子和剩余裕量不能同时非零——这就是 KKT。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| KKT | Karush–Kuhn–Tucker | 约束优化一阶最优性条件 |
| QP | Quadratic Programming | KKT 退化为线性方程组 + 互补条件 |
| ALM | Augmented Lagrangian Method | 以乘子和惩罚项共同推进约束收敛 |
| NMPC | Nonlinear Model Predictive Control | 每步 NLP 的 KKT 点即候选最优 |
| LICQ | Linear Independence Constraint Qualification | 约束梯度线性无关的正则性条件 |

## 为什么重要

- **QP 求解器内核**：OSQP、qpOASES 的 active-set / ADMM 都在追踪 KKT 结构。
- **WBC 无解诊断**：infeasible 时检查哪些等式/不等式冲突。
- **NMPC / TrajOpt**：内点法、SQP、增广拉格朗日都在迭代逼近 KKT 点。

## 标准形式与 KKT

$$\min_x f(x) \quad \text{s.t.} \quad g_i(x) \le 0,\ h_j(x) = 0$$

引入 Lagrangian：

$$\mathcal{L}(x,\lambda,\nu) = f(x) + \sum_i \lambda_i g_i(x) + \sum_j \nu_j h_j(x)$$

其中 $x$ 是决策量，$f$ 是目标，$g_i$、$h_j$ 分别是不等式与等式残差，$\lambda_i$、$\nu_j$ 是对应乘子。**KKT 条件**包含四组：

1. **平稳性**：$\nabla_x \mathcal{L} = 0$
2. **原始可行**：$g_i(x)\le 0,\ h_j(x)=0$
3. **对偶可行**：$\lambda_i \ge 0$
4. **互补松弛**：$\lambda_i g_i(x) = 0$

若两个点同时满足以上条件，且目标与不等式约束凸、等式约束仿射，则原始点与对偶点都是最优解。Slater 条件保证可微凸问题在最优处有这样的乘子；它不是已找到 KKT 点后再额外检查的充分性前提。

## QP 特例

凸 QP：

$$\min_x \frac12 x^T P x + q^T x \quad \text{s.t.} \ Ax \le b,\ Cx = d$$

其中 $P$ 为 Hessian（半正定时问题凸），$q$ 为线性项系数，$x$ 为决策变量。

KKT 为线性系统 + 互补条件；active-set 方法对候选活跃约束索引集 解 KKT 线性方程。

## 机器人实例

| 问题 | KKT 含义 |
|------|---------|
| WBC QP | 力矩在最优时平衡任务梯度与约束法向 |
| 控制分配 | 等式 $B\tau=w$ 的 $\nu$；框约束 $\tau_{\min}\le\tau\le\tau_{\max}$ 的 $\lambda$ |
| NMPC | 动力学等式约束的协态变量（见 [Adjoint](../formalizations/adjoint-sensitivity-analysis.md)） |

## 机制/计算流程图

```mermaid
flowchart TD
    A["约束优化问题: min f(x) s.t. g_i(x) <= 0, h_j(x) = 0"] --> B["构造 Lagrangian: L(x, lambda, nu) = f(x) + sum lambda_i g_i + sum nu_j h_j"]
    B --> C["四组 KKT 一阶条件: 平稳性 / 原始可行 / 对偶可行 / 互补松弛 lambda_i g_i(x) = 0"]
    C --> D{"问题结构分类"}
    D -->|"凸 QP (P >= 0)"| E1["退化为线性系统 + 互补条件 -> Active-set / ADMM (OSQP, qpOASES) 求解"]
    D -->|"一般 NLP / NMPC"| E2["内点法 / SQP / 增广拉格朗日 (ALM) 迭代逼近 KKT 点"]
```

## 工程实践

- 看求解状态之外，分别量原始残差、平稳性残差、负乘子违约与互补积。力矩、轨迹和动力学残差有不同单位，应当先归一化再比较阈值。
- 用一维例子验口径：最小化 `x²` 且 `x≤0`，解是 `x=0` 且乘子为零。这说明一个碰到界的约束不必有正乘子。检查活跃集时同时查看裕量与乘子，不要只用乘子阈值当真值。

## 常见误区与局限

- **KKT 点不一定是全局最优**（非凸 NLP）。
- **互补松弛不等于约束 inactive**：等式约束无互补项。
- 一般非凸问题即便在局部极小点，也要检查 LICQ 等条件才能用一阶必要性；满足 KKT 也可能是鞍点。

## 核心机制

KKT 条件：约束优化问题的一阶最优性条件，是理解 QP 对偶、NMPC 拉格朗日乘子与 WBC 约束活跃集的基础。

## 关联页面

- [Constrained Optimization](../concepts/constrained-optimization.md)
- [Quadratic Programming](./quadratic-programming.md)
- [Penalty / Barrier / Augmented Lagrangian](../methods/penalty-barrier-augmented-lagrangian.md)
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md)

## 推荐继续阅读

- Nocedal & Wright, *Numerical Optimization* Ch 12
- [WBC Implementation Guide](../queries/wbc-implementation-guide.md) — QP 无解时的工程处理

## 参考来源

- [Boyd 与 Vandenberghe 教材 §§5.5.2–5.5.3](../../sources/courses/boyd-vandenberghe-convex-optimization-kkt.md)

- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 3 章 3.5 KKT 与 PHR 增广拉格朗日
