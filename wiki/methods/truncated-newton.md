---
type: method
tags: [optimization, truncated-newton, newton-cg, numerical-methods, large-scale]
status: complete
updated: 2026-11-22
summary: "截断牛顿法用共轭梯度近似求解 Newton 方程，在 Hessian-vector product 可得时适合大规模稀疏 NLP，是精确牛顿与拟牛顿之间的折中。"
related:
  - ./newtons-method.md
  - ./conjugate-gradient-method.md
  - ./l-bfgs.md
  - ../formalizations/convex-functions.md
  - ../comparisons/second-order-optimizers.md
original: ../../sources/courses/nocedal-wright-truncated-newton-sec71.md
sources:
  - ../../sources/courses/nocedal-wright-truncated-newton-sec71.md
  - ../../sources/repos/scipy-117-newton-cg.md
  - ../../sources/papers/second_order_optimizers.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
---

# Truncated Newton（截断牛顿 / Newton-CG）

**截断牛顿（Truncated Newton）**：每步不求解精确 Newton 方程 $Hp = -g$，而用 [共轭梯度（CG）](./conjugate-gradient-method.md) **迭代近似** 解，达到预设残差阈值即 **early stop**；当 Hessian 稀疏或 **Hessian-vector product** 廉价时，适合大规模无约束 NLP 的 [二阶曲率利用](../formalizations/convex-functions.md)。

## 一句话定义

> 牛顿步太贵就只解个大概——用 CG 迭代凑够好的搜索方向就停。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Truncated Newton | Truncated Newton Method | 不精确牛顿步 |
| Newton-CG | Newton Conjugate Gradient | CG 解 Newton 方程 |
| CG | Conjugate Gradient | 内层线性迭代 |
| HVP | Hessian-Vector Product | $\nabla^2 f \cdot v$，可自动微分 |
| NLP | Nonlinear Programming | 大规模无约束/罚化问题 |

## 为什么重要

当显式构造和分解 Hessian 成为瓶颈、曲率乘积仍可计算时，可以在外层优化中按需购买内层精度，而非把每次线性子问题解到机器精度。

## 主要技术路线

下面分别看外层全局化、内层截断与曲率计算。

## 核心原理

### 1. 内外层结构

```mermaid
flowchart LR
  X["外层迭代点 x_k & 梯度 g_k"] --> CG["内层共轭梯度 CG<br/>通过 AD 的 HVP 近似解 H p = -g_k"]
  CG --> STOP{"残差达标或遇到非正曲率?"}
  STOP -->|"否"| CG
  STOP -->|"是 · early stop 得步向 p_k"| LS["外层线搜索更新 x_{k+1} = x_k + alpha_k p_k"]
  LS --> X
```

**外层**：牛顿迭代 $x_{k+1} = x_k + \alpha_k p_k$

**内层**：用 CG 解 $(\nabla^2 f(x_k)) p = -\nabla f(x_k)$，按残差阈值提前终止；算法 7.1 也会在非正曲率方向截断。首次遇到非正曲率时用负梯度作为下降方向，否则返回已积累的步。CG–Steihaug 则在非正曲率或越界时沿该方向取信赖域边界上的候选步。

### 2. Hessian-vector product

不显式形成 $\nabla^2 f$，可用自动微分的向量积组合或梯度有限差分算 $Hp$。CG 只维护少量长度为 $n$ 的向量；求导或显式 Hessian 若需额外存储，不计入该 $O(n)$ 工作向量成本。

### 3. 与 L-BFGS / 精确牛顿对比

| 方法 | 曲率信息 | 内存 | 适用 |
|------|---------|------|------|
| 精确 Newton | 完整 Hessian | $O(n^2)$ | 低维 |
| Truncated Newton | HVP + CG | $O(n)$ | 大规模稀疏/可微 |
| L-BFGS | 梯度历史 | $O(mn)$ | 高维 TrajOpt 默认 |

取舍取决于曲率乘积、预条件器和线搜索的实际代价；不应仅由问题维数判断谁更快。

## 优势与局限

| 优势 | 局限 |
|------|------|
| 避免显式 Hessian 矩阵 | 内层 CG 需 SPD 或修正 |
| 与自动微分 HVP 契合 | 实现与调参比 L-BFGS 复杂 |
| 正定非退化极小点附近可获快速局部收敛 | 非凸时须处理负曲率；线搜索截断不等于信赖域 |

## 工程实践

停机时同时检查梯度范数和求解器退出状态。书中定理 7.2 讨论在解附近、接受单位步长时的局部速率：强制因子趋零可达超线性；在 Hessian 局部 Lipschitz 且强制因子与梯度范数同阶时可达二次。不是全局保证。

### SciPy 1.17.0 线搜索变体的源码时序

```mermaid
sequenceDiagram
  participant C as 调用方
  participant O as _minimize_newtoncg
  participant H as Hessian 或梯度接口
  participant W as Wolfe 线搜索
  C->>O: 目标与 Jacobian
  loop 外层候选
    O->>H: 当前梯度和所需曲率乘积
    H-->>O: 梯度和 HVP
    O->>O: 内层 CG，检查残差及曲率
    O->>W: 截断方向及当前函数值
    W-->>O: 步长或失败
    O->>O: 更新位移并检查退出状态
  end
  O-->>C: OptimizeResult
```

该版本用内层 L1 残差阈值及外层 L1 位移阈值。显式 Hessian、HVP、梯度差分分支不同；这不是 `trust-ncg` 信赖域接口。

### 在机器人中的典型应用

- **可微仿真 / 可微 TrajOpt** 原型（HVP 可得时）
- **严格凸 QP 子问题** 已用 CG，截断牛顿用于外层非线性
- **研究型大规模 NLP**；工业 motion gen 仍多 [L-BFGS](./l-bfgs.md)

## 关联页面

- [Newton's Method](./newtons-method.md)
- [Conjugate Gradient Method](./conjugate-gradient-method.md)
- [L-BFGS](./l-bfgs.md)
- [BFGS](./bfgs.md)
- [Convex Functions](../formalizations/convex-functions.md)
- [Second-Order Optimizers 对比](../comparisons/second-order-optimizers.md)

## 参考来源

- [Nocedal 与 Wright，§7.1 非精确牛顿法](../../sources/courses/nocedal-wright-truncated-newton-sec71.md)

- [SciPy 1.17.0 源码条目](../../sources/repos/scipy-117-newton-cg.md)

- [Second-Order Optimizers 论文摘录](../../sources/papers/second_order_optimizers.md) — Nash (2000)
- [数值优化基础课程](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 2 章 CG 与牛顿步

## 推荐继续阅读

- [Nash, A Survey of Truncated-Newton Methods (2000)](https://doi.org/10.1016/S0377-0427(00)00426-X)
- Nocedal & Wright, *Numerical Optimization* Ch 7.1–7.2
