---
type: method
tags: [optimization, bfgs, quasi-newton, numerical-methods, trajectory-optimization]
status: complete
updated: 2026-11-22
summary: "BFGS 用梯度差分低秩更新近似 Hessian 逆，满足局部曲率与正则条件时可超线性收敛，是中低维 NLP 的经典拟牛顿法。"
related:
  - ./l-bfgs.md
  - ./quasi-newton-bfgs.md
  - ./newtons-method.md
  - ./line-search-steepest-descent.md
  - ../formalizations/convex-functions.md
  - ../comparisons/second-order-optimizers.md
original:
  - ../../sources/courses/numerical-optimization-nocedal-wright-2006.md
  - ../../sources/repos/scipy-117-bfgs-wolfe-line-search.md
sources:
  - ../../sources/papers/second_order_optimizers.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
---

# BFGS（Broyden–Fletcher–Goldfarb–Shanno）

**BFGS**：**拟牛顿法** 中最常用的秩-2 更新，维护近似 Hessian 逆 $H_k \approx (\nabla^2 f)^{-1}$，每步方向 $p_k = -H_k \nabla f_k$ 再 [线搜索](./line-search-steepest-descent.md)；在满足局部正定曲率和光滑性等条件时可 **超线性收敛**，存储 $O(n^2)$。

## 一句话定义

> 不算 Hessian，用「这一步梯度比上一步变了多少」来猜曲率——中等维度 NLP 的拟二阶捷径。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFGS | Broyden–Fletcher–Goldfarb–Shanno | 拟 Hessian 逆的秩-2 更新 |
| QN | Quasi-Newton | 拟牛顿法族 |
| NLP | Nonlinear Programming | 无约束/罚化后 NLP |
| GN | Gauss-Newton | 最小二乘的另一种曲率来源 |
| L-BFGS | Limited-memory BFGS | 高维版，见 [l-bfgs.md](./l-bfgs.md) |

## 为什么重要

轨迹代价能给稳定梯度却无法廉价给精确 Hessian 时，完整 BFGS 能累积缩放信息，作为小到中规模无约束子问题的基线。

## 核心原理

若 $H_k$ 正定且 $y_k^Ts_k>0$，下一步保持正定。对于下降方向和正步长，Wolfe 曲率条件给出 $y_k^Ts_k=\alpha_k(g_{k+1}-g_k)^Tp_k>0$；仅 Armijo 不足。

## 主要技术路线

### 1. BFGS 更新公式

```mermaid
flowchart LR
  G["当前梯度 grad f_k & 近似逆 H_k"] --> D["搜索方向 p_k = -H_k * grad f_k"]
  D --> LS["线搜索求步长 alpha_k -> x_{k+1}"]
  LS --> DIFF["状态差 s_k = x_{k+1} - x_k<br/>梯度差 y_k = grad f_{k+1} - grad f_k"]
  DIFF --> UPD["秩-2 更新 H_{k+1} (满足割线方程)"]
  UPD --> G
```

令 $s_k = x_{k+1}-x_k$，$y_k = \nabla f_{k+1}-\nabla f_k$，$\rho_k = 1/(y_k^T s_k)$：

$$
H_{k+1} = (I - \rho_k s_k y_k^T) H_k (I - \rho_k y_k s_k^T) + \rho_k s_k s_k^T
$$

满足 **割线方程** $H_{k+1} y_k = s_k$。

### 2. 与牛顿法的关系

- 首步常取 $H_0 = I$ 或对角缩放。
- 教材的局部超线性结论依赖局部正定 Hessian、Hessian 正则性及方向/步长等条件，不是任意光滑凸问题或任意初值的速度排序。
- 无需显式 Hessian，但 **$O(n^2)$ 内存** 限制维度。

### 3. 何时选 BFGS vs L-BFGS

| 维度 $n$ | 推荐 |
|---------|------|
| $<$ 几千 | 完整 BFGS 可行 |
| 几千～数万 | [L-BFGS](./l-bfgs.md) |
| GPU 批量 TrajOpt | L-BFGS + 并行 seed |

## 优势与局限

| 优势 | 局限 |
|------|------|
| 适当假设下局部超线性 | $O(n^2)$ 存储，高维不适用 |
| 实现简单、教科书标准 | 非凸仍陷局部极小 |
| 与线搜索成熟配套 | 约束需 SQP/ALM 外壳 |

## 工程实践：在机器人中的典型应用

- **中低维 TrajOpt 原型**、离线规划验证
- **IK 小规模问题**（维度不高时）
- **教学与算法对照**：理解 [L-BFGS](./l-bfgs.md) 的 two-loop 推导

### 源码运行时序（SciPy 1.17.0）

```mermaid
sequenceDiagram
  participant Caller
  participant Solver as _minimize_bfgs
  participant LS as _line_search_wolfe12
  participant F as objective and gradient
  Caller->>Solver: minimize(method=BFGS)
  Solver->>F: 初始目标与梯度
  loop 梯度未达阈值且迭代预算尚存
    Solver->>LS: p 等于负 H 乘梯度
    LS->>F: 尝试 Wolfe-1；失败后 Wolfe-2
    LS-->>Solver: 步长与可复用梯度，或抛出错误
    Solver->>Solver: 更新 x 和梯度；先检查停止条件
    Solver->>Solver: 未停止则用 s 和 y 更新 H
  end
  Solver-->>Caller: OptimizeResult 与停止状态
```

该源码把逆 Hessian 公式写成两次稠密矩阵乘，不能把教材的显式秩更新 $O(n^2)$ 算术成本直接套给这条实现路径。源码遇到 $y^Ts=0$ 用有限替代值，不等于现代阻尼 BFGS；不要把返回对象存在当成收敛。

## 关联页面

- [L-BFGS](./l-bfgs.md)
- [Quasi-Newton BFGS 总览](./quasi-newton-bfgs.md)
- [Newton's Method](./newtons-method.md)
- [Gauss-Newton](./gauss-newton.md)
- [Line Search & Steepest Descent](./line-search-steepest-descent.md)
- [Convex Functions](../formalizations/convex-functions.md)
- [Second-Order Optimizers 对比](../comparisons/second-order-optimizers.md)

## 参考来源

- [一手档案：numerical-optimization-nocedal-wright-2006](../../sources/courses/numerical-optimization-nocedal-wright-2006.md)
- [一手档案：scipy-117-bfgs-wolfe-line-search](../../sources/repos/scipy-117-bfgs-wolfe-line-search.md)

- [Second-Order Optimizers 论文摘录](../../sources/papers/second_order_optimizers.md) — Broyden/Fletcher/Goldfarb/Shanno (1970)
- [数值优化基础课程](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 2 章 2.2

## 推荐继续阅读

- Nocedal & Wright, *Numerical Optimization* Ch 6.1–6.3
- [Broyden (1970)](https://doi.org/10.1090/S0002-9947-1970-0258249-9)
