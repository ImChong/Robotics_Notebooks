---
type: method
tags: [optimization, numerical-methods, unconstrained-optimization, line-search]
status: complete
updated: 2026-06-23
related:
  - ./newtons-method.md
  - ./gauss-newton.md
  - ../comparisons/second-order-optimizers.md
  - ../formalizations/convex-functions.md
original:
  - ../../sources/courses/boyd-vandenberghe-descent-and-barrier.md
  - ../../sources/courses/numerical-optimization-nocedal-wright-2006.md
  - ../../sources/repos/scipy-117-bfgs-wolfe-line-search.md
sources:
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
summary: "线搜索最速下降与阻尼牛顿法：非凸无约束 NLP 的基础迭代，也是 iLQR forward pass 线搜索的同族工具。"
---

# Line Search & Steepest Descent（线搜索与最速下降）

**线搜索最速下降**：沿负梯度方向 $-\nabla f(x)$ 搜索步长 $\alpha$ 使目标下降；Armijo 给充分下降，Wolfe 还要求曲率。修正阻尼牛顿法使用二阶方向，局部二次率需额外条件。

## 一句话定义

> 每步先定方向 $p$，再在一维上找合适步长 $\alpha$ 使 $f(x+\alpha p)$ 足够下降——TrajOpt 里最常见的「下降 + 线搜索」骨架。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| NLP | Nonlinear Programming | 非线性规划，TrajOpt 离散后即 NLP |
| GD | Gradient Descent | 梯度下降，最速下降特例 |
| GN | Gauss-Newton | 最小二乘的 Hessian 近似，类阻尼牛顿 |
| iLQR | iterative Linear Quadratic Regulator | forward pass 常用线搜索确定步长 |
| LM | Levenberg-Marquardt | Hessian 加阻尼 $\lambda I$ 保证下降 |

## 为什么重要

搜索方向正确并不等于整步可接受；变量缩放、模型误差和定义域都会影响一次前进的距离。

## 核心原理

```mermaid
flowchart LR
  X["当前点 x_k & 梯度 g_k"] --> P{"选择下降方向 p_k"}
  P -->|"一阶最速下降"| GD["p_k = -g_k"]
  P -->|"二阶修正阻尼牛顿"| NT["解 (H + lambda I) p_k = -g_k"]
  GD & NT --> LS["1D 线搜索求步长 alpha_k<br/>(满足 Armijo / Wolfe 条件)"]
  LS --> U["更新 x_{k+1} = x_k + alpha_k p_k"]
  U --> X
```

### 最速下降

1. 计算 $g = \nabla f(x)$
2. 方向 $p = -g$
3. 线搜索求 $\alpha$ 满足 Armijo：$f(x+\alpha p) \le f(x) + c_1 \alpha g^T p$
4. 更新 $x \leftarrow x + \alpha p$

负梯度是欧氏范数下的最速方向；以正定矩阵 $P$ 定义二次范数时，非归一化方向为 $-P^{-1}g$。弱 Wolfe 的曲率条件是 $\phi'(\alpha)\ge c_2\phi'(0)$，强 Wolfe 改为 $|\phi'(\alpha)|\le c_2|\phi'(0)|$，其中 $\phi(t)=f(x+tp)$ 且 $0<c_1<c_2<1$。Armijo 回溯不自动满足曲率；若候选点超出目标定义域，先缩步回到域内。病态二次目标的欧氏负梯度可能反复横摆。

### 修正阻尼牛顿法（课程 1.5）

1. 解 $(H + \lambda I) p = -g$（$H=\nabla^2 f$ 或 GN 近似）
2. 若 $p$ 非下降方向，增大 $\lambda$（[Levenberg-Marquardt](./levenberg-marquardt.md)）
3. 线搜索确定 $\alpha$，更新 $x$

详见 [Newton's Method](./newtons-method.md)。

## 工程实践：机器人中的用法

- **iLQR / DDP forward pass**：应用 $k_k, K_k$ 时需线搜索避免 overshoot
- **小规模 TrajOpt 原型**：Python 手写验证代价 landscape
- **非凸 IK**：梯度 + 线搜索作 baseline，再换 BFGS

## 优势与局限

| 优势 | 局限 |
|------|------|
| 给定梯度后生成负梯度方向为 $O(n)$，求梯度的成本由模型决定 | 最速下降收敛慢 |
| 接受的充分下降步降低目标，搜索仍可能超预算失败 | 牛顿法需 Hessian，非凸时可能不定 |
| 与拟牛顿易组合 | 高维直接 Hessian 不可行 |

## 主要分类

| 类型 | 代表 | 适用场景 |
|------|------|---------|
| 一阶 | 最速下降 + Armijo | 原型、高维 cheap 梯度 |
| 二阶 | 阻尼牛顿 / Gauss-Newton | 中小规模、良好初值 |
| 混合 | LM 正则化 Hessian | 非凸最小二乘、IK |

### 源码运行时序（SciPy 1.17.0 强 Wolfe）

```mermaid
sequenceDiagram
  participant C as 调用方
  participant W as line_search_wolfe2
  participant S as scalar_search_wolfe2
  participant Z as zoom
  C->>W: 给 x、下降方向、目标和梯度
  W->>S: 建立 phi 和方向导数两个包装
  S->>S: 评估试探点，并按下降与导数符号决定括区
  opt 需要缩小已括区间
    S->>Z: 缩区寻找同时满足两条条件的步长
    Z-->>S: 候选步或失败
  end
  S-->>W: 步长和方向导数结果
  W-->>C: 步长、评估次数与目标等；可返回失败
```

这是带括区与缩区的强 Wolfe 路径，不是教材的简单回溯，也不验证任意约束或替控制循环认证截止时间。

## 关联页面

- [Newton's Method](./newtons-method.md) · [Levenberg-Marquardt](./levenberg-marquardt.md)
- [Second-Order Optimizers 对比](../comparisons/second-order-optimizers.md)
- [Convex Functions](../formalizations/convex-functions.md) — 凸情形下降方向保证
- [Quasi-Newton BFGS](./quasi-newton-bfgs.md) — 替代精确 Hessian
- [LQR / iLQR](./lqr-ilqr.md) — 结构化牛顿方向
- [Trajectory Optimization](./trajectory-optimization.md)

## 推荐继续阅读

- Nocedal & Wright, *Numerical Optimization* Ch 2–3
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md) — 1.6 实践作业

## 参考来源

- [一手档案：boyd-vandenberghe-descent-and-barrier](../../sources/courses/boyd-vandenberghe-descent-and-barrier.md)
- [一手档案：numerical-optimization-nocedal-wright-2006](../../sources/courses/numerical-optimization-nocedal-wright-2006.md)
- [一手档案：scipy-117-bfgs-wolfe-line-search](../../sources/repos/scipy-117-bfgs-wolfe-line-search.md)

- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 1 章 1.4–1.6
