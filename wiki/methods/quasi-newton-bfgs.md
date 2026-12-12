---
type: method
tags: [optimization, quasi-newton, bfgs, trajectory-optimization, numerical-methods]
status: complete
updated: 2026-11-22
related:
  - ./bfgs.md
  - ./l-bfgs.md
  - ./line-search-steepest-descent.md
  - ./conjugate-gradient-method.md
  - ./newtons-method.md
  - ../entities/curobo.md
  - ./trajectory-optimization.md
  - ../comparisons/second-order-optimizers.md
original:
  - ../../sources/courses/numerical-optimization-nocedal-wright-2006.md
sources:
  - ../../sources/papers/second_order_optimizers.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
summary: "拟牛顿 BFGS / L-BFGS 总览：分别见独立节点 bfgs.md 与 l-bfgs.md；可用 cuRobo 的 L-BFGS 路径理解 GPU 并行选型。"
---

# Quasi-Newton BFGS / L-BFGS（拟牛顿法总览）

**拟牛顿法**：不显式形成 Hessian，用梯度差分维护近似矩阵。本页为 **总览入口**；各算法细节见独立节点 **[BFGS](./bfgs.md)** 与 **[L-BFGS](./l-bfgs.md)**。

## 一句话定义

> 用「上一步梯度变化」估计曲率，再按问题规模选择完整矩阵或有限记忆。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFGS | Broyden–Fletcher–Goldfarb–Shanno | 拟 Hessian 逆的秩-2 更新 |
| L-BFGS | Limited-memory BFGS | 只存 $m$ 对 $(s,y)$ 向量 |
| NLP | Nonlinear Programming | TrajOpt 打靶后的标准形式 |
| GN | Gauss-Newton | 最小二乘 TrajOpt 的曲率来源 |
| SQP | Sequential Quadratic Programming | 每步解 QP，与 BFGS 可组合 |

## 为什么重要

方向计算、曲率来源、内存预算是三项独立选择。拟牛顿用连续梯度差，Gauss–Newton 用残差 Jacobian；两者都避免求完整二阶导，却不共享相同假设。

## 核心机制（更新公式详见独立节点）

```mermaid
flowchart LR
  G["前后步位置差 s_k 与梯度差 y_k"] --> M{"存储与规模选择"}
  M -->|"中低维 NLP · 存完整矩阵"| BF["BFGS: 秩-2 维护近似逆 H_k · O(n^2)"]
  M -->|"高维 TrajOpt (如 cuRobo)"| LBF["L-BFGS: 保留最近 m 对 · Two-Loop O(mn)"]
  BF & LBF --> LS["检查充分下降与曲率，再接受步长"]
```

- **[BFGS](./bfgs.md)**：满内存秩-2 更新，$O(n^2)$ 存储，中低维 NLP。
- **[L-BFGS](./l-bfgs.md)**：two-loop recursion，$O(mn)$ 内存，高维候选方案；内存优势不保证更少迭代。

令 $s_k = x_{k+1}-x_k$，$y_k = \nabla f_{k+1}-\nabla f_k$，BFGS 更新公式见 [bfgs.md](./bfgs.md)。

## 工程实践：机器人中的典型应用

以相同初值、代价和停止条件记录目标评估次数、约束残差和峰值内存。完整 BFGS 保存一张稠密矩阵；L-BFGS 维护最近的曲率对，用逆序/正序的两次递推作用到当前梯度，不显式构造逆。L-BFGS-B 另处理盒约束，不能只因名字相近就等同。实现路径分别见独立节点，本页不重复另一份求解器时序。

| 场景 | 用法 |
|------|------|
| [cuRobo](../entities/curobo.md) | 并行 L-BFGS + 线搜索，GPU 批量 TrajOpt |
| 运动规划 NLP | 关节路径 + 时间参数联合优化 |
| 离线全身 TrajOpt | 数千维决策变量 |
| IK / retargeting | 非凸最小二乘 |

## 优势与局限

| 优势 | 局限 |
|------|------|
| 完整 BFGS 可有条件地局部超线性 | 非凸时仍陷局部极小 |
| L-BFGS 可扩展至高维 | 需良好初值与代价 scaling |
| 与并行 seed 天然兼容 | 约束问题需 SQP / ALM 外壳 |

## 主要分类

| 类型 | 内存 | 适用 |
|------|------|------|
| BFGS | $O(n^2)$ | 中低维 NLP |
| L-BFGS | $O(mn)$ | 高维 TrajOpt、IK |
| 有限内存 + 并行 seed | GPU 批量 | cuRobo 类 motion gen |

## 关联页面

- [BFGS](./bfgs.md) · [L-BFGS](./l-bfgs.md) — 独立算法节点
- [Second-Order Optimizers 对比](../comparisons/second-order-optimizers.md)
- [Newton's Method](./newtons-method.md) · [Gauss-Newton](./gauss-newton.md)
- [Convex Functions](../formalizations/convex-functions.md) — 用于理解凸性，不代替局部超线性条件
- [Line Search Steepest Descent](./line-search-steepest-descent.md)
- [Conjugate Gradient Method](./conjugate-gradient-method.md)
- [Trajectory Optimization](./trajectory-optimization.md)
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md)

## 推荐继续阅读

- Nocedal & Wright, *Numerical Optimization* Ch 6
- [cuRobo](../entities/curobo.md) — 工程实例

## 参考来源

- [一手档案：numerical-optimization-nocedal-wright-2006](../../sources/courses/numerical-optimization-nocedal-wright-2006.md)

- [Second-Order Optimizers 论文摘录](../../sources/papers/second_order_optimizers.md)
- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 2 章 2.2 拟牛顿法
