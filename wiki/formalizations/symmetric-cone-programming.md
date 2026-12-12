---
type: formalization
tags: [optimization, conic-optimization, friction-cone, trajectory-optimization]
status: complete
updated: 2026-06-23
related:
  - ./friction-cone.md
  - ./quadratic-programming.md
  - ../methods/time-optimal-path-parameterization.md
  - ../methods/penalty-barrier-augmented-lagrangian.md
original: ../../sources/courses/boyd-vandenberghe-convex-optimization-conic-form.md
sources:
  - ../../sources/courses/boyd-vandenberghe-convex-optimization-conic-form.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
summary: "对称锥规划：将摩擦锥、范数约束与 TOPP 等机器人问题统一为锥优化，并用增广拉格朗日求解。"
---

# Symmetric Cone Programming（对称锥规划）

**对称锥规划**：目标与约束可表示在对称锥（非负正交锥、二阶锥、半正定锥等）上的凸优化问题；比 LP/QP 更一般，能精确刻画摩擦锥、力矩椭球与部分时间最优问题。

## 一句话定义

> 当约束形如 $x \in \mathcal{K}$（$\mathcal{K}$ 为对称锥）时，问题进入锥规划（SOCP / SDP）范畴——比 QP 多表达「锥形约束」，比一般 NLP 更结构化。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SOCP | Second-Order Cone Program | 二阶锥规划，$\|Ax+b\|\le c^Tx+d$ |
| SDP | Semidefinite Program | 半定规划，$X\succeq 0$ |
| LP | Linear Programming | 线性规划，非负锥特例 |
| ALM | Augmented Lagrangian Method | 对称锥上常用 PHR 形式 |
| TOPP | Time-Optimal Path Parameterization | 可表述为锥约束的速度规划 |

## 为什么重要

- **精确摩擦锥**：SOC 比 polyhedral 线性化更紧（见 [Friction Cone](./friction-cone.md)）。
- **TOPP / 时间最优**：一些路径参数化问题通过变量替换和上图形式使用二阶锥；不能把所有路径速度或动力学约束一概称为锥约束。
- **姿态 / 抓取松弛**：SDP 松弛旋转矩阵 $R^TR=I$。

## 核心原理：常见锥与标准形

### 常见对称锥

| 锥 | 形式 | 机器人例子 |
|----|------|-----------|
| 非负正交锥 | $x \ge 0$ | 接触力非负、时间分配 |
| 二阶锥 SOC | $\|(x_1,\ldots,x_{n-1})\|_2 \le x_n$ | 摩擦锥、力矩限制 |
| 半正定锥 | $X \succeq 0$ | 旋转/协方差松弛 |

### 标准锥形

$$
\min c^\top x \quad \text{s.t.}\quad Ax=b,\quad Fx+g\in\mathcal{K}.
$$

锥 $\mathcal{K}$ 是允许的松弛／物理量集合；例如它可以约束接触力方向。这里与 Boyd–Vandenberghe §4.6.1 的符号相差一个取负，约束集合相同，只要严格保持映射方向。上述三种锥都自对偶。例如无黏附且摩擦系数已知时，局部圆锥是 $\|f_t\|_2\le\mu f_n$、$f_n\ge0$，并不要求先用多面体近似。

## 工程实践：选择锥或近似

- 凸 QP 的正半定二次目标可借助上图和旋转二阶锥改成 SOCP；不定二次型不因此变凸。
- 选 QP 近似时应明确多面体是内近似还是外近似，尤其避免把外近似判成接触可行保证。比较 GPU／CPU 或不同求解器前，固定问题规模、容差、热启动和采样频率。
- 本页比较数学形式，不规定求解器。[增广拉格朗日](../methods/penalty-barrier-augmented-lagrangian.md) 或锥内点法都还需考虑各自假设和数值代价。

## 机制/计算流程图

```mermaid
flowchart TD
    A["机器人锥约束问题: min f(x) s.t. c(x) in K"] --> B1["非负正交锥 x >= 0 (LP / 接触力非负)"]
    A --> B2["二阶锥 SOC ||x_{1..n-1}||_2 <= x_n (精确摩擦锥 / TOPP)"]
    A --> B3["半正定锥 SDP X >= 0 (旋转 / 协方差松弛)"]
    B1 --> C["装配仿射约束、线性目标与乘积锥"]
    B2 --> C
    B3 --> C
    C --> D["选支持对应锥的求解器；校验残差、锥余量和容差"]
```

## 局限与常见误区

- **所有锥问题都有实时解**：SDP 规模一大就难实时；SOCP 中等规模可行。
- **锥规划 = 凸**：锥规划指结构；目标/约束还需保持凸性。
- **与 NMPC 混淆**：NMPC 一般非凸 NLP，锥规划是其凸子问题或松弛。

## 关联页面

- [Time-Optimal Path Parameterization](../methods/time-optimal-path-parameterization.md)
- [Penalty / Barrier / Augmented Lagrangian](../methods/penalty-barrier-augmented-lagrangian.md)
- [Convex Relaxation in Robotics](../methods/convex-relaxation-robotics.md)
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md)

## 推荐继续阅读

- Boyd, *Convex Optimization* — SOCP / SDP 章节
- [Friction Cone](./friction-cone.md)

## 参考来源

- [本页一手核对归档](../../sources/courses/boyd-vandenberghe-convex-optimization-conic-form.md)

- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 4 章对称锥规划
