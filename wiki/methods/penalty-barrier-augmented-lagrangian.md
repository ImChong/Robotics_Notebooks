---
type: method
tags: [optimization, penalty-method, barrier-method, augmented-lagrangian, constrained-optimization]
status: complete
updated: 2026-12-21
related:
  - ../formalizations/kkt-conditions.md
  - ../formalizations/symmetric-cone-programming.md
  - ../concepts/constrained-optimization.md
original:
  - ../../sources/courses/boyd-vandenberghe-descent-and-barrier.md
  - ../../sources/courses/numerical-optimization-nocedal-wright-2006.md
sources:
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
summary: "罚函数、障碍法与 PHR 增广拉格朗日：将约束优化转为序列无约束或易求解子问题的三类经典方法。"
---

# Penalty / Barrier / Augmented Lagrangian（罚函数、障碍法与增广拉格朗日）

**序列无约束化**（课程 3.4）：通过罚项或障碍项把约束「推入」目标，反复求解无约束/简单约束子问题。**PHR 增广拉格朗日**（Powell–Hestenes–Rockafellar）在对偶空间更新乘子，可在适当条件下避免把罚系数无限增大。

## 一句话定义

> 不想每步解硬约束 KKT？就把违反约束写进代价，或用增广拉格朗日把等式「拉紧」——NMPC 与锥规划常用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ALM | Augmented Lagrangian Method | 增广拉格朗日法 |
| PHR | Powell–Hestenes–Rockafellar | 一种 ALM 形式，含乘子更新 |
| IPM | Interior-Point Method | 内点法，与障碍法同源 |
| SQP | Sequential Quadratic Programming | 与 ALM 可视为对偶视角 |
| KKT | Karush–Kuhn–Tucker | ALM 迭代逼近 KKT 点 |

## 为什么重要

三种方法的差别首先是迭代点是否可行、能否取得对偶证据，以及工程上允许多大约束残差。罚化求解成功不等于实际约束满足。

## 核心原理：三类方法对比

约定 $h(x)=0,~g(x)\le0$。对数障碍下 $\mu=1/t$，原始凸中心路径的间隙为不等式数除以 $t$；这是精确中心点的对偶结论。等式仍保留或另作处理，不因加入对数项自动消失。

| 方法 | 子问题 | 特点 |
|------|--------|------|
| **外点罚** | $\min f + \mu \|h\|^2 + \mu \|\max(g,0)\|^2$ | 实现简单；$\mu\to\infty$ 病态 |
| **障碍（内点）** | $\min f - \mu \sum \log(-g_i)$ | 保持严格可行；需内点初值 |
| **增广拉格朗日 PHR** | $\min f + \lambda^T h + \frac{\rho}{2}\|h\|^2$ + … | 用等式残差更新乘子。对称锥有对应的锥投影形式。 |

### PHR 等式约束示意

```mermaid
flowchart LR
  P["当前解与乘子 (x_k, lambda_k, rho_k)"] --> SUB["求解无约束增广子问题<br/>min f(x) + lambda^T h(x) + rho/2 ||h(x)||^2"]
  SUB -->|"最优点 x*"| CHK{"原始残差及驻点残差均满足容差?"}
  CHK -->|"是"| DONE["返回满足容差的候选点"]
  CHK -->|"否"| UPD["更新对偶乘子 lambda <- lambda + rho*h(x*)<br/>按需放大 rho -> 下一轮"]
  UPD --> P
```

$$\mathcal{L}_\rho(x,\lambda) = f(x) + \lambda^T h(x) + \frac{\rho}{2}\|h(x)\|^2$$

交替：固定 $(\lambda,\rho)$ 最小化 $\mathcal{L}_\rho$；更新 $\lambda \leftarrow \lambda + \rho h(x^*)$。

对称锥版本见 [Symmetric Cone Programming](../formalizations/symmetric-cone-programming.md)。

## 工程实践：机器人中的用法

- **NMPC**：以动力学缺陷为等式残差时，分别记录内层求解停止原因和各时刻最大缺陷；不要把具体库的 SQP-RTI 等同 ALM
- **接触 / 碰撞软约束**：外点罚或 Huber 罚（课程 5.1 光滑化）
- **TOPP / SOCP**：锥 ALM（课程 4.2、4.4 实践）

## 局限与常见误区

- **罚系数一次设太大**：Hessian 病态，线搜索失败。
- **严格可行起点**：简单原始障碍法需要；无起点先做可行性阶段，不能直接套用到所有原始-对偶内点实现。
- **ALM 不更新乘子**：只反复求解固定乘子的惩罚子问题；乘子非零时还带线性项，只有零乘子才等于纯二次罚。原书用 $-\lambda^Th$ 对应减号更新，本页 $+\lambda^Th$ 对应加号更新。非凸问题的小残差不保证全局最优。

## 主要分类

| 方法 | 机制 | 典型用途 |
|------|------|---------|
| 外点罚 | $\mu\|h\|^2$ 增大 | 软约束 TrajOpt |
| 障碍法 | $-\log(-g)$ 内点 | 严格可行路径 |
| PHR ALM | 乘子 + 增广项 | NMPC、对称锥 |

## 关联页面

- [KKT Conditions](../formalizations/kkt-conditions.md)
- [Nonlinear MPC](./nonlinear-model-predictive-control.md)
- [Convex Relaxation in Robotics](./convex-relaxation-robotics.md) — GNC 与罚函数哲学不同

## 推荐继续阅读

- Nocedal & Wright, *Numerical Optimization* Ch 17–18
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md)

## 参考来源

- [一手档案：boyd-vandenberghe-descent-and-barrier](../../sources/courses/boyd-vandenberghe-descent-and-barrier.md)
- [一手档案：numerical-optimization-nocedal-wright-2006](../../sources/courses/numerical-optimization-nocedal-wright-2006.md)

- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 3 章 3.4–3.5、第 4 章 4.2
