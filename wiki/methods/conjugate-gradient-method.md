---
type: method
tags: [optimization, conjugate-gradient, numerical-methods, linear-systems]
status: complete
updated: 2026-12-12
related:
  - ./quasi-newton-bfgs.md
  - ./truncated-newton.md
  - ../comparisons/conjugate-gradient-vs-direct-solvers.md
  - ../formalizations/quadratic-programming.md
  - ../entities/numerical-optimization-curriculum.md
original:
  - ../../sources/papers/hestenes-stiefel-linear-conjugate-gradients-1952.md
  - ../../sources/repos/scipy-117-linear-conjugate-gradient.md
sources:
  - ../../sources/papers/hestenes-stiefel-linear-conjugate-gradients-1952.md
  - ../../sources/repos/scipy-117-linear-conjugate-gradient.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
summary: "共轭梯度法：求解大型稀疏 SPD 线性系统与严格凸 QP 子问题，内存低于直接分解。"
---

# Conjugate Gradient Method（共轭梯度法）

**共轭梯度（CG）**：在 $n$ 维空间构造 $A$-共轭方向，至多 $n$ 步解精确线性系统 $Ax=b$（精确算术）；对大型稀疏 SPD 矩阵，也可将其用在约化后对称正定的牛顿子问题。这里介绍的是线性 CG，不是无需正定性假设的非线性优化器。

## 一句话定义

> 不用显式存 $A^{-1}$，用共轭方向迭代解 $Ax=b$ —— 大规模严格凸 QP 子问题的经典内核。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CG | Conjugate Gradient | 共轭梯度迭代 |
| PCG | Preconditioned CG | 预条件 CG，改善条件数 |
| SPD | Symmetric Positive Definite | 对称正定，CG 适用条件 |
| QP | Quadratic Programming | 无约束严格凸二次问题可对应 SPD 系统 |
| KKT | Karush–Kuhn–Tucker | 含等式的完整 KKT 矩阵通常不定 |

## 为什么重要

大规模最小二乘、有限元或轨迹优化经常能计算矩阵作用 $Av$，却不适合显式构造其逆或因子分解。对称正定时，CG 只需存少量向量，并通过共轭方向减少病态问题上最速下降常见的反复折返。

## 核心原理

从 $r_0=b-Ax_0$、$p_0=r_0$ 开始，$x_0$ 为初始估计，$r_k$ 为残差，$p_k$ 为搜索方向。Hestenes 和 Stiefel §3 式 (3:1) 的标准迭代可写为：

$$
\alpha_k=\frac{r_k^Tr_k}{p_k^TAp_k},\quad
x_{k+1}=x_k+\alpha_kp_k,\quad
r_{k+1}=r_k-\alpha_kAp_k,\quad
p_{k+1}=r_{k+1}+\frac{r_{k+1}^Tr_{k+1}}{r_k^Tr_k}p_k .
$$

精确算术下 $p_i^TAp_j=0$（$i\neq j$），最多 $n$ 步得到解。残差的欧氏范数不保证每步下降，浮点舍入也可能破坏严格共轭。对 PCG，用 $z_k=B^{-1}r_k$（$B$ 为所选的对称正定预条件矩阵），把递推内积换为 $r_k^Tz_k$。SciPy API 的参数 `M` 表示**应用逆预条件作用**，即 $B^{-1}$，并不传入 $B$ 本体。

```mermaid
flowchart LR
  X["初值与线性系统"] --> R["计算残差"]
  R --> C{"残差合格或预算用完?"}
  C -->|"继续"| D["预条件作用与共轭方向"]
  D --> A["矩阵向量积与步长"]
  A --> U["更新解与残差"]
  U --> C
  C -->|"退出"| O["核查退出码和真残差"]
```

## 工程实践

- 对无约束严格凸二次问题或确为 SPD 的约化系统使用 CG；不能把一般鞍点 KKT 矩阵直接送给它。若求解带正则的最小二乘，应说清 (A) 是正规矩阵还是矩阵算子；显式计算 (J^TJ) 可能放大条件数。
- 接口支持稀疏矩阵和 `LinearOperator`。同一系统、初值和停止阈值下比较有／无预条件；记录迭代数、测得时延和相对残差，不能只比循环次数。
- 退出后检查状态并独立重算 $b-Ax$，尤其是迭代预算有限或递推残差与真残差可能偏离时。达到容差不等于控制回路里的物理约束都满足。

### 源码运行时序（SciPy 1.17.0）

```mermaid
sequenceDiagram
  participant C as 调用者
  participant CG as scipy.sparse.linalg.cg
  participant M as M.matvec
  participant A as A.matvec
  C->>CG: 传入 A、b、初值和停止容差
  CG->>CG: make_system 与初始残差
  loop 每次未停止的循环
    CG->>M: z = M r
    CG->>CG: r 与 z 的内积更新 p
    CG->>A: 计算 A p
    CG->>CG: 更新 x、递推残差
    opt 提供了 callback
      CG-->>C: callback(x)
    end
  end
  CG-->>C: 返回解与退出码
```

## 局限

- 依赖对称正定结构；非凸优化中的截断 CG 若要处理负曲率，需要信赖域等额外机制，不是直接调用标准线性求解器。
- 工作向量存储为 $O(n)$，不含矩阵、预条件器本身及其运算成本。有限精度下不能把 $n$ 步精确结论当预算承诺。

## 主要分类

| 变体 | 特点 |
|------|------|
| 标准 CG | 精确算术下 SPD 系统至多 $n$ 步 |
| PCG | 预条件加速 |
| 截断 CG | 近似牛顿步，early stop |

## 关联页面

- [共轭梯度法 vs 直接分解选型](../comparisons/conjugate-gradient-vs-direct-solvers.md) — SPD 线性系统与大型 QP 子问题下 CG/PCG、截断 CG 与 Cholesky 的选型对比。
- [Truncated Newton（截断牛顿）](./truncated-newton.md) — 以 early-stop CG 求解近似牛顿步。
- [Quadratic Programming](../formalizations/quadratic-programming.md)
- [Quasi-Newton BFGS](./quasi-newton-bfgs.md)
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md)

## 推荐继续阅读

- Nocedal & Wright, *Numerical Optimization* Ch 5
- Golub & Van Loan, *Matrix Computations*

## 参考来源

- [Hestenes 与 Stiefel：原文核对](../../sources/papers/hestenes-stiefel-linear-conjugate-gradients-1952.md)
- [SciPy 1.17.0：API 与源码](../../sources/repos/scipy-117-linear-conjugate-gradient.md)
- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 2 章 2.3 共轭梯度
