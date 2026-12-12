---
type: concept
tags: [control, optimization, overactuated, allocation, humanoid]
status: complete
updated: 2026-08-13
related:
  - ../formalizations/quadratic-programming.md
  - ../concepts/whole-body-control.md
  - ../concepts/constrained-optimization.md
  - ./null-space-control.md
original: ../../sources/papers/harkegard-cdc2002-constrained-control-allocation.md
sources:
  - ../../sources/papers/harkegard-cdc2002-constrained-control-allocation.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
summary: "控制分配：冗余驱动系统（多旋翼、推力矢量、多接触）在等式动力学约束下求可行且最优的执行器指令。"
---

# Control Allocation（控制分配）

**控制分配**：给定低维 **广义力/ wrench 指令** $w \in \mathbb{R}^m$（如期望合外力/力矩），在冗余执行器映射 $w = B\tau$ 下求执行器输入 $\tau$，并满足饱和、速率与效率等约束——典型 **凸 QP** 或 **最小范数** 问题。

## 一句话定义

> 上层控制器说「需要这样的合力/力矩」，控制分配回答「各电机/螺旋桨各出多少力」——多旋翼、卫星姿态、冗余机械臂都用到。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| QP | Quadratic Programming | 带框约束的加权最小二乘分配 |
| WBC | Whole-Body Control | 全身控制含更广义的力矩分配 |
| NMPC | Nonlinear Model Predictive Control | 可在 MPC 层联合优化分配 |
| DoF | Degrees of Freedom | 执行器数常大于 wrench 维数 |
| SDF | Signed Distance Field | 与碰撞优化不同子问题 |

## 为什么重要

同一合力往往对应多组执行器输出。分配器显式处理约束与不可达残差，使上层能区分实际分配出的合力和原始指令；饱和后简单裁剪无约束解并不等价。

## 核心原理：约束分配问题

**等式**：$B\tau = w$（$B$ 为 effectiveness matrix）

**常见目标**：
$$\min_\tau \ \|W(\tau - \tau_{\text{pref}})\|^2 \quad \text{s.t.} \quad B\tau = w,\ \tau_{\min} \le \tau \le \tau_{\max}$$

当等式不可达时，用权重 $W_v$ 先求盒约束下的最小残差 $\|W_v(B\tau-w)\|^2$，再在所有一阶段最优解中最小化 $\|W(\tau-\tau_{\mathrm{pref}})\|^2$。也可用有限权重把两项相加，但这只是软折中，不保证第一层优先级；即使恰可达，也可能为降低执行器代价而留下残差。

## 工程实践：接口与源代码

| 平台 | $w$ | $\tau$ |
|------|-----|--------|
| 多旋翼 | 4D wrench（推力+力矩） | 各旋翼推力；若输入是转速，通常先做平方或局部线性化 |
| 人形双足 | 接触 wrench | 各接触点力 |
| 冗余机械臂 | 末端 6D wrench | 任务力到关节力矩需先明确雅可比和逆动力学约定 |
| 推力矢量飞行器 | 体轴力/力矩 | 各发动机推力+偏转 |

## 机制与关系图

```mermaid
flowchart LR
    High["上层控制器期望广义力 w ∈ R^m"] --> Map["冗余映射等式 B τ = w (dim(τ) > m)"]
    Map --> QP["凸 QP 优化: min ||W(τ - τ_pref)||^2, s.t. τ_min <= τ <= τ_max"]
    QP -->|"存在可行解"| Out["输出各执行器指令 τ (旋翼转速 / 接触力 / 关节力矩)"]
    QP -->|"约束过紧无可行解"| Slack["回退机制: 引入 slack 或层级 QP 先保 ||Bτ - w|| 最小"]
    Slack --> Out
```

**离散速率约束**：若前一指令为 $\tau_{k-1}$，时步为 $\Delta t$，将速率允许区间换成当步位置盒，与硬件静态上下限取交集。记录每路裕量和 $B\tau-w$，避免把求解器成功误读为需求可达。

### 作者 QCAT 两阶段主动集运行时序

```mermaid
sequenceDiagram
    participant Sim as QCAT 仿真／控制采样
    participant Solver as sls_alloc
    Sim->>Solver: 虚拟控制、当前盒界、权重、上一可行解与主动集
    Solver->>Solver: 首先优化加权需求误差
    loop 至终止或迭代上限
        Solver->>Solver: 求自由变量子问题；遇盒界则加入主动集
        Solver->>Solver: 检查乘子并决定是否释放约束
    end
    Solver->>Solver: 保持一阶段最优值，再逼近偏好指令
    Solver-->>Sim: 执行器解、主动集、迭代计数
```

图示只对应作者公开 MATLAB 源码路径，未执行工具包或真机。

## 局限与常见误区

- **与 WBC 混淆**：WBC 含全身动力学与任务堆叠；控制分配常指 **actuator 层** 的 $B\tau=w$。
- **忽略饱和**：未处理 infeasible 时指令会被静默截断，导致跟踪误差。
- **忽略效率权重 $W$**：均匀分配未必能耗最优。

## 关联页面

- [Quadratic Programming](../formalizations/quadratic-programming.md)
- [Whole-Body Control](./whole-body-control.md)
- [Constrained Optimization](./constrained-optimization.md)
- [零空间控制](./null-space-control.md) — 冗余运动学对偶：主任务占用后剩余 $\tau$ 进 $\ker J$
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md)

## 推荐继续阅读

- Johansen & Fossen, control allocation 综述
- [Multirotor Simulation Stack](../overview/multirotor-simulation-planning-control-stack.md)

## 参考来源

- [本页一手核对归档](../../sources/papers/harkegard-cdc2002-constrained-control-allocation.md)

- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 3 章 3.6 控制分配
