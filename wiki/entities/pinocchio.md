---

type: entity
tags: [software, dynamics, c++, whole-body-control, algorithms, inria]
status: complete
updated: 2026-12-14
related:
  - ./paper-pinocchio-sii-2019.md
  - ../concepts/whole-body-control.md
  - ../concepts/centroidal-dynamics.md
  - ../concepts/floating-base-dynamics.md
  - ./paper-se3-tangent-to.md
  - ./paper-urdd-universal-robot-description-directory.md
  - ./dynibo.md
  - ./robot-descriptions-py.md
  - ../methods/joint-actuator-parameter-identification.md
  - ./flobaroid.md
  - ../formalizations/forward-kinematics.md
  - ../formalizations/robot-jacobian.md
  - ../concepts/gravity-compensation.md
  - ../queries/urdf-link-inertia-real-robot-check.md
  - ../concepts/null-space-control.md
  - ../overview/cpp-motion-control-open-source-libraries-map.md
sources:
  - ../../sources/repos/pinocchio-ik-pinned-example.md
  - ../../sources/papers/simulation.md
  - ../../sources/papers/urdd_beyond_urdf_arxiv_2512_23135.md
  - ../../sources/repos/dynibo.md
  - ../../sources/repos/robot-descriptions-py.md
  - ../../sources/blogs/wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md
original:
  - ../../sources/papers/pinocchio_reading_hal_01866228_pin3.md
summary: "Pinocchio 是一个基于 C++ 的极致高性能刚体动力学库，是目前各类腿足机器人 WBC 和基于优化的控制器背后的核心计算引擎。"
---

# Pinocchio (刚体动力学库)

## 一句话定义

**Pinocchio** 是一个由法国国家信息与自动化研究所（INRIA）开源的，专注于**高计算效率**和**分析导数 (Analytical Derivatives)** 的刚体动力学（Rigid Body Dynamics）C++ 库。

在当前的足式机器人和复杂机械臂控制（如 WBC、MPC、DDP）领域，Pinocchio 已经成为了事实上的行业底层标准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| iLQR | iterative Linear Quadratic Regulator | 对非线性系统迭代线性化求解的轨迹优化方法 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| DoF | Degrees of Freedom | 自由度，人形通常 20–50+ 关节 |

## 为什么重要

- 腿足 / 人形的 WBC、MPC、DDP 每个控制周期都要反复求动力学及其导数，库本身的耗时直接决定能跑多高的频率。
- 原论文（SII 2019）报告：动态加载模型时，机械臂一次动力学约 1 微秒、腿足约 3 微秒；并声称是首个原生提供解析导数的刚体框架。
- 上层 Crocoddyl、TSID、Stack-of-Tasks 都以它为底座，选它即接入这一整套生态。

## 核心机制

以下据原论文（见 [通读归档](../../sources/papers/pinocchio_reading_hal_01866228_pin3.md)）：

- **模型/数据分离**：model 建好后不被算法修改，data 持有全部中间量并预分配；算法统一签名 `algorithm(model, data, ...)`，多线程可共享 model、各用一份 data。
- **递归算法**：RNEA（逆动力学）、CRBA（惯量矩阵）、ABA（正动力学）按运动树递归实现，利用树稀疏性。
- **静态多态 + variant**：用 CRTP 取代虚函数，每种关节有自己的稀疏表示；再用 variant 在运行时按关节类型选择已特化的步骤。
- **Lie 群几何**：球关节、浮动基座等配置空间非向量空间，库内实现对应的 exp / log 积分与差分。
- **代码生成与自动微分**：全标量模板化，可接 CppAD / CasADi / ADOL-C，并经 CppADCodeGen 生成机器人专用代码；论文称生成代码可把耗时降到约 1/3 至 1/8，自动微分一般慢于解析导数。

## 机制与架构图

```mermaid
flowchart LR
    U["URDF / 机器人描述 (URDD / robot_descriptions.py)"] --> M["Model (只读几何与惯量)"]
    M --> D["每线程独立 Data (预分配中间量)"]
    M --> A["核心计算 (RNEA / CRBA / ABA / Lie 群 / 解析导数)"]
    D --> A
    A --> C["标量模板与代码生成 (CppAD / CasADi / CppADCodeGen)"]
    A --> W["WBC 底座 (Pinocchio + OSQP / qpOASES)"]
    A --> O["轨迹优化 (Pinocchio + Crocoddyl DDP / MPC)"]
```

## 源码运行时序图

以下时序对照 `stack-of-tasks/pinocchio`（`devel` 分支）中 [examples/overview-simple.cpp](https://github.com/stack-of-tasks/pinocchio/blob/devel/examples/overview-simple.cpp)、[examples/inverse-dynamics.py](https://github.com/stack-of-tasks/pinocchio/blob/devel/examples/inverse-dynamics.py)、[include/pinocchio/src/algorithm/rnea.hxx](https://github.com/stack-of-tasks/pinocchio/blob/devel/include/pinocchio/src/algorithm/rnea.hxx) 与带接触约束的 [examples/admm-constraint-solver.py](https://github.com/stack-of-tasks/pinocchio/blob/devel/examples/admm-constraint-solver.py)，展示从模型构建到动力学计算及约束步进的调用顺序：

```mermaid
sequenceDiagram
  autonumber
  participant Caller as "调用方 (C++ / Python 示例)"
  participant Parser as "URDF / Model 构建器"
  participant ModelData as "Model + Data (只读模型 / 线程工作区)"
  participant Alg as "动力学算法 (rnea / crba / aba)"
  participant Solver as "ConstraintCholesky + ADMMConstraintSolver"

  Caller->>Parser: "buildModelsFromUrdf(urdf_path) 或 buildModel"
  Parser-->>Caller: "model (运动树、关节与惯量)"
  Caller->>ModelData: "data = model.createData() 预分配缓存"

  rect rgb(235, 245, 255)
    Note over Caller,Alg: "单步逆动力学路径 (rnea.hpp / rnea.hxx)"
    Caller->>Alg: "pinocchio::rnea(model, data, q, v, a)"
    Alg->>ModelData: "RneaForwardStep: 根到叶递推速度/加速度/空间力"
    Alg->>ModelData: "RneaBackwardStep: 叶到根回代并累加 data.tau"
    Alg-->>Caller: "返回关节力矩 data.tau"
  end

  rect rgb(245, 240, 255)
    Note over Caller,Solver: "接触约束仿真步路径 (admm-constraint-solver.py)"
    loop "每个时间步 dt"
      Caller->>Alg: "pin.crba(model, data, q) 与 pin.aba(..., tau, fext)"
      Alg-->>Caller: "v_free = v + dt * ddq_free"
      Caller->>Solver: "cmodel.calc() + chol.compute() 构建 Delassus 矩阵"
      Caller->>Solver: "Jc = getConstraintsJacobian() 计算 g = Jc @ v_free"
      Caller->>Solver: "solver.solve(delassus_expr, g, constraint_models, ...)"
      Solver-->>Caller: "result.retrieveConstraintImpulses()"
      Caller->>Alg: "pin.aba(..., tau + Jc^T * f_c) & pin.integrate(model, q, v_new * dt)"
    end
  end
```

> **源码映射说明**：主线构建入口见 `examples/overview-urdf.py` / `examples/inverse-dynamics.py`；RNEA 前向/后向 Visitor 实现位于 `include/pinocchio/algorithm/rnea.hpp` 与 `include/pinocchio/src/algorithm/rnea.hxx`；ABA 前向动力学与 ADMM 接触约束求解接口分别位于 `include/pinocchio/algorithm/aba.hpp` 与 `include/pinocchio/algorithm/solvers/admm-solver.hpp`，完整步进例程见 `examples/admm-constraint-solver.py`。

## 核心特性

1. **极致的性能**：
   Pinocchio 采用了基于模板元编程的架构（利用 Eigen 库），避免了运行时的动态内存分配。这使得它的正向/逆向动力学计算（如 Featherstone 算法）和雅可比求值的速度远远超过其他同类库（如 RBDL 或 KDL）。在 1000Hz 甚至更高频的控制环路中，性能至关重要。
2. **解析导数支持**：
   现代控制算法（如 iLQR 或 DDP）极度依赖动力学的偏导数（即 $\frac{\partial f}{\partial x}$ 和 $\frac{\partial f}{\partial u}$）。Pinocchio 原生提供了这些偏导数的极速解析计算接口，这也是它能垄断最优化控制底层框架的核心原因。
3. **浮动基座与质心动力学**：
   原生支持六自由度浮动基座（Floating Base）的运动学和动力学建模，并提供了专用的接口计算质心动量矩阵（Centroidal Momentum Matrix, CMM）和非线性偏置力，这对于双足/四足机器人控制极为友好。

## 典型技术栈组合

- **Pinocchio + OSQP/qpOASES**：构成经典的 Whole-Body Control (WBC) 控制器底座。
- **Pinocchio + Crocoddyl**：构成目前最高效的差分动态规划（DDP）和全身 MPC 求解器框架。

## 与 URDD 的分工

[URDD](./paper-urdd-universal-robot-description-directory.md)（arXiv:2512.23135）把各框架从 URDF **重复派生** 的 DOF 映射、链结构等 **模块化落盘**；Pinocchio 负责 **给定模型后的动力学计算**——二者正交，URDD 是 **进 Pinocchio 之前的共享预处理层**。

## 与 Dynibo 的对照

[Dynibo](./dynibo.md) 当前支持固定/浮动基座、FK / Jacobian 与导数、固定基 DLS-IK、质量矩阵、重力、RNEA 逆动力学和 ABA 正动力学，并以 Pinocchio 作 **oracle 与性能对照**。需要更广的解析导数、质心动力学及 Crocoddyl 等下游生态时仍选 Pinocchio；只需轻量 Rust 核心和多语言绑定时可评估 Dynibo。

## 动力学回归矩阵

`pin.computeJointTorqueRegressor(model, data, q, v, a)` 给出连杆 10 参数的 $Y_{\mathrm{rb}}$，使 $\tau = Y_{\mathrm{rb}}\pi_{\mathrm{rb}}$。它 **不含** armature / 粘滞 / 库仑列；关节执行器参数要在 $Y$ 上自拼 $\ddot q_i$、$\dot q_i$、$\mathrm{sign}(\dot q_i)$。完整估法见 [关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md)；有力矩传感的流水线对照 [FloBaRoID](./flobaroid.md)（动力学核是 iDynTree）。

## 与现成 URDF 目录

实验里不要手写 git submodule 路径时，用 [robot_descriptions.py](./robot-descriptions-py.md) 的 `loaders.pinocchio.load_robot_description("go2_description")`。选型见 [机器人描述目录选型](../comparisons/robot-description-catalogs.md)。

## 一手资料核对（2026-11-03）

> 来自 [C/C++ 运动控制开源库清单](https://mp.weixin.qq.com/s/RIXXIltQ0ABoBO_OVLZTZw) 的交叉核对；以一手资料为准。

| 项 | 内容 |
|----|------|
| **仓库** | [https://github.com/stack-of-tasks/pinocchio](https://github.com/stack-of-tasks/pinocchio) |
| **许可（核查）** | BSD-2-Clause（LICENSE：BSD 2-Clause，CNRS / INRIA 版权） |
| **最近提交** | 2026-10-30 |
| **论文 / 文档** | README 引用软件论文：The Pinocchio C++ library（IEEE SII 2019，HAL hal-01866228） |

- **文章说法：** 语言 C++ + Python 绑定；许可 BSD-2；刚体动力学、FK/IK、雅克比、RNEA/ABA；Crocoddyl、Stack-of-Tasks 底层依赖
- **核对结论：** 一致。Crocoddyl README 确实说明用 Pinocchio 计算动力学与解析导数。

## 工程实践

- 典型调用：`buildModelFromUrdf(urdf, JointModelFreeFlyer())` 建浮动基座模型，`model.createData()` 得到 data，再调用 `rnea(model, data, q, v, a)` 等（论文 Atlas 示例）。
- 每个线程各建一份 data，共享同一个 model，避免加锁与重复分配。
- 注意 `nq` 与 `nv` 可能不同（浮动基座四元数 7 维配置对应 6 维切空间），积分与差分要用库提供的 Lie 群算子，不能直接做向量加减。
- 回归矩阵、重力、质心量等具体接口见下文各节与 [快速上手](../queries/pinocchio-quick-start.md)。

## 局限

- 论文本身的结论：自动微分比解析导数慢；静态多态使不同关节类不能放进同一基类容器，需要 variant 兜底。
- 论文 §VII 写明传动（齿轮、肌腱）与驱动（电机）模型是后续计划；现实的电机惯量、摩擦需要自行补（见辨识页）。（推断：当前版本是否已内置，需查最新文档。）
- 论文性能数据来自 2018 年笔记本与当时模型，现仓库版本的数字未在本页核对。
- 它是动力学计算库，不含求解器、接触仿真之外的控制器，需要与 QP / 最优控制库组合。

## 继续阅读

- [Pinocchio 快速上手指南](../queries/pinocchio-quick-start.md)
- [C++ 运动控制开源库清单](../overview/cpp-motion-control-open-source-libraries-map.md)
- 论文原文：<https://laas.hal.science/hal-01866228>；仓库：<https://github.com/stack-of-tasks/pinocchio>

## 固定提交 14151ce：局部 IK 示例

[固定源码归档](../../sources/repos/pinocchio-ik-pinned-example.md)与 [SII 2019 库论文](paper-pinocchio-sii-2019.md)的证据分开。Python 示例在关节局部坐标系计算相对位姿对数，再乘 `-Jlog6(iMd.inverse())` 才得到该误差的雅可比，不能直接用裸几何雅可比替代。阻尼线性系统给出切速度，以 `integrate` 更新配置。退出按容差或迭代上限，无碰撞、关节限位求解，也没有发硬件命令。

```mermaid
sequenceDiagram
    participant E as Python IK example
    participant P as Pinocchio
    participant N as NumPy solver
    E->>P: forwardKinematics 与相对位姿
    P-->>E: SE3 对数误差与雅可比
    E->>E: 用 Jlog6 校正误差线性化
    E->>N: 求解阻尼线性系统
    N-->>E: 切空间速度
    E->>P: integrate 更新配置
```

## 关联页面
- [Query：Pinocchio 快速上手指南](../queries/pinocchio-quick-start.md)
- [robot_descriptions.py](./robot-descriptions-py.md) — 190+ 开源 URDF/MJCF 的 Pinocchio loader
- [Dynibo](./dynibo.md) — Rust 轻量多语言 FK/Jacobian、RNEA/ABA 与 DLS-IK，Pinocchio oracle 对照
- [正向运动学](../formalizations/forward-kinematics.md) — URDF 树 FK 的教学对照
- [雅可比矩阵](../formalizations/robot-jacobian.md) — `computeFrameJacobian` 几何雅可比
- [重力补偿](../concepts/gravity-compensation.md) — `computeGeneralizedGravity` / `computeStaticTorque`
- [零空间控制](../concepts/null-space-control.md) — 用 Pinocchio 的 $J$ 做 7 轴投影或交给 TSID/HQP
- [Whole-Body Control (WBC)](../concepts/whole-body-control.md)
- [Centroidal Dynamics](../concepts/centroidal-dynamics.md)
- [Floating Base Dynamics](../concepts/floating-base-dynamics.md)
- [SE(3) 切空间浮动基 TO](./paper-se3-tangent-to.md) — 用 Pinocchio SE(3) 雅可比做切空间配点 TO
- [关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md) — `computeJointTorqueRegressor` 只给 $Y_{\mathrm{rb}}$
- [URDF 连杆惯量对照真机检查](../queries/urdf-link-inertia-real-robot-check.md) — `computeTotalMass` / `centerOfMass` / $g(q)$ 抽检
- [FloBaRoID](./flobaroid.md) — 线性辨识流水线（iDynTree，非本库）

## 参考来源
- [sources/papers/pinocchio_reading_hal_01866228_pin3.md](../../sources/papers/pinocchio_reading_hal_01866228_pin3.md) — SII 2019 论文通读归档
- Carpentier, J., et al. (2019). *The Pinocchio C++ library: A fast and flexible implementation of rigid body dynamics algorithms and their analytical derivatives*.
- [sources/papers/urdd_beyond_urdf_arxiv_2512_23135.md](../../sources/papers/urdd_beyond_urdf_arxiv_2512_23135.md) — URDD 与 Pinocchio 等「从模型描述推导动力学」栈的交叉引用
- [sources/repos/dynibo.md](../../sources/repos/dynibo.md) — Dynibo 与 Pinocchio 性能/oracle 对照归档
- [sources/repos/robot-descriptions-py.md](../../sources/repos/robot-descriptions-py.md) — `loaders.pinocchio` 统一下载 URDF
