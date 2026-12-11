---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, inria]
status: complete
updated: 2026-12-12
project_id: proxsuite
code: https://github.com/Simple-Robotics/proxsuite
repository_owner: Simple-Robotics
original:
  - ../../sources/repos/proxsuite.md
summary: "ProxSuite：提供面向稠密和稀疏二次规划的近端求解器，并针对重复求解和机器人实时控制优化接口；可作为全身控制或轨迹优化中需要低延迟热启动的数值组件。"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/repos/proxsuite.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# ProxSuite

[ProxSuite](https://github.com/Simple-Robotics/proxsuite) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

提供面向稠密和稀疏二次规划的近端求解器，并针对重复求解和机器人实时控制优化接口；可作为全身控制或轨迹优化中需要低延迟热启动的数值组件。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机部署主线 |
| RL | Reinforcement Learning | 训练与评测常用框架 |
| API | Application Programming Interface | 仿真/中间件编程接口 |
| SDK | Software Development Kit | 真机与工具链开发套件 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「工程与实机部署」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

近端 QP 接收二次目标、线性等式和双侧线性不等式。Dense API 初始化模型和工作区，求解后返回原始、对偶变量与信息；复用模型时可有条件沿用上一步解。

```mermaid
flowchart LR
    A[装配 H g 与线性约束] --> B[初始化 QP]
    B --> C[求解并检查状态和残差]
    C --> D[使用结果或走回退]
    D --> E[选择初值并更新变化项]
    E --> C
```

## 源码运行时序图

以下时序对照 `Simple-Robotics/proxsuite` 固定提交 `caa1d629`中 [examples/python/overview-simple.py](https://github.com/Simple-Robotics/proxsuite/blob/caa1d6292df787e311ab9dbefa44a8817d60b3b5/examples/python/overview-simple.py)、[include/proxsuite/proxqp/dense/wrapper.hpp](https://github.com/Simple-Robotics/proxsuite/blob/caa1d6292df787e311ab9dbefa44a8817d60b3b5/include/proxsuite/proxqp/dense/wrapper.hpp) 与 [include/proxsuite/proxqp/dense/solver.hpp](https://github.com/Simple-Robotics/proxsuite/blob/caa1d6292df787e311ab9dbefa44a8817d60b3b5/include/proxsuite/proxqp/dense/solver.hpp)，展示 Dense ProxQP 从建模初始化到重复热启动求解的运行路径：

```mermaid
sequenceDiagram
  autonumber
  participant Caller as "调用方 (C++ / Python 绑定)"
  participant QP as "proxqp::dense::QP<T> (wrapper.hpp)"
  participant Ruiz as "RuizEquilibration"
  participant Solver as "qp_solve / LDLT (solver.hpp)"

  Caller->>QP: "QP(dim, n_eq, n_in) 分配 Model/Results/Workspace"
  Caller->>QP: "qp.init(H, g, A, b, C, l, u)"
  QP->>Ruiz: "校验维度并执行 Ruiz 对角均衡缩放 (若启用预处理)"
  Caller->>QP: "qp.solve() 或 qp.solve(x, y, z) 热启动"
  QP->>Solver: "qp_solve(settings, model, results, work, ...)"
  Solver->>Ruiz: "按 initial_guess 缩放初值并调用 setup_factorization (PrimalLDLT / PrimalDualLDLT)"

  loop "BCL 外层增广拉格朗日迭代 (iter < max_iter)"
    Solver->>Solver: "global_primal_residual / global_dual_residual 判定收敛"
    Solver->>Solver: "内层半光滑牛顿步 + linesearch::active_set_change"
    Solver->>Solver: "有效集或 rho 变化时调用 refactorize 重分解 KKT"
    Solver->>Solver: "mu_update 更新对偶近端参数 mu_eq / mu_in"
  end

  Solver->>Ruiz: "unscale_primal_in_place / unscale_dual_in_place_*"
  Solver-->>Caller: "写入 qp.results (x, y, z, info)"

  opt "控制周期矩阵变化后重复求解"
    Caller->>QP: "显式选择沿用上次结果；update(g=g_new)，再 solve()"
  end
```

> **源码映射说明**：外部调用接口 `QP::init`、`QP::update`、`QP::solve` 定义于 `include/proxsuite/proxqp/dense/wrapper.hpp`（Python 最小示例见 `examples/python/overview-simple.py`）；核心 `qp_solve`、`refactorize` 与 `mu_update` 实现位于 `include/proxsuite/proxqp/dense/solver.hpp`。

## 工程实践

根据问题矩阵结构选择稠密或稀疏接口；固定维数重复求解时，沿用句柄并只更新变化的项。官方示例先无热启动求解，再选 `WARM_START_WITH_PREVIOUS_RESULT`、更新 `g` 后重求。控制验收应记录残差、求解状态、最坏或尾部延迟和失败回退，与平均求解时间分开。

## 局限与风险

热启动不保证更快：活动约束切换和矩阵尺度都会改变收敛。README 的随机 QP 与 Maros-Mészáros 数据属于作者的特定 CPU、精度和测试分布，不能改写为真机控制周期。可微 QPLayer 与控制器的循环调用亦不是一个接口。

## 关联页面

- [逆动力学控制](../methods/inverse-dynamics-control.md)：求解器接收建模后形成的等式和不等式，不生成机器人动力学。
- [轨迹优化](../methods/trajectory-optimization.md)：线性化子问题可用 QP，而非线性外层收敛与物理校验另计。

- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [Model Predictive Control (MPC，模型预测控制)](../methods/model-predictive-control.md) — 重复 QP 子问题与热启动是实时 MPC 可关注的数值环节；求解器不替代控制建模。
- [Trajectory Optimization（轨迹优化）](../methods/trajectory-optimization.md) — 作为优化子问题的候选求解组件，需按问题结构与约束形式核对适用性。

## 参考来源

- [官方 README 与源码固定版本](https://github.com/Simple-Robotics/proxsuite/tree/caa1d6292df787e311ab9dbefa44a8817d60b3b5)。

- [ProxSuite 来源归档](../../sources/repos/proxsuite.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/Simple-Robotics/proxsuite)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
