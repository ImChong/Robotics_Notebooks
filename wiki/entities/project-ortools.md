---
type: entity
project_id: ortools
tags: [optimization, scheduling, combinatorial-optimization, routing, google, apache-2.0]
status: complete
updated: 2026-12-28
project: https://developers.google.com/optimization/
code: https://github.com/google/or-tools
repository_owner: google
original:
  - ../../sources/repos/ortools.md
sources:
  - ../../sources/repos/ortools.md
  - ../../sources/sites/ortools.md
related:
  - ../concepts/constrained-optimization.md
  - ../methods/graph-search-dijkstra-astar.md
  - ../methods/trajectory-optimization.md
  - ../formalizations/quadratic-programming.md
  - ./paper-typed-plans-fleet-control.md
summary: "Google 的组合优化工具套件，CP-SAT 解离散调度，Routing 解带容量和时间窗口的任务访问序列，MathOpt 统一数学规划接口。"
---

# OR-Tools：工业级运筹优化工具套件

## 一句话定义

把多机器人任务分配、资源冲突和取送顺序写成约束及目标，由求解器搜索可行且尽量低成本的计划，而不是直接输出电机控制量。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| OR | Operations Research | 运筹优化 |
| CP-SAT | Constraint Programming and Boolean Satisfiability | 离散约束与整数求解 |
| TSP | Traveling Salesperson Problem | 单车巡回顺序 |
| VRP | Vehicle Routing Problem | 多车带约束路径分配 |
| LP / MIP | Linear Programming / Mixed Integer Programming | 线性规划 / 混合整数规划 |
| PDLP | Primal-Dual Hybrid Gradient Linear Programming | 一阶原始对偶求解 |

## 核心信息

| 属性 | 内容 |
|---|---|
| 机构 | 谷歌（Google） |
| 开放 | Apache-2.0；C++、Python、Java、C#，部分外部求解器需要单独许可 |
| 版本 | v10.0-rc.1 预发布（2026-11-23），普通 pip 当前稳定版本9.15.6755 |
| 适用层级 | 车队/工位/任务/算力调度；约束和成本明确的离散决策，不代替机器人运动控制层 |

## 为什么重要

机器人系统中的不同任务组合会随任务数指数膨胀，贪心选择最近机器人容易造成工位抢占、漏任务或晚到。将资源、容量、工序先后和时间限制明确建模，可以加上目标权重并比较计划质量，不必手写大量组合规则。

## 核心原理与流程总览

| 求解器 | 推荐场景 | 注意 |
|---|---|---|
| CP-SAT | 机器人分配、排班、job-shop、NoOverlap2D装箱 | 整数约束，连续量量化需验证误差；有限时间 FEASIBLE 不等于 OPTIMAL |
| Routing | 车队访问顺序、载重、时间窗、取送货 | 累计维度表达资源；启发式/局部搜索不保证最优 |
| GLOP | 连续 LP、资源分配 | 单纯形法，非通用非线性求解 |
| PDLP | 大规模稀疏 LP，部分凸对角 QP | 一阶原始对偶法，数值容差须验收 |
| MathOpt | LP/MIP等数学建模、切换 GLOP/HiGHS/SCIP/Gurobi 等 | 不是 Routing API 的通用替代品；后端的约束支持、许可证与构建依赖不同 |

```mermaid
flowchart TD
  A["任务位置、时间、资源与机器人状态"] --> B["构建成本矩阵与决策变量"]
  B --> C["离散调度 CP-SAT"]
  B --> D["路线访问 Routing"]
  B --> E["连续或混合整数 MathOpt"]
  C --> F["解状态、目标值及可行计划"]
  D --> F
  E --> F
  F --> G["任务调度、局部路径与安全验证"]
  G --> H["执行反馈和滚动更新"]
  H --> A
```

### 机器人实例

三个任务 A、B 同用一个工位且耗时3、4，C耗时2，只依赖A、使用另一工位。CP-SAT 建立整数开始时间和 interval，工位上 no_overlap，C开始不早于A结束，最小化 makespan。实测最优 A[0,3]、B[3,7]、C[3,5]，完工7；不是把每个机器人关节轨迹离散求解。

Routing 接受节点间移动成本（来自地图或独立规划器），再构建载荷/时间 Dimension，节点为取送点而非每周期姿态。取送配对需同车与先取后送约束。多机器人共享狭窄通道仍需时间空间冲突、交通管理与局部避碰，不能把 VRP 结果直接下发底层。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as vrp.py main
  participant I as routing.IndexManager
  participant R as routing.Model
  participant P as RoutingSearchParameters
  participant S as Assignment
  A->>I: 创建节点索引映射
  A->>R: 创建 model
  A->>R: register_transit_callback 并设置 arc cost
  R->>I: index_to_node 查询矩阵索引
  A->>P: first_solution_strategy
  A->>R: solve_with_parameters
  R-->>A: Assignment
  A->>R: status、start 和 next_var
  A->>S: value 读取路线
```

对应 RC tag 的 ortools/routing/samples/vrp.py；MathOpt 使用 model→solve(model, SolverType)→termination reason→变量值；CP-SAT 则是 CpModel→CpSolver.solve→状态和值。

## 工程实践

- 安装稳定版可固定 `pip install ortools==9.15.6755`；RC 可用独立环境 `pip install --pre ortools==10.0.0rc1`。实际测试 RC wheel 成功。
- RC C++20/Python>=3.10/JDK21/CMake>=3.25；Routing 从 constraint_solver 移至独立 namespace/module，Python `from ortools.routing.python import routing`，原 pywrapcp 不是兼容导入；方法改 snake_case。MathOpt 与 pywraplp 不是同一接口。
- 在独立仿真/测试场景先验证求解器，然后做规则完整性、约束失效、无解、时间限制、任务重派和回滚测试。在线调度保留已执行任务及锁定前缀、设置时限，验证输出新鲜度、未分配任务与可行性。
- 实测原版 CP-SAT、MathOpt、VRP、VRP取送、VRP时间窗样例均成功；普通 VRP 返回 ROUTING_SUCCESS、4384m，并非最优证明。连续 LP 三后端同得10。详见源码核查，不是机器人实际性能测试。

## 局限与风险

- RC 有破坏性 API 变化，生产优先稳定版，预发布仅在隔离环境测试；不得将现代化接口直接等同于性能改善。
- 组合问题大规模最优求解可能超时，必须处理可行未最优和无解/未知等分支。
- 不负责实时避碰、动力学、感知、关节控制，也不保证硬实时期限；任务调度结果应由独立运动规划器与执行安全系统验收。
- MathOpt 能切换后端但不是每个约束都通用，商业许可与系统依赖要另核对。

## 关联页面

- [约束优化](../concepts/constrained-optimization.md)
- [Dijkstra/A* 图搜索](../methods/graph-search-dijkstra-astar.md)
- [轨迹优化](../methods/trajectory-optimization.md)
- [二次规划](../formalizations/quadratic-programming.md)
- [车队控制中的类型化计划](paper-typed-plans-fleet-control.md)

## 参考来源

- [官方代码与 RC 核查](../../sources/repos/ortools.md)
- [官方技术文档](../../sources/sites/ortools.md)

## 推荐继续阅读

- [RC 发布说明](https://github.com/google/or-tools/releases/tag/v10.0-rc.1)
- [Routing 迁移指南](https://github.com/google/or-tools/blob/v10.0-rc.1/ortools/routing/docs/migration.md)
- [Job Shop](https://developers.google.com/optimization/scheduling/job_shop)
