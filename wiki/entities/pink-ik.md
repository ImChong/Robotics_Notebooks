---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, inria]
status: complete
updated: 2026-12-12
project_id: pink-ik
code: https://github.com/pink-kinematics/pink
repository_owner: pink-kinematics
original:
  - ../../sources/repos/pink-ik.md
summary: "Pink：在Pinocchio运动学之上提供轻量级任务空间逆运动学，用加权任务和关节限制求广义速度；适合交互式姿态生成、重定向原型和控制前处理，代码结构便于增加自定义任务。"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
  - ../formalizations/inverse-kinematics.md
  - ../concepts/null-space-control.md
sources:
  - ../../sources/repos/pink-ik.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# Pink

[Pink](https://github.com/pink-kinematics/pink) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

在Pinocchio运动学之上提供轻量级任务空间逆运动学，用加权任务和关节限制求广义速度；适合交互式姿态生成、重定向原型和控制前处理，代码结构便于增加自定义任务。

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

任务残差及雅可比构成二次目标；构型/速度限位和可选的额外约束形成可行域。QP 的变量是切空间构型增量，而公开 API 返回速度。

```mermaid
flowchart LR
    A[目标位姿与当前构型] --> B[残差和雅可比]
    C[模型限位与可选约束] --> D[装配和求解 QP]
    B --> D
    D --> E[增量除以周期得到速度]
    E --> F[流形积分更新模型]
    F --> B
```

## 源码运行时序图

以下时序对照 `pink-kinematics/pink` 固定提交 `2c333161`中 [examples/arm_ur5.py](https://github.com/pink-kinematics/pink/blob/2c333161fc260de93fb7be1dd8d6519d2ecc2df2/examples/arm_ur5.py)、[pink/configuration.py](https://github.com/pink-kinematics/pink/blob/2c333161fc260de93fb7be1dd8d6519d2ecc2df2/pink/configuration.py)、[pink/solve_ik.py](https://github.com/pink-kinematics/pink/blob/2c333161fc260de93fb7be1dd8d6519d2ecc2df2/pink/solve_ik.py) 与 [pink/tasks/frame_task.py](https://github.com/pink-kinematics/pink/blob/2c333161fc260de93fb7be1dd8d6519d2ecc2df2/pink/tasks/frame_task.py)，展示单步微分逆运动学闭环：

```mermaid
sequenceDiagram
  autonumber
  participant CtrlLoop as "控制循环 (如 examples/arm_ur5.py)"
  participant Config as "pink.Configuration (Pinocchio 封装)"
  participant Tasks as "Task / Limit / Barrier"
  participant SolveIK as "pink.solve_ik / build_ik"
  participant QP as "qpsolvers.solve_problem"

  CtrlLoop->>Config: "Configuration(robot.model, robot.data, q_ref)"
  Config->>Config: "pin.computeJointJacobians + updateFramePlacements (+ 碰撞距离)"
  CtrlLoop->>Tasks: "task.set_target_from_configuration(configuration)"

  loop "每个控制周期 dt"
    CtrlLoop->>Tasks: "更新目标位姿 (如 transform_target_to_world)"
    CtrlLoop->>SolveIK: "solve_ik(configuration, tasks, dt, solver=solver)"
    SolveIK->>Config: "check_limits(safety_break)"
    SolveIK->>Tasks: "__compute_qp_objective: 汇总 task.compute_qp_objective(configuration)"
    SolveIK->>Tasks: "__compute_qp_inequalities: 汇总 Limit/Barrier (G*dq <= h)"
    SolveIK->>Tasks: "__compute_qp_equalities: 汇总硬约束 (A*dq = b)"
    SolveIK->>QP: "qpsolvers.solve_problem(Problem(P, q, G, h, A, b), solver)"
    QP-->>SolveIK: "result.found 与构型增量 Delta_q"
    SolveIK->>SolveIK: "无解则抛出 NoSolutionFound"
    SolveIK-->>CtrlLoop: "返回切空间速度 v = Delta_q / dt"
    CtrlLoop->>Config: "integrate_inplace(v, dt)"
    Config->>Config: "pin.integrate(model, q, v * dt) 并 update(q) 刷新 FK/雅可比"
  end
```

> **源码映射说明**：`solve_ik` 与 QP 装配函数（`build_ik`、`__compute_qp_objective`、`__compute_qp_inequalities`、`__compute_qp_equalities`）位于 `pink/solve_ik.py`；Pinocchio 正向运动学/雅可比与流形积分封装位于 `pink/configuration.py`；典型实时跟踪示例见 `examples/arm_ur5.py`。

## 工程实践

UR5 脚本示范末端任务和姿态正则，使用模型状态做流形积分并在 MeshCat 中显示。代码的 200 Hz 是设定的循环频率，不是实机端到端延迟实测。验证时分别检查任务误差、关节/速度边界及求解失败，不凭可视化确认足底接触或安全。

## 局限与风险

差分 IK 是局部逐步求解：不同初始构型会导致不同结果，多个软任务冲突时按权重折中，不等同严格层级。未传 Barrier 的 UR5 示例不证明避碰；模型积分不是物理执行或动力学约束验证。

## 关联页面



- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [逆运动学](../formalizations/inverse-kinematics.md) — 任务空间 IK 与 Pinocchio 几何雅可比
- [零空间控制](../concepts/null-space-control.md) — 冗余次级任务；Pink 用加权任务而非手写 $N$
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [GMR: 通用动作重定向](../methods/motion-retargeting-gmr.md) — 两者都涉及任务空间误差与差分 IK，可对照加权任务、关节限位及人体到机器人映射。
- [Manipulation](../tasks/manipulation.md) — 机械臂姿态生成可作为操作前处理，但 IK 可解不保证避碰或接触稳定。

## 参考来源

- [官方 README 与源码固定版本](https://github.com/pink-kinematics/pink/tree/2c333161fc260de93fb7be1dd8d6519d2ecc2df2)。

- [Pink 来源归档](../../sources/repos/pink-ik.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/pink-kinematics/pink)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
