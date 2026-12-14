---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, linux-foundation]
status: complete
updated: 2026-12-14
summary: "Mink：直接利用MuJoCo模型构建微分逆运动学，将末端位姿、质心和姿态任务转为带速度与配置限制的二次规划；它减少模型转换成本，适合在仿真控制或动作重定向中快速迭代任务权重。"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../entities/mjbatch.md
  - ../queries/hmi-opensource-projects-coverage.md
  - ../formalizations/inverse-kinematics.md
original:
  - ../../sources/repos/mink-ik-primary-audit-20261208.md
sources:
  - ../../sources/repos/mink-ik-v130-pinned.md
  - ../../sources/repos/mink-ik-primary-audit-20261208.md
  - ../../sources/repos/mink-ik.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# Mink

[Mink](https://github.com/kevinzakka/mink) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

直接利用MuJoCo模型构建微分逆运动学，将末端位姿、质心和姿态任务转为带速度与配置限制的二次规划；它减少模型转换成本，适合在仿真控制或动作重定向中快速迭代任务权重。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机部署主线 |
| RL | Reinforcement Learning | 训练与评测常用框架 |
| API | Application Programming Interface | 仿真/中间件编程接口 |
| SDK | Software Development Kit | 真机与工具链开发套件 |

## 为什么重要

同一 MuJoCo 构型可以叠加末端位姿、姿态和质心等目标，并把关节或避碰边界放到同一次求解。这样可在不更换动力学模型的情况下测试人形重定向、双臂协调与本地遥操的目标映射。

## 核心原理

- **任务**构成加权最小二乘目标；配置、速度和几何避碰限制构成不等式。硬等式不能牺牲；`Elastic` 以 L1 罚项允许目标让步。
- **求解**以当前 `Configuration` 组装局部二次规划。默认配置限制和调用者传入的限制需要区分；例如传入自定义列表时要按任务确认所需限制仍在列表中。
- **执行**每步先用 `solve_ik` 取得切空间速度，再按 `dt` 调用 `integrate_inplace` 得到下一构型。该结果是运动学参考，不是关节力矩。

## 工程实践

先从上游 Panda 的单末端 `FrameTask` 加 `PostureTask` 示例检查目标坐标系、不同任务的权重、控制周期和求解器选择，再引入速度与几何避碰约束。遇到硬约束无可行解应处理 `NoSolutionFound`；改用软约束时应明确哪些目标允许违反。

## 局限与风险

局部线性化不能保证全局可达、避障路径或真机接触稳定性。浮动基座、物理接触与低层控制要分别核验；求解出的速度也不是执行器已经实现的运动。

## 源码运行时序图

入口：`uv run examples/arm_ur5e.py`（或用户控制循环周期调用 `mink.solve_ik` 与 `configuration.integrate_inplace`）。

```mermaid
sequenceDiagram
    autonumber
    participant App as examples/arm_ur5e.py 主循环
    participant Cfg as src/mink/configuration.py Configuration
    participant Task as src/mink/tasks/frame_task.py 任务集
    participant IK as src/mink/solve_ik.py solve_ik
    participant QP as qpsolvers.solve_problem

    App->>Cfg: Configuration(model) 并 update_from_keyframe("home")
    Cfg->>Cfg: update() 调用 mujoco.mj_kinematics 与 mj_comPos
    App->>Task: 初始化 FrameTask / PostureTask 与 limits
    loop viewer.is_running()
        App->>Task: end_effector_task.set_target(T_wt)
        App->>IK: solve_ik(configuration, tasks, dt, solver, limits)
        IK->>Cfg: check_limits(safety_break)
        IK->>Task: _compute_qp_objective 调用 compute_qp_residual 组装 H, c
        IK->>IK: _compute_qp_inequalities 遍历 limit.compute_qp_inequalities 组装 G, h
        IK->>IK: _compute_qp_equalities 组装硬约束与 Elastic _penalized_rows
        IK->>QP: solve_problem(problem, solver=solver)
        opt Elastic 约束乘子超界
            IK->>QP: _soften(problem, rho) 后二次 solve_problem
        end
        QP-->>IK: result.x (delta_q)
        IK-->>App: vel = delta_q / dt
        App->>Cfg: integrate_inplace(vel, dt)
        Cfg->>Cfg: mujoco.mj_integratePos 并 update() 刷新正运动学
    end
```

图依据：`kevinzakka/mink`（`main` 分支）实际核读 `README.md`、`examples/arm_ur5e.py`、`src/mink/configuration.py`、`src/mink/solve_ik.py` 与 `src/mink/tasks/frame_task.py`；未运行本地仿真。

## 1.3.0 固定提交：Panda 示例

[固定源码核对](../../sources/repos/mink-ik-v130-pinned.md)记录的 `ab45779` 在项目元数据中标为 1.3.0；既有 1.4.0 时序保留，不混用版本。该 Panda 示例读取 mocap 目标后做若干次 IK 内迭代：加权任务与阻尼形成目标，limits 与 constraints 分别形成不等式和等式；求得切空间增量后除以步长返回速度，再由调用方积分。最后由外层写控制值并推进 MuJoCo，不是 IK 函数直接发电机指令。默认配置限位不等于碰撞与速度限位都已启用。

```mermaid
sequenceDiagram
    participant E as arm_panda.py
    participant I as solve_ik
    participant Q as qpsolvers
    participant M as MuJoCo
    E->>I: 传配置、任务与 dt
    I->>Q: 组装并求解切空间增量
    Q-->>I: Delta q 或报告失败
    I-->>E: Delta q 除以 dt
    E->>E: 积分并检查末端残差
    E->>M: 外层更新 ctrl 并步进
```

## 关联页面

- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [逆运动学](../formalizations/inverse-kinematics.md) — 数值 IK / DLS / 零空间基本功
- [mjbatch](./mjbatch.md) — 同作者 MuJoCo CPU 批量并行库
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [Robot Motion Retargeting Workflow · 机器人动作重定向流程](../methods/robot-motion-retargeting-workflow.md)：了解利用微分逆运动学与约束优化将参考动作映射到目标机器人关节空间的流程。
- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：对照将逆运动学求解出的可行轨迹衔接至人形全身实时控制与动作跟踪的方法。

## 参考来源

- [一手资料核对记录](../../sources/repos/mink-ik-primary-audit-20261208.md)

- [Mink 来源归档](../../sources/repos/mink-ik.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/kevinzakka/mink)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
