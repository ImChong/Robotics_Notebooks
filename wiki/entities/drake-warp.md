---
type: entity
project_id: drake-warp
code: https://github.com/ToyotaResearchInstitute/drake-warp
status: complete
updated: 2026-12-09
tags: [simulation, dynamics, contact, cuda]
summary: "丰田研究院用 NVIDIA Warp 为 Newton 实现的刚体求解器：每步基于滞后式无旋接触场构造凸问题，支持可选 CUDA，但不提供通过 step 的梯度。"
original:
  - ../../sources/repos/toyota-research-institute-drake-warp.md
sources:
  - ../../sources/repos/toyota-research-institute-drake-warp.md
related:
  - ./paper-irrotational-contact-fields.md
  - ./newton-physics.md
  - ../methods/robot-simulation-integration.md
  - ../methods/engineering-simulation-workflow.md
---

# DrakeWarp：Newton 的 Warp 刚体接触求解器 | DrakeWarp: A Warp Rigid-Body Solver for Newton

## 一句话定义

DrakeWarp 是接在 Newton 模型和碰撞流水线之后的刚体求解器，用 Warp 实现滞后式无旋接触场，每一步求解下一时刻的广义速度。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| ICF | Irrotational Contact Fields | 无旋接触场 |
| SDF | Signed Distance Field | 有符号距离场，螺纹相互作用的几何模型之一 |
| PD | Proportional–Derivative | 关节驱动使用的比例与微分反馈 |

## 为什么重要

接触丰富的任务可能对求解器的初始状态、摩擦正则化和接触预算很敏感。开发者可在[机器人仿真集成](../methods/robot-simulation-integration.md)框架内比较替换求解器的影响，并按[工程仿真流程](../methods/engineering-simulation-workflow.md)先建立可复核的小场景，不把动画当精度证明。

## 核心机制与流程

接触法向采用 Hunt–Crossley 耗散，切向用正则化库仑摩擦，静、动摩擦系数以类 Stribeck 曲线衔接。求解同时纳入关节驱动、部分闭链约束与固定腱；Newton 输入状态的碰撞检测仍由 Newton 提供。

```mermaid
flowchart LR
  A["Newton 模型与步初状态"] --> B["CollisionPipeline 生成接触"]
  A --> C["刚体自由运动与惯性"]
  B --> D["装配滞后式接触与关节等约束"]
  C --> D
  D --> E["凸求解得到下一步速度"]
  E --> F["半隐式积分与前向运动学"]
```

## 源码运行时序图

固定提交的 README 落球循环和 `SolverDrake.step`：

```mermaid
sequenceDiagram
  participant R as 落球驱动
  participant N as Newton 碰撞管线
  participant S as SolverDrake
  participant C as ConvexSolve
  loop 每个时间步
    R->>N: collide(state_in, contacts)
    R->>S: step(state_in, state_out, control, contacts, dt)
    S->>S: dynamics.compute 与 body_pair_constraints.build
    S->>C: solve 从上一步速度热启动
    C->>C: 构造自由度约束并运行牛顿迭代
    C-->>S: 新速度与求解诊断
    S->>S: integrate_positions 与 forward_kinematics
    S-->>R: 写入 state_out 并保留 last_solve_result
    R->>R: 交换输入与输出状态
  end
```

## 工程实践与验证

- 初始提交日期 2026-12-08；仓库提示没有正式发行版。依赖清单固定 Newton **1.9.0rc1**，而 README 简称 1.9；Warp 要求 `>=1.19,<1.20`，CUDA 可选。
- 从落球与堆叠开始，再对比 Stewart 闭链和 FR3 螺母装配；后者首次需取资产。静态核对确认螺纹示例的 `test_final` 检查完成标记、搬运滑移、目标误差、站立角度和啮合深度；这不是本次复跑成绩。
- 失败求解不会自动抛出异常，需看 `last_solve_result.ls_status`；诊断数组会在下一次求解覆盖。接触超限会被丢弃并发警告，确认接触容量而非只看总耗时。

## 对比与选型

[ICF 原论文](paper-irrotational-contact-fields.md)中 Drake 的 C++ 实现可用自动微分和隐函数求解接触梯度，并扩展到可变形体；DrakeWarp 是不同的公开实现，不是将原库整体移植。固定提交只做刚体前向，拒绝梯度状态；使用分世界的稠密浮点 Cholesky，并改了静动摩擦混合等细节。不能把论文的性能、功能或参数直接当成 DrakeWarp 的验收结果。

## 局限与结论

按提交锁定求解器、依赖和材料参数，检查给定任务的穿透、滑移、迭代状态和 CPU/GPU 时间后再使用。Newton 接触约简、粒子与空间绕线腱不是该版本支持的通用功能；各世界的稠密 Hessian 也不是任意自由度规模的加速保证。

## 关联页面

- [无旋接触场论文](paper-irrotational-contact-fields.md)
- [Newton Physics](newton-physics.md)
- [机器人仿真集成](../methods/robot-simulation-integration.md)
- [工程仿真流程](../methods/engineering-simulation-workflow.md)

## 推荐继续阅读

先看原论文里的 Lagged、Similar 和 SAP 对照，再用同一步长和同一物体条件验证自己的装配接触。

## 参考来源

- [官方代码、固定提交及核对记录](../../sources/repos/toyota-research-institute-drake-warp.md)
