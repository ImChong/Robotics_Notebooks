---
type: entity
project_id: mujoco-robot-lab
code: https://github.com/Everloom-129/mujoco-robot-lab
repository_owner: Everloom-129
project: https://huggingface.co/spaces/Everloom/mujoco-robot-lab
tags: [repo, mujoco, simulation, assembly, contact, rendering]
status: complete
updated: 2026-12-30
summary: "以程序化资产构建MuJoCo实验室并用经典笛卡尔IK驱动接触式装配，精细任务以几何与接触验收；作者48次扰动试验，非真机。"
original: ../../sources/repos/mujoco-robot-lab.md
sources:
  - ../../sources/repos/mujoco-robot-lab.md
related:
  - ./mujoco.md
  - ../methods/robot-simulation-integration.md
  - ../methods/robot-model-description-workflow.md
---

# mujoco-robot-lab：程序化高保真机器人装配实验室

[代码](https://github.com/Everloom-129/mujoco-robot-lab) · [演示](https://huggingface.co/spaces/Everloom/mujoco-robot-lab)

## 一句话定义

将程序化建模资产、Menagerie机器人、经典末端控制和物理接触式工序组合在一个MuJoCo实验室中，并从同一仿真记录进行离线或实时渲染。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| IK | Inverse Kinematics | 逆运动学 |
| DLS | Damped Least Squares | 阻尼最小二乘 |
| MJCF | MuJoCo XML format | MuJoCo 模型描述 |

## 为什么重要

装配演示不仅要看画面，还应检查几何到位及释放状态，尤其是初态不能误判成功。视觉网格与碰撞代理应明确分离。

## 核心机制

1. 资产builder由同一代码生成网格/材质、碰撞原语、关节/质量/site，导出 Blender 与 MJCF。
2. Scene与Lab合并一个MuJoCo模型，物理1ms（1000Hz），任务控制4ms（250Hz，4个substeps），通过DLS IK与位置执行器进行笛卡尔运动。初始化设置qpos，任务过程中由接触移动被操作零件。
3. 七个job含五项搬运装配及gantry/printer；利用仿真真实位姿直接计算目标，末端最小jerk路径、抓取偏移测量、插入误差修正，非学习策略。
4. 每个job自带终态检查，GPU例要求深度/横向/倾角误差和释放；模拟记录与Blender Cycles/Filament渲染解耦。

```mermaid
flowchart LR
  B["程序化资产"] --> S["MjSpec 与实验室"]
  T["任务生成器 250Hz"] --> I["DLS IK / 位置执行器"]
  I --> S
  S --> O["物理 1000Hz / 接触反馈"]
  O --> T
  O --> C["几何成功检查"]
  O --> R["qpos记录 / 渲染"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant L as Lab.sim
  participant S as Sim.run
  participant J as Task generator
  participant A as Arm.command
  L->>S: compile model / initialize jobs
  loop control 4 ms
    S->>J: next()
    J->>A: Cartesian goal
    A->>A: DLS and rate-limited ctrl
    S->>S: four mj_step at 1 ms
    S->>S: record probes
  end
  S->>J: check final outcome
```

## 评测与对比

作者48次道具平移±8mm、yaw±4°扰动，GPU、DIMM、USB-C、motor各48/48，tray46/48；仅五项、22秒仿真。9950X3D上22s仿真16s，261DoF，非训练吞吐；4K渲染一帧RTX5090约15s。未独立复现。

## 工程实践

原始seated函数同时限制深度绝对值、横向与倾角误差，测试初始状态不成功；GPU另要求释放后接触力阈值。43 Python AST及8条原始纯数学函数断言通过，未运行MuJoCo/Blender完整环境。MIT代码与生成资产，机器人/字体/Blender独立许可。

## 局限与风险

无感知，直接读取仿真位姿；简化摩擦、软体、轮与夹爪模型；资源较重，编译峰值10GB内存、4K Cycles每worker15GB显存。仅仿真接触任务，不能推断真机装配可靠性。

## 关联页面

- [MuJoCo](./mujoco.md)
- [机器人仿真集成](../methods/robot-simulation-integration.md)
- [机器人模型描述工作流](../methods/robot-model-description-workflow.md)

## 参考来源

- [原始仓库与程序核对](../../sources/repos/mujoco-robot-lab.md)

## 推荐继续阅读

从小规模独立装配场景复核初态、释放及最终姿态阈值，再扩展至多机器人并行空间；不要把渲染质量当作物理验证。
