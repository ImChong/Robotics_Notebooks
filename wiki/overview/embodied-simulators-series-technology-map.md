---
type: overview
tags: [simulation, embodied-ai, survey, mujoco, isaac-lab, genesis, habitat, libero, robocasa, ros]
status: complete
updated: 2026-12-22
related:
  - ../entities/mujoco.md
  - ../entities/dm-control.md
  - ../entities/isaac-sim.md
  - ../entities/isaac-gym-isaac-lab.md
  - ../entities/sapien.md
  - ../entities/genesis-sim.md
  - ../entities/maniskill2.md
  - ../entities/habitat-sim.md
  - ../entities/robocasa.md
  - ../entities/libero-benchmark.md
  - ../entities/pybullet.md
  - ../entities/gazebo-sim.md
  - ../entities/coppeliasim.md
  - ../overview/sim-platforms-decade-technology-map.md
  - ../overview/robot-training-stack-layers-technology-map.md
  - ../queries/simulator-selection-guide.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/mujoco_reading_official_docs_computation_overview.md
  - ../../sources/papers/dm_control_suite.md
  - ../../sources/repos/isaac_sim_reading_docs_readme_is01.md
  - ../../sources/papers/isaac_lab_reading_arxiv_2511_04831.md
  - ../../sources/repos/sapien.md
  - ../../sources/repos/genesis_world_reading.md
  - ../../sources/papers/maniskill2_arxiv_2302_04659.md
  - ../../sources/papers/habitat_arxiv_1904_01201.md
  - ../../sources/repos/robocasa.md
  - ../../sources/papers/libero_reading_arxiv_2306_03310.md
  - ../../sources/sites/pybullet-quickstart-guide.md
  - ../../sources/repos/gazebo-sim.md
  - ../../sources/repos/coppeliasim.md
sources:
  - ../../sources/papers/mujoco_reading_official_docs_computation_overview.md
  - ../../sources/papers/dm_control_suite.md
  - ../../sources/repos/isaac_sim_reading_docs_readme_is01.md
  - ../../sources/papers/isaac_lab_reading_arxiv_2511_04831.md
  - ../../sources/repos/sapien.md
  - ../../sources/repos/genesis_world_reading.md
  - ../../sources/papers/maniskill2_arxiv_2302_04659.md
  - ../../sources/papers/habitat_arxiv_1904_01201.md
  - ../../sources/repos/robocasa.md
  - ../../sources/papers/libero_reading_arxiv_2306_03310.md
  - ../../sources/sites/pybullet-quickstart-guide.md
  - ../../sources/repos/gazebo-sim.md
  - ../../sources/repos/coppeliasim.md
  - ../../sources/blogs/wechat_embodied_simulators_series_overview_2026-09-27.md
  - ../../sources/raw/wechat_embodied_simulators_series_overview_2026-09-27.md
summary: "将十组仿真工具拆到物理、渲染、任务与评测各层，给出按接触、视觉和导航任务选择与验证组合的办法。"
---

# 具身仿真器系列 · 十大平台技术地图

## 一句话定义

仿真选型要先确定任务要测什么，再分别选择动力学、传感器、场景和评测工具。同一项操作实验可以用 MuJoCo 推进物理状态，用 LIBERO 定义任务和成功条件。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| ROS | Robot Operating System | 机器人中间件与生态 |
| GPU | Graphics Processing Unit | 并行仿真与训练算力 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |

## 为什么重要

把引擎和任务集混在一起比较，会把场景难度误当成物理精度，或把渲染开销算成策略延迟。以下沿用系列的十组分类，按一手资料拆开各组职责。平台历史另见[十年仿真平台](./sim-platforms-decade-technology-map.md)。

## 流程总览

```mermaid
flowchart LR
  Q["实验目标"] --> P["接触操作"]
  Q --> V["视觉策略"]
  Q --> N["导航"]
  P --> A["固定资产、步长和接触参数"]
  V --> B["固定镜头、分辨率和任务切分"]
  N --> C["固定场景、起点和目标"]
  A --> D["对照动作回放与接触轨迹"]
  B --> E["分测渲染耗时和任务成功率"]
  C --> F["分测到达率和路径效率"]
```

## 十组平台与任务工具

| # | 系列篇 | 平台 | Wiki 节点 | 用途与依据 |
|---|--------|------|-----------|------------|
| 01 | MuJoCo | MuJoCo / dm_control | [mujoco](../entities/mujoco.md)、[dm-control](../entities/dm-control.md) | 物理仿真与连续控制套件 · [依据1](../../sources/papers/mujoco_reading_official_docs_computation_overview.md)、[依据2](../../sources/papers/dm_control_suite.md) |
| 02 | Isaac | Isaac Sim + Lab | [isaac-sim](../entities/isaac-sim.md)、[isaac-gym-isaac-lab](../entities/isaac-gym-isaac-lab.md) | 场景与传感器仿真、并行学习环境 · [依据1](../../sources/repos/isaac_sim_reading_docs_readme_is01.md)、[依据2](../../sources/papers/isaac_lab_reading_arxiv_2511_04831.md) |
| 03 | SAPIEN | SAPIEN | [sapien](../entities/sapien.md) | 关节物体仿真与渲染 · [依据](../../sources/repos/sapien.md) |
| 04 | Genesis | Genesis | [genesis-sim](../entities/genesis-sim.md) | 多种物理求解器，按版本核对可微范围 · [依据](../../sources/repos/genesis_world_reading.md) |
| 05 | ManiSkill | ManiSkill | [maniskill2](../entities/maniskill2.md) | 操作任务、示范数据与评测 · [依据](../../sources/papers/maniskill2_arxiv_2302_04659.md) |
| 06 | Habitat | Habitat | [habitat-sim](../entities/habitat-sim.md) | 真实扫描导航 + Embodied AI · [依据](../../sources/papers/habitat_arxiv_1904_01201.md) |
| 07 | RoboCasa | RoboCasa | [robocasa](../entities/robocasa.md) | 程序化家务场景与任务 · [依据](../../sources/repos/robocasa.md) |
| 08 | LIBERO | LIBERO | [libero-benchmark](../entities/libero-benchmark.md) | 终身学习 / VLA 评测基准 · [依据](../../sources/papers/libero_reading_arxiv_2306_03310.md) |
| 09 | PyBullet | PyBullet | [pybullet](../entities/pybullet.md) | 轻量、无 GPU 快速原型 · [依据](../../sources/sites/pybullet-quickstart-guide.md) |
| 10 | 机器人仿真 | Gazebo / CoppeliaSim | [gazebo-sim](../entities/gazebo-sim.md)、[coppeliasim](../entities/coppeliasim.md) | ROS 生态与教学产线 · [依据1](../../sources/repos/gazebo-sim.md)、[依据2](../../sources/repos/coppeliasim.md) |

## 工程实践

| 目标 | 可以从哪里起步 | 固定什么再比较 |
|---|---|---|
| 接触与关节控制 | MuJoCo、PyBullet | 时间步、求解器设置、摩擦、质量和动作单位。看同一动作下接触时刻和末端轨迹 |
| 并行采样 | Isaac Lab、ManiSkill | 环境数、设备和相机配置。分报纯物理步数与含渲染的有效样本数 |
| 视觉操作 | Isaac Sim、SAPIEN、RoboCasa | 资产版本、光照、相机外参与物体初始分布 |
| 路径导航 | Habitat、Gazebo | 传感器模型、场景划分、碰撞终止与到达阈值 |
| 多任务迁移 | LIBERO | 任务顺序、演示数量、种子和旧任务复测时点 |

## 局限

各项来源的版本和硬件不同，不能直接按吞吐量给平台排序。需要可微仿真时，应先验证目标求解器、接触模型及所需参数的梯度路径。使用统一接口也需复核动作尺度、控制周期与相机坐标约定。

## 与姊妹地图的分工

| 地图 | 回答的问题 |
|------|------------|
| **本页** | 2026 主流 **十平台** 如何按任务/资源选、如何 **多平台拼管线** |
| [十年 TOP 8](./sim-platforms-decade-technology-map.md) | 2010–2023 **谁改变了学习范式**（被引与历史节点） |
| [训练栈六层](./robot-training-stack-layers-technology-map.md) | 仿真在 **全栈** 中与数据/策略/真机的分层互补 |
| [Locomotion 三选一](../queries/simulator-selection-guide.md) | MuJoCo vs Isaac Lab vs Genesis **深对比** |

## 关联页面

- [MuJoCo](../entities/mujoco.md)
- [Isaac Sim / Lab](../entities/isaac-gym-isaac-lab.md)
- [LIBERO](../entities/libero-benchmark.md)
- [仿真评测基建](../concepts/simulation-evaluation-infrastructure.md)

## 参考来源

十组入口对应的论文、官方说明与源码记录见表内链接。以下策展材料只用于保留系列目录，原文星级未独立核实。

- [sources/blogs/wechat_embodied_simulators_series_overview_2026-09-27.md](../../sources/blogs/wechat_embodied_simulators_series_overview_2026-09-27.md)
- [sources/raw/wechat_embodied_simulators_series_overview_2026-09-27.md](../../sources/raw/wechat_embodied_simulators_series_overview_2026-09-27.md)

## 推荐继续阅读

- [系列总览原文](https://mp.weixin.qq.com/s/evU4IsliLfmsb9RoYXU65A)
- [深蓝 · 十年 TOP 8 仿真平台](https://mp.weixin.qq.com/s/iaw_lWAR--AwppyMeIK4lw)
- [MuJoCo 官方文档](https://mujoco.org/)
- [Isaac Lab 文档](https://isaac-sim.github.io/IsaacLab/)
