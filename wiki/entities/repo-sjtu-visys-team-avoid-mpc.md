---
type: entity
status: complete
project_id: repo-sjtu-visys-team-avoid-mpc
updated: '2026-12-10'
tags:
- repo
- github
summary: SJTU-ViSYS-team/Avoid-MPC 的独立仓库级详情；梳理无地图双 KD-Tree 避障 MPC 架构、CasADi/IPOPT 共享库生成流程及 ROS1 AirSim 闭环节点链路。
code: https://github.com/SJTU-ViSYS-team/Avoid-MPC
repository_owner: SJTU-ViSYS-team
original:
- ../../sources/repos/repo-sjtu-visys-team-avoid-mpc.md
sources:
- ../../sources/repos/repo-sjtu-visys-team-avoid-mpc.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/trajectory-optimization.md
---

# Avoid-MPC 仓库详情 | SJTU-ViSYS-team/Avoid-MPC

## 一句话定义

`SJTU-ViSYS-team/Avoid-MPC` 是论文《Mapless Collision-Free Flight via MPC using Dual KD-Trees in Cluttered Environments》（IROS 2025）的官方开源实现，采用无地图双 KD-Tree 结合 CasADi 非线性 MPC 实现无人机密集障碍高速避障飞行。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MPC | Model Predictive Control | 模型预测控制，本仓库直接基于深度点云在线滚动优化无人机加速度与偏航角速率指令 |
| KD-Tree | k-Dimensional Tree | k 维空间划分树，用于从原始点云中高速检索最近障碍点与自由空间边缘 |
| NLP | Nonlinear Programming | 非线性规划问题，通过 CasADi 符号建模并编译为 C 共享库交由 IPOPT 求解 |
| IPOPT | Interior Point Optimizer | 内点法非线性优化求解器，仓内结合 MUMPS 稀疏线性求解器完成 MPC 求解 |

## 为什么重要

传统无人机自主避障通常串联“体素/ESDF 建图 -> 前端路径搜索 -> 后端 B 样条轨迹优化 -> 控制器跟踪”的多级流水线，容易受累积建图漂移与重规划延迟制约。Avoid-MPC 省去显式 3D 建图模块，通过 **Obstacle KD-Tree**（提供最近障碍点约束）与 **Edge KD-Tree**（提供避开局部极小值的热启动初值）直接耦合到 MPC 求解器，形成紧凑的无地图实时避障方案。

## 核心机制与资料入口

仓库默认分支为 `main`，采用 MIT 协议开源，核心代码位于 `roswrapper/ros/src/avoid_mpc/`：

1. **CasADi 符号建模与 C 代码生成（`tools/mpc_obstacle_casadi.py`）**：
   - `high_lvl_mpc` 定义 10 维状态向量（位置 $p_{xyz}$、偏航角 $\psi$、速度 $v_{xyz}$、加速度 $a_{xyz}$）与 4 维控制输入（指令加速度 $a_{cmd,xyz}$ 与偏航角速率 $\dot{\psi}$），可选开启气动阻力项。
   - 参数向量 $P$ 依次拼接初始状态、$N$ 步参考轨迹、每步最近 `nearest_point_count`（默认 3）个障碍点坐标、目标点、权重矩阵以及无人机安全半径。运行该脚本会编译生成 C++ 运行时加载的 `.so` 共享库（如 `mpc_obstacle_v2.so`）。
2. **双 KD-Tree 与 ROS 状态机控制（`src/`）**：
   - `mpc_obstacle_avoidance_node.cpp` 初始化节点并构建 `AvoidanceStateMachine`，串联 `ParameterManager`、`FrameKDMap`（基于 `nanoflann_two.hpp` 与 `kd_tree_two.h` 维护双 KD 树）、`COGFilter` 与 `ObstacleAvoidanceMPC`（`HighLvlMpc.cpp`）。
   - `ObstacleAvoidanceMPC` 加载 `.so` 文件创建两个 IPOPT `casadi::nlpsol` 实例（开启 `warm_start_init_point`，`max_iter=10`），在仿真或实机循环中不断用 KD-Tree 检索出的最近障碍点更新 NLP 参数并求解。
3. **AirSim 仿真集成（`launch/mpc_obstacle_avoidance_sim.launch`、`roswrapper/AirLib`）**：
   - 同时启动 `airsim_node`（订阅/发布深度图 `/airsim_node/drone_1/front_center/DepthPlanar`）、`betaflight_ctrl/bfctrl_node`（提供 `/bfctrl/local_odom` 并接收 `/bfctrl/cmd`）及 `mpc_obstacle_avoidance_node` 与可选 RViz、rosbag 录制节点。

### 构建与避障控制流程

```mermaid
flowchart LR
    A["tools/mpc_obstacle_casadi.py 生成 .so 动态库"] --> B["catkin build 构建 avoid_mpc 与 AirSim roswrapper"]
    B --> C["DepthPlanar 深度点云 + /bfctrl/local_odom"]
    C --> D["FrameKDMap 构建双 KD-Tree (Obstacle + Edge)"]
    D --> E["HighLvlMpc (CasADi + IPOPT 热启动求解)"]
    E --> F["输出 /bfctrl/cmd 驱动无人机避障"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "mpc_obstacle_avoidance_sim.launch"
    participant AirSim as "airsim_node & bfctrl_node"
    participant Node as "mpc_obstacle_avoidance_node.cpp"
    participant FSM as "AvoidanceStateMachine & FrameKDMap"
    participant MPC as "ObstacleAvoidanceMPC (CasADi/IPOPT)"

    Launch->>AirSim: 启动 AirSim 桥接与 bfctrl 底层控制节点
    Launch->>Node: 启动 ROS 节点并加载 mpc_parameters.yaml
    Node->>FSM: SetupMPC() & SetupROS()
    FSM->>MPC: 加载 mpc_obstacle_v2.so 初始化 nlpsol("solve", "ipopt")
    loop 控制周期 con_dt (0.033s)
        AirSim-->>FSM: 输入 /bfctrl/local_odom 与 DepthPlanar 深度图
        FSM->>FSM: GetInitPath() 并通过双 KD-Tree 查询最近障碍点
        FSM->>MPC: 传入参数向量 P 求解 NLP (warm_start)
        MPC-->>FSM: 返回最优加速度与偏航指令
        FSM-->>AirSim: 发布 /bfctrl/cmd 驱动无人机飞行
    end
```

> 图依据：`roswrapper/ros/src/avoid_mpc/launch/mpc_obstacle_avoidance_sim.launch`、`src/mpc_obstacle_avoidance_node.cpp`、`src/AvoidanceStateMachine.cpp`、`src/HighLvlMpc.cpp` 与 `tools/mpc_obstacle_casadi.py` 源码。

## 工程实践

- **构建顺序不可颠倒**：必须先按 README 编译安装带 IPOPT 与 MUMPS 的 CasADi `3.6.4`（供 C++ `FindCasadi.cmake` 链接），再在 `roswrapper/ros` 中执行 `catkin build`，最后运行 `python3 tools/mpc_obstacle_casadi.py` 生成 C++ 节点所需的共享库 `.so` 文件。
- **参数与安全边界**：`HighLvlMpc.cpp` 与 `mpc_obstacle_casadi.py` 中的加速度限幅（`aMinZ`、`aMaxZ`、`aMaxXy`）、无人机碰撞半径（`droneRadius`）及 `mpc_parameters.yaml` 中的 `safetyDistance` 直接决定避障安全裕度，迁移至实机平台前需按机架动力学重新标定 `taus` 与 `gains`。

## 局限

本文档是对上游提交 `04717780ba` 的静态源码与配置文件核对，并非仿真或实飞复现报告。尚未编译 CasADi 3.6.4、`avoid_mpc` 功能包或运行 Zenodo 上的 AirSim 仿真环境，也未实测论文声称的 12 m/s（仿真）与 6 m/s（实机）飞行速度指标。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/SJTU-ViSYS-team/Avoid-MPC)
- [核对的 README](https://github.com/SJTU-ViSYS-team/Avoid-MPC/blob/04717780ba6f2a0d5f4daaec4d75290e29d627a8/README.md)
- [仿真启动文件 mpc_obstacle_avoidance_sim.launch](https://github.com/SJTU-ViSYS-team/Avoid-MPC/blob/04717780ba6f2a0d5f4daaec4d75290e29d627a8/roswrapper/ros/src/avoid_mpc/launch/mpc_obstacle_avoidance_sim.launch)
- [状态机实现 AvoidanceStateMachine.cpp](https://github.com/SJTU-ViSYS-team/Avoid-MPC/blob/04717780ba6f2a0d5f4daaec4d75290e29d627a8/roswrapper/ros/src/avoid_mpc/src/AvoidanceStateMachine.cpp)
- [CasADi 代码生成脚本 mpc_obstacle_casadi.py](https://github.com/SJTU-ViSYS-team/Avoid-MPC/blob/04717780ba6f2a0d5f4daaec4d75290e29d627a8/roswrapper/ros/src/avoid_mpc/tools/mpc_obstacle_casadi.py)
- [档案与版本信息](../../sources/repos/repo-sjtu-visys-team-avoid-mpc.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
