---
type: entity
status: complete
project_id: repo-ethz-asl-mav-voxblox-planning
updated: '2026-12-10'
tags:
- repo
- github
summary: ethz-asl/mav_voxblox_planning 的仓库级技术档案；基于 Voxblox ESDF 地图与 LOCO 连续时间轨迹优化的微型飞行器全局与局部规划 ROS 工具集。
code: https://github.com/ethz-asl/mav_voxblox_planning
repository_owner: ethz-asl
original:
- ../../sources/repos/repo-ethz-asl-mav-voxblox-planning.md
sources:
- ../../sources/repos/repo-ethz-asl-mav-voxblox-planning.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/trajectory-optimization.md
---

# mav_voxblox_planning 仓库详情 | ethz-asl/mav_voxblox_planning

## 一句话定义

`ethz-asl/mav_voxblox_planning` 是面向微型飞行器（MAV）的 ROS 规划工具集，以 Voxblox 构建的增量式三维有符号距离场（ESDF/TSDF）为地图表示，统一集成全局采样/骨架规划、路径平滑与连续时间局部轨迹重规划。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MAV | Micro Aerial Vehicle | 微型飞行器，仓库针对多旋翼（如 Firefly）提供动力学可行轨迹规划 |
| ESDF | Euclidean Signed Distance Field | 欧氏有符号距离场，用于向碰撞代价与梯度优化器提供连续障碍物距离查询 |
| TSDF | Truncated Signed Distance Field | 截断有符号距离场，由传感器深度点云增量融合成体素地图并用于构造 ESDF |
| LOCO | Local Continuous Optimization | 基于连续时间多项式样条的局部避障轨迹优化算法（依赖 Ceres 求解器） |

## 为什么重要

无人机在未知或杂乱三维室内外环境中飞行时，需要建图、全局拓扑搜索与高频在线避障轨迹生成的紧密耦合。`mav_voxblox_planning` 是 ETH ASL 实验室围绕 Voxblox（IROS 2017）、LOCO（IROS 2016 / RA-L 2018）与稀疏三维骨架（IROS 2018）系列论文沉淀出的完整 ROS 工程栈，在学术界与工程界被广泛作为无人机三维避障与基准对比参考。

## 核心机制与资料入口

`mav_voxblox_planning` 为 Catkin 元包（metapackage），包含以下职责明确的子包：
1. **局部在线重规划（`mav_local_planner` / `voxblox_loco_planner` / `loco_planner`）**：`loco_planner` 基于 `ceres_catkin` 与 `mav_trajectory_generation` 实现任意距离梯度场下的连续时间多项式轨迹优化；`mav_local_planner_node` 实例化 `MavLocalPlanner`，内部维护 `voxblox::EsdfServer`（`esdf_server_`）、`VoxbloxLocoPlanner`（`loco_planner_`）与独立线程队列（`planning_spinner_`、`command_publishing_spinner_`），订阅里程计与 `waypoint`/`waypoint_list` 后周期性触发局部重规划并发布 `MultiDOFJointTrajectory` 指令。
2. **全局规划与骨架拓扑（`voxblox_rrt_planner` / `voxblox_skeleton` / `voxblox_skeleton_planner`）**：`voxblox_rrt_planner` 通过 OMPL 接口在 ESDF 地图上执行 RRT*、RRT Connect、BIT*、PRM 等采样规划；骨架子包从 ESDF 提取稀疏三维拓扑图用于快速全局引导。
3. **路径平滑、基准测试与交互插件（`mav_path_smoothing` / `mav_planning_benchmark` / `mav_planning_rviz`）**：提供速度斜坡（velocity ramp）、碰撞点插值多项式及 LOCO 平滑器；`mav_planning_rviz` 提供可拖拽起终点的 RViz 规划面板；`mav_planning_benchmark` 用于全局与局部规划器的随机地图基准对比。

### 项目流程

```mermaid
flowchart LR
    Depth["深度点云 (vi_sensor / pointcloud)"] --> Voxblox["voxblox_node (esdf_server)"]
    Voxblox -->|TSDF / ESDF 地图| Global["全局规划 (voxblox_rrt_planner / skeleton)"]
    Global --> Waypoints["航点序列 (waypoint_list)"]
    Voxblox -->|ESDF 距离与梯度| Local["mav_local_planner_node"]
    Waypoints --> Local
    Odom["里程计 (odometry)"] --> Local
    Local --> Smooth["路径平滑与 LOCO 优化 (voxblox_loco_planner)"]
    Smooth --> Cmd["MultiDOFJointTrajectory 控制指令"]
    Cmd --> Ctrl["飞行控制器 / RotorS 仿真"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "ROS Launch (firefly_mapping_planning.launch)"
    participant Vox as "建图节点 (voxblox_ros / esdf_server)"
    participant Node as "局部规划节点 (mav_local_planner_node)"
    participant Planner as "局部规划核心 (MavLocalPlanner / loco_planner_)"
    participant Ctrl as "控制器 (mav_nonlinear_mpc / RotorS)"

    Launch->>Vox: "启动 esdf_server 订阅深度点云并输出 tsdf_map / esdf_map"
    Launch->>Node: "启动 main() 并初始化 MavLocalPlanner(nh, nh_private)"
    Node->>Planner: "绑定 esdf_server_ 指针至 loco_planner_ 与 goal_selector_"
    loop "在线飞行与重规划周期 (replan_dt / command_publishing_dt)"
        Vox-->>Planner: "更新本地 TSDF/ESDF 地图切片与距离场"
        Node-->>Planner: "odometryCallback 与 waypointCallback 注入当前位姿与目标"
        Planner->>Planner: "在 planning_queue_ 执行局部轨迹优化 (LOCO / smoother)"
        Planner-->>Ctrl: "command_pub_ 发布 MultiDOFJointTrajectory 轨迹指令"
    end
```

图依据：基于提交 `a90260b` 下的 `mav_local_planner/src/mav_local_planner_node.cpp`、`mav_local_planner/src/mav_local_planner.cpp` 与 `mav_local_planner/launch/firefly_mapping_planning.launch` 整理。

## 工程实践

- **构建与依赖管理**：仓库为 ROS1 Catkin 工作空间设计（README 注明面向 Ubuntu 16.04 与 ROS Kinetic 及以上，需 `catkin_tools`、`wstool`、`libyaml-cpp-dev`、`protobuf-compiler` 等），需通过 `install/install_https.rosinstall`（或 `install_ssh.rosinstall`）拉取 `voxblox`、`mav_trajectory_generation`、`ceres_catkin` 等上游依赖后执行 `catkin build mav_voxblox_planning`。
- **关键运行参数**：在 `firefly_mapping_planning.launch` 中，`tsdf_voxel_size` 默认 `0.20`、`esdf_max_distance_m` 为 `2.0`、`robot_radius` 为 `0.6`、`replan_dt` 与 `command_publishing_dt` 为 `0.25` 秒、`v_max` 与 `a_max` 均设为 `2.0`，且需搭配 `mav_nonlinear_mpc`、`mav_lowlevel_attitude_controller` 或 RotorS 仿真器完成底层控制。
- **RViz 与仿真联调**：可通过 `mav_planning_rviz` 插件在 RViz 中拖拽起终点向全局规划器或 `mav_local_planner` 发送目标点。

## 局限

- 本页是对固定提交 `a90260baaa07cd046847d7a237ab17e2947dbce7` 的静态源码与文档核对，未配置 ROS1/Catkin 环境、拉取 rosinstall 外部仓库或执行 RotorS 飞行仿真。
- 代码库基于 ROS1（Kinetic/Melodic 时代 `package.xml` format 2 与 `roscpp` API），在现代 ROS 2 或新版 Ubuntu 环境下迁移需额外适配依赖版本（如 `ceres_catkin`、OMPL 与 Eigen）。
- 各子包声明 BSD-3-Clause 许可，实际部署前须核查 `rosinstall` 引入的第三方库许可及传感器帧率/里程计延迟对避障安全裕度（`traversability_radius`）的影响。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/ethz-asl/mav_voxblox_planning)
- [核对的 README](https://github.com/ethz-asl/mav_voxblox_planning/blob/a90260baaa07cd046847d7a237ab17e2947dbce7/README.md)
- [局部规划节点源码](https://github.com/ethz-asl/mav_voxblox_planning/blob/a90260baaa07cd046847d7a237ab17e2947dbce7/mav_local_planner/src/mav_local_planner_node.cpp)
- [典型 Launch 配置](https://github.com/ethz-asl/mav_voxblox_planning/blob/a90260baaa07cd046847d7a237ab17e2947dbce7/mav_local_planner/launch/firefly_mapping_planning.launch)
- [档案与版本信息](../../sources/repos/repo-ethz-asl-mav-voxblox-planning.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
