---
type: entity
status: complete
project_id: repo-zju-fast-lab-terrestrial-aerial-navigation
updated: '2026-12-10'
tags:
- repo
- github
summary: ZJU-FAST-Lab/Terrestrial-Aerial-Navigation 的独立仓库级详情；基于 Fast-Planner 扩展陆空双模态飞行器（TABV）导航框架，涵盖动力学 A* 搜索、非完整约束 B 样条优化、ROS 1 状态机与仿真执行链路。
code: https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation
repository_owner: ZJU-FAST-Lab
original:
- ../../sources/repos/repo-zju-fast-lab-terrestrial-aerial-navigation.md
sources:
- ../../sources/repos/repo-zju-fast-lab-terrestrial-aerial-navigation.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/robot-state-estimation-workflow.md
---

# Terrestrial-Aerial-Navigation 仓库详情 | ZJU-FAST-Lab/Terrestrial-Aerial-Navigation

## 一句话定义

`ZJU-FAST-Lab/Terrestrial-Aerial-Navigation` 是浙大 FAST-Lab 为陆空双模态飞行器（Terrestrial-Aerial Bimodal Vehicle, TABV）开源的自主导航规划框架（对应 IEEE RA-L 2022 论文），在 `Fast-Planner` 架构上扩展地面滚动与空中飞行的混合轨迹搜索与优化能力。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| TABV | Terrestrial-Aerial Bimodal Vehicle | 兼具地面滚动行驶与空中四旋翼飞行能力的双模态机器人平台 |
| FSM | Finite State Machine | `KinoReplanFSM` 管理的五状态重规划执行状态机（`INIT` 至 `EXEC_TRAJ`） |
| EDT | Euclidean Distance Transform | `EDTEnvironment` 基于 `SDFMap` 提供的碰撞安全距离场查询结构 |
| B-spline | Basis Spline | `NonUniformBspline` 与 `BsplineOptimizer` 采用的平滑局部轨迹参数化形式 |

## 为什么重要

地面滚动能耗低但受高障碍物阻挡，空中飞行跨越能力强但续航受限。该仓库给出了一套可直接编译仿真的双模态运动规划基准实现：在单一规划器内部根据地面高度阈值（`ground_judge`）统一搜索地面—空中切换路径，并在后端优化中对地面段施加非完整运动约束（`NON_HOLONOMIC`），为跨域机动控制提供工程基线。

## 核心机制与资料入口

根据提交 `b95ee316` 的工程源码，`src/` 分为核心规划栈 `src/TIE_navigation/` 与仿真套件 `src/uav_simulator/`，主运行入口由 `src/run.sh` 拉起 `plan_manage/launch/kino_replan.launch`：

1. **环境表征与前端混合搜索（`plan_env/`、`path_searching/`、`planner_manager.cpp`）**：`FastPlannerManager::initPlanModules` 初始化 `SDFMap`、`EDTEnvironment` 与 `KinodynamicAstar`（或对比基准分支 `planning_type_ == 1` 所用的几何 `Astar` 与多项式运动基元）。在默认 `planning_type_ == 0` 模式下，`kinodynamicReplan` 调用 `kino_path_finder_->search(...)` 与 `getHybridSamples(...)` 生成带地面/空中模态标签（`hybrid_motion_list`）的离散采样点。
2. **双模态后端 B 样条优化（`bspline/`、`bspline_opt/`）**：`NonUniformBspline::parameterizeToBspline` 将混合采样点参数化为三阶 B 样条；当路径包含地面滚动状态时，`planner_manager.cpp` 为 `BsplineOptimizer` 叠加 `BsplineOptimizer::NON_HOLONOMIC` 代价项并通过 `setMotionState` 传入模态序列，随后由 `reallocateTime()` 进行动力学可行性时间重分配。
3. **重规划状态机与轨迹伺服（`fast_planner_node.cpp`、`kino_replan_fsm.cpp`、`traj_server.cpp`）**：`fast_planner_node` 启动 `KinoReplanFSM`，以 100 Hz 定时器（`0.01s`）驱动状态迁移与碰撞检测，并发布 `/planning/bspline`；`traj_server` 节点订阅 `/planning/bspline` 与里程计 `/odom_world`，以 100 Hz 计算位置/速度/加速度及偏航角指令并发布 `quadrotor_msgs::PositionCommand` 到 `/position_cmd`（`launch` 中重映射为 `planning/pos_cmd`）。

### 项目流程

```mermaid
flowchart LR
    A["里程计与障碍物输入 (visual_slam/odom / depth / cloud)"] --> B["环境地图更新 (SDFMap + EDTEnvironment)"]
    C["RViz 2D Nav Goal / 预设航点 (waypoint_generator)"] --> D["重规划状态机 (KinoReplanFSM)"]
    B --> D
    D --> E["混合动力学搜索与优化 (KinodynamicAstar -> BsplineOptimizer + NON_HOLONOMIC)"]
    E --> F["发布 B 样条 (/planning/bspline)"]
    F --> G["轨迹伺服节点 (traj_server -> planning/pos_cmd)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor User as "用户 (sh src/run.sh / RViz 2D Nav Goal)"
    participant Launch as "ROS Launch (kino_replan.launch)"
    participant Node as "fast_planner_node (KinoReplanFSM)"
    participant Manager as "FastPlannerManager (planner_manager.cpp)"
    participant PathOpt as "KinodynamicAstar & BsplineOptimizer"
    participant Server as "traj_server (traj_server.cpp)"

    User->>Launch: "执行 roslaunch plan_manage kino_replan.launch"
    Launch->>Node: "启动 fast_planner_node 并加载 kino_algorithm.xml 参数"
    Launch->>Server: "启动 traj_server、waypoint_generator 与 simulator.xml"
    User->>Node: "在 RViz 发布目标触发 waypointCallback"
    Node->>Node: "execFSMCallback 定时迁移状态至 GEN_NEW_TRAJ / REPLAN_TRAJ"
    Node->>Manager: "callKinodynamicReplan -> kinodynamicReplan(...)"
    Manager->>PathOpt: "kino_path_finder_->search 并提取 getHybridSamples"
    PathOpt-->>Manager: "叠加 NON_HOLONOMIC 约束执行 BsplineOptimizeTraj 与时间重分配"
    Manager-->>Node: "更新 local_data_.position_traj_"
    Node->>Server: "发布 plan_manage::Bspline 至 /planning/bspline"
    Server->>Server: "cmdCallback 按 100Hz 评估样条并发布 planning/pos_cmd"
```

图依据：`src/run.sh`、`src/TIE_navigation/plan_manage/launch/kino_replan.launch`、`src/TIE_navigation/plan_manage/src/fast_planner_node.cpp`、`src/TIE_navigation/plan_manage/src/kino_replan_fsm.cpp`、`src/TIE_navigation/plan_manage/src/planner_manager.cpp`、`src/TIE_navigation/plan_manage/src/traj_server.cpp`。

## 工程实践

- **系统与编译依赖**：README 指出其在 Ubuntu 20.04（ROS 1 / `catkin_make`）下编译通过，需预先安装 `NLopt` 与 `libarmadillo-dev`；实体机器人硬件平台设计位于关联仓库 `ZJU-FAST-Lab/TABV-Platform`。
- **仿真器 CUDA 架构调整**：README 特别提示需按本机 NVIDIA 显卡算力修改 `src/uav_simulator/local_sensing/CMakeLists.txt` 中的 `-gencode arch=compute_75,code=sm_75` 编译参数，否则本地深度渲染节点可能无法编译或运行。
- **许可协议与源码继承**：全仓遵循 GPLv3（仓库根目录 `LICENSE` 与 `README.md` 均声明 GPLv3），代码主体衍生自 HKUST `Fast-Planner`（`plan_manage` 源码文件头保留 LGPLv3 原始版权声明）。

## 局限

本文档是对提交 `b95ee316`（完整哈希 `b95ee3169b606ead6246dde092a836918ef3ef2b`）的静态核对记录，而非编译或仿真验证报告；本次核对未在 ROS 1 环境中运行 `catkin_make`、`sh src/run.sh` 或加载物理 TABV 平台，亦不构成法律层面的许可审计结论。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation)
- [核对的 README](https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation/blob/b95ee3169b606ead6246dde092a836918ef3ef2b/README.md)
- [src/TIE_navigation/plan_manage/launch/kino_replan.launch](https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation/blob/b95ee3169b606ead6246dde092a836918ef3ef2b/src/TIE_navigation/plan_manage/launch/kino_replan.launch)
- [src/TIE_navigation/plan_manage/src/kino_replan_fsm.cpp](https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation/blob/b95ee3169b606ead6246dde092a836918ef3ef2b/src/TIE_navigation/plan_manage/src/kino_replan_fsm.cpp)
- [src/TIE_navigation/plan_manage/src/planner_manager.cpp](https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation/blob/b95ee3169b606ead6246dde092a836918ef3ef2b/src/TIE_navigation/plan_manage/src/planner_manager.cpp)
- [档案与版本信息](../../sources/repos/repo-zju-fast-lab-terrestrial-aerial-navigation.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
