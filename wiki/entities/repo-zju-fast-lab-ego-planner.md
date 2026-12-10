---
type: entity
status: complete
project_id: repo-zju-fast-lab-ego-planner
updated: '2026-12-10'
tags:
- repo
- github
summary: ZJU-FAST-Lab/ego-planner 的独立仓库级详情；无需构建 ESDF 的四旋翼梯度局部轨迹规划器（RA-L 官方实现），集成占有栅格建图、L-BFGS B 样条优化、状态机与无人机仿真器。
code: https://github.com/ZJU-FAST-Lab/ego-planner
repository_owner: ZJU-FAST-Lab
original:
- ../../sources/repos/repo-zju-fast-lab-ego-planner.md
sources:
- ../../sources/repos/repo-zju-fast-lab-ego-planner.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/trajectory-optimization.md
- ./ego-planner-swarm.md
---

# ego-planner 仓库详情 | ZJU-FAST-Lab/ego-planner

## 一句话定义

`ZJU-FAST-Lab/ego-planner` 是浙江大学 FAST 实验室开源的免欧氏有符号距离场（ESDF-free）四旋翼无人机局部轨迹规划器（RA-L 论文官方实现），通过将障碍物避碰梯度仅按需投影到轨迹段，以毫秒级计算完成实时平滑避障重规划，并随仓附带完整 ROS 1 无人机仿真套件。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| ESDF | Euclidean Signed Distance Field | 欧氏有符号距离场；EGO-Planner 跳过全局 ESDF 维护以大幅降低建图与规划开销 |
| FSM | Finite State Machine | `EGOReplanFSM` 类实现的飞行任务重规划有限状态机 |
| L-BFGS | Limited-memory Broyden-Fletcher-Goldfarb-Shanno | 通过头文件库 `LBFGS-Lite`（`lbfgs.hpp`）求解无约束 B 样条控制点优化的拟牛顿法 |
| UAV | Unmanned Aerial Vehicle | 四旋翼无人机；仓库 `src/uav_simulator/` 提供独立闭环仿真环境 |

## 为什么重要

传统无人机梯度规划器（如 Fast-Planner）需要在局部滑窗内实时更新三维 ESDF 体积，占据大量计算耗时。EGO-Planner 将几何引导路径（无碰撞 A* 采样点与障碍物表面向量配对）直接构造为排斥梯度项融入均匀 B 样条平滑优化中，在毫秒级完成单次重规划。记录该仓库同时需注意其与后续演进项目 [`ego-planner-swarm`](ego-planner-swarm.md) 的版本与 ROS 2 支持边界。

## 核心机制与资料入口

仓库（ROS 1 `catkin` 工程）分为规划器本体 `src/planner/` 与仿真工具链 `src/uav_simulator/` 两大树：

- **环境地图（`plan_env`）**：`GridMap` 结合光线投射（`raycast.cpp`）仅维护局部占有栅格及膨胀边界，不计算 ESDF。
- **前端搜索与 B 样条后端优化（`path_searching`、`bspline_opt`）**：`DynAStar` / `AStar` 在必要时搜索避障参考路径；`BsplineOptimizer` 与 `UniformBspline` 借助 `LBFGS-Lite`（`lbfgs.hpp`）联合优化轨迹平滑性、动力学可行性（速度/加速度/加加速度限制）与障碍排斥代价。
- **规划管理与有限状态机（`plan_manage`）**：`ego_planner_node.cpp` 创建 `EGOReplanFSM` 并调用 `init(nh)`，初始化 `PlanningVisualization` 与 `EGOPlannerManager::initPlanModules()`，挂载 10 ms 周期状态机定时器 `execFSMCallback` 与 50 ms 碰撞检查定时器 `checkCollisionCallback`，订阅 `/odom_world` 与航点目标并发布 `/planning/bspline`；`traj_server` 订阅 B 样条消息并周期采样输出控制指令 `planning/pos_cmd`。

### 项目流程

```mermaid
flowchart LR
    Sens["深度图 / 点云 + /odom_world"] -->|"plan_env (GridMap + raycast)"| Map["占有栅格地图 (无 ESDF)"]
    Map -->|"EGOReplanFSM + EGOPlannerManager"| Opt["reboundReplan() + BsplineOptimizer (A* + L-BFGS)"]
    Opt -->|"发布 /planning/bspline"| Srv["traj_server -> planning/pos_cmd"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "simple_run.launch"
    participant Node as "ego_planner_node (ego_planner_node.cpp)"
    participant FSM as "EGOReplanFSM (ego_replan_fsm.cpp)"
    participant Mgr as "EGOPlannerManager (planner_manager.cpp)"
    participant Srv as "traj_server"

    Launch->>Node: 加载 advanced_param.xml 并启动节点
    Launch->>Srv: 启动轨迹采样服务器并重映射 /position_cmd
    Node->>FSM: init(nh) 注册定时器和话题订阅
    FSM->>Mgr: initPlanModules() 初始化 GridMap 与 BsplineOptimizer
    FSM->>FSM: 订阅 /odom_world 与 /waypoint_generator/waypoints
    loop execFSMCallback (10ms) & checkCollisionCallback (50ms)
        FSM->>Mgr: 触发 reboundReplan(start_pt, start_vel, local_target_pt, ...)
        Mgr->>Mgr: 生成多项式初始轨迹并调用 B 样条 L-BFGS 碰撞重规划
        Mgr-->>FSM: 返回优化后局部 B 样条控制点
        FSM->>Srv: 发布 /planning/bspline 消息
        Srv->>Srv: 按前瞻时间采样输出位置/速度/加速度指令
    end
```

*图依据：`src/planner/plan_manage/launch/simple_run.launch`、`ego_planner_node.cpp`、`ego_replan_fsm.cpp` 与 `planner_manager.cpp`。*

## 工程实践

- **系统依赖与演进选型**：`uav_simulator` 编译依赖 `libarmadillo-dev`；`README.md` 明确指出后续维护的 `ZJU-FAST-Lab/ego-planner-swarm` 更加安全鲁棒（单机可将 `drone_id` 设为 `0`），且 ROS 2 版本也托管于 `ego-planner-swarm` 的 `ros2_version` 分支。
- **传感器话题互斥配置**：`simple_run.launch` 与 `advanced_param.xml` 中注释强调，使用深度相机话题（`camera_pose_topic` + `depth_topic`）与直接输入点云话题（`cloud_topic`）二者选一设置，避免重复建图冲突。
- **实机飞行与硬件安全**：仓库附带的 `modified_realsense2_camera.zip` 与仿真参数不能替代真实无人机飞控限幅、急停保护与外场空域安全核查。

## 局限

- 本页基于固定提交 `bfda51284c8c` 的启动配置与核心规划模块 C++ 源码静态核对，未在本环境编译 `catkin_make` 或运行 `simple_run.launch` 仿真验证规划耗时。
- 仓库以 GPL-3.0 许可证发布（其中内嵌单文件 `LBFGS-Lite` 等第三方源码），商业集成或二次闭源分发前需遵守 GPLv3 传染性条款要求。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)
- [独立关联资料](ego-planner-swarm.md)

## 参考来源

- [上游 GitHub](https://github.com/ZJU-FAST-Lab/ego-planner)
- [核对的 README](https://github.com/ZJU-FAST-Lab/ego-planner/blob/bfda51284c8c1b476043255a8145ef925a3778a5/README.md)
- [ego_planner_node.cpp](https://github.com/ZJU-FAST-Lab/ego-planner/blob/bfda51284c8c1b476043255a8145ef925a3778a5/src/planner/plan_manage/src/ego_planner_node.cpp)
- [ego_replan_fsm.cpp](https://github.com/ZJU-FAST-Lab/ego-planner/blob/bfda51284c8c1b476043255a8145ef925a3778a5/src/planner/plan_manage/src/ego_replan_fsm.cpp)
- [planner_manager.cpp](https://github.com/ZJU-FAST-Lab/ego-planner/blob/bfda51284c8c1b476043255a8145ef925a3778a5/src/planner/plan_manage/src/planner_manager.cpp)
- [档案与版本信息](../../sources/repos/repo-zju-fast-lab-ego-planner.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
