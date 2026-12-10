---
type: entity
status: complete
project_id: repo-zju-fast-lab-eva-planner
updated: '2026-12-10'
tags:
- repo
- github
summary: ZJU-FAST-Lab/EVA-planner 的仓库级技术解析；记录其 ICRA 2021 环境自适应四旋翼局部规划栈（A* + Low-MPC + High-MPCC + ESDF）及 ROS 定时器调度流。
code: https://github.com/ZJU-FAST-Lab/EVA-planner
repository_owner: ZJU-FAST-Lab
original:
- ../../sources/repos/repo-zju-fast-lab-eva-planner.md
sources:
- ../../sources/repos/repo-zju-fast-lab-eva-planner.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/trajectory-optimization.md
---

# EVA-planner 仓库详情 | ZJU-FAST-Lab/EVA-planner

## 一句话定义

`ZJU-FAST-Lab/EVA-planner` 是 ICRA 2021 环境自适应四旋翼梯度局部规划论文的官方 ROS 实现，结合 ESDF 地图、A* 前端搜索以及双层模型预测轮廓控制（Low-MPC + High-MPCC）生成安全且环境自适应的高速局部飞行轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MPCC | Model Predictive Contouring Control | `high_mpcc_optimizer` 采用的模型预测轮廓控制，用于在追踪参考路径同时最大化进度与环境自适应避障 |
| ESDF | Euclidean Signed Distance Field | `plan_env`（`SDFMap`/`EDTEnvironment`）在线维护用于碰撞检查与梯度代价计算的距离场 |
| MPC | Model Predictive Control | 仓库多层规划架构中低层引导优化模块 `low_mpc_planner` 的基础方法 |
| UAV | Unmanned Aerial Vehicle | 仓库通过 `so3_quadrotor_simulator` 仿真的四旋翼飞行平台 |

## 为什么重要

四旋翼在未知且障碍物分布疏密变化剧烈的环境中高速飞行时，固定参数规划器容易在稀疏区过于保守或在密集区来不及避障。`EVA-planner` 将“A* + Low-MPC”前端引导与基于在线 ESDF 感知的“High-MPCC”环境自适应局部优化相结合，使规划器能根据局部环境自由度动态调节飞行速度与轮廓追踪权重，并附带完整的 `random_forest` 地图生成与 `so3_quadrotor_simulator` 仿真闭环。

## 核心机制与资料入口

核对 `README.md` 与 `src/adaptive_planner/plan_manage/` 源码，软件架构与调度机制如下：

1. **核心功能包组织（`src/adaptive_planner/`）**：
   - `plan_env`：维护在线占据栅格与距离场（`SDFMap`、`EDTEnvironment`、`raycast`）。
   - `path_searching`：包含三维前端 `Astar` 搜索、低层 `low_mpc_optimizer` 与高层 `high_mpcc_optimizer`。
   - `plan_manage`：通过 `AdaptivePlannerManager` 统一编排上述建图与规划模块，并由 `AdaptiveReplanFsm` 有限状态机及节点入口 `adaptive_planner_node` 驱动。
2. **ROS 多线程定时器状态机（`adaptive_planner_node.cpp` & `adaptive_replan_fsm.cpp`）**：`adaptive_planner_node` 启动 `ros::AsyncSpinner(4)` 并发处理四个核心定时器：
   - `low_mpc_timer_`（2.0 s 周期）：触发 `AdaptivePlannerManager::LowMpc()`，先运行 `path_finder_->search()` 得到局部参考路径，再经 `low_mpc_planner_->lowMpcOptimization()` 生成引导轨迹。
   - `safety_check_timer_`（0.05 s / 20 Hz）：调用 `planner_manager_->safeCheck()` 检测引导轨迹是否落入障碍物，一旦不安全立即重算 `LowMpc`。
   - `high_mpcc_timer_`（周期 `Ts`）：根据当前状态与前瞻时刻采样起点调用 `HighMpcc(start_state, if_adaptive_)` 在线求解环境自适应 MPCC 轨迹，接近终点（`< 0.5 m`）时重置状态。
   - `cmd_timer_`（0.01 s / 100 Hz）：插值 `high_mpcc_traj_*` 并向 `/position_cmd` 发布 `quadrotor_msgs::PositionCommand`。
3. **仿真闭环（`plan_manage/launch/simulation.launch`）**：一并拉起 `random_forest` 障碍物生成器、`pcl_render_node`（传感器点云渲染）、`so3_quadrotor_simulator` 动力学仿真与 `rviz.launch` 可视化，支持通过 RViz 3D Nav Goal（`flight_type=1`）或预设航点列表（`flight_type=2`）触发飞行。

### 项目流程

```mermaid
flowchart LR
    A["random_forest + pcl_render_node 模拟点云"] --> B["SDFMap / EDTEnvironment 更新局部 ESDF"]
    B --> C["Astar + low_mpc_optimizer 生成引导轨迹 (LowMpc)"]
    C --> D["trajSafetyCallback (20 Hz) 碰撞监测"]
    C --> E["high_mpcc_optimizer 环境自适应轨迹优化 (HighMpcc)"]
    B --> E
    E -->|"/position_cmd (100 Hz)"| F["so3_quadrotor_simulator + SO(3) 控制"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "simulation.launch"
    participant Node as "adaptive_planner_node (AsyncSpinner 4)"
    participant FSM as "AdaptiveReplanFsm"
    participant Mgr as "AdaptivePlannerManager"
    participant Sim as "so3_quadrotor_simulator"

    Launch->>Node: 启动 adaptive_planner_node 并加载 traj.yaml
    Node->>FSM: init(nh) 初始化模块并注册 4 个定时器
    Sim-->>FSM: 持续发布 /odom_world 里程计与 /pcl_render_node/cloud
    loop 2.0s 周期或安全检查失败时
        FSM->>Mgr: LowMpc(start_pt, end_pt) (Astar + low_mpc_optimizer)
        Mgr-->>FSM: 更新 low_mpc_traj_
    end
    loop Ts 周期 High-MPCC 滚动优化
        FSM->>Mgr: HighMpcc(start_state, if_adaptive_)
        Mgr-->>FSM: 返回 high_mpcc_traj_pos / vel / acc
    end
    loop 100 Hz 指令发布 (cmdCallback)
        FSM->>Sim: 发布 /position_cmd (quadrotor_msgs/PositionCommand)
    end
```

图依据：`src/adaptive_planner/plan_manage/launch/simulation.launch`、`adaptive_planner_node.cpp`、`adaptive_replan_fsm.cpp` 与 `planner_manager.cpp`。

## 工程实践

- **系统依赖与 CUDA 开关**：README 注明支持 Ubuntu 16.04/18.04/20.04 与 `ros-desktop-full`，编译前需安装 `libarmadillo-dev` 与源码编译安装 `NLopt`；`local_sensing` 默认 `ENABLE_CUDA false` 以提高跨平台兼容性（如需 GPU 深度渲染需手动改为 `true`）。
- **仿真操作提示**：先运行 `roslaunch plan_manage rviz.launch`，再运行 `roslaunch plan_manage simulation.launch`，之后在键盘按下 `G` 配合鼠标在 RViz 选择 3D Nav Goal 启动自主飞行。代码库主要面向仿真与研究原型，实机部署前须独立补全底层飞控接口、感知容错与失效安全边界测试。

## 局限

- 本页是对固定提交 `48eac1e` 的静态源码与 launch 配置核对，未配置 ROS + Armadillo + NLopt 环境执行 `catkin_make`，也未在 `so3_quadrotor_simulator` 中运行仿真飞测。
- 仓库根目录未包含 `LICENSE` 文件，使用或集成其中规划器与随仓工具包（如 `catkin_simple`、`uav_simulator` 组件）前需自行核对开源许可归属。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/ZJU-FAST-Lab/EVA-planner)
- [核对的 README](https://github.com/ZJU-FAST-Lab/EVA-planner/blob/48eac1e6d38c245fe17320de458d6a5920005771/README.md)
- [simulation.launch](https://github.com/ZJU-FAST-Lab/EVA-planner/blob/48eac1e6d38c245fe17320de458d6a5920005771/src/adaptive_planner/plan_manage/launch/simulation.launch)
- [adaptive_replan_fsm.cpp](https://github.com/ZJU-FAST-Lab/EVA-planner/blob/48eac1e6d38c245fe17320de458d6a5920005771/src/adaptive_planner/plan_manage/src/adaptive_replan_fsm.cpp)
- [planner_manager.cpp](https://github.com/ZJU-FAST-Lab/EVA-planner/blob/48eac1e6d38c245fe17320de458d6a5920005771/src/adaptive_planner/plan_manage/src/planner_manager.cpp)
- [档案与版本信息](../../sources/repos/repo-zju-fast-lab-eva-planner.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
