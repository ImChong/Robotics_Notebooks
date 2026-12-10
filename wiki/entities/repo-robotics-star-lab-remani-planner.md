---
type: entity
status: complete
project_id: repo-robotics-star-lab-remani-planner
updated: '2026-12-10'
tags:
- repo
- github
summary: Robotics-STAR-Lab/REMANI-Planner 的独立仓库级详情；ICRA 2024 面向移动操作臂的实时全身环境自适应搜索与时空轨迹优化规划框架。
code: https://github.com/Robotics-STAR-Lab/REMANI-Planner
repository_owner: Robotics-STAR-Lab
original:
- ../../sources/repos/repo-robotics-star-lab-remani-planner.md
sources:
- ../../sources/repos/repo-robotics-star-lab-remani-planner.md
related:
- ../methods/imitation-learning.md
- ../methods/robotic-manipulation-systems.md
---

# REMANI-Planner 仓库详情 | Robotics-STAR-Lab/REMANI-Planner

## 一句话定义

`Robotics-STAR-Lab/REMANI-Planner` 是 ICRA 2024 论文《Real-time Whole-body Motion Planning for Mobile Manipulators Using Environment-adaptive Search and Spatial-temporal Optimization》的官方 ROS 1 C++ 实现，提供移动操作臂在复杂三维障碍物环境中的全身搜索、时空轨迹优化、控制器与仿真验证套件。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MM | Mobile Manipulator | 移动底盘与多自由度机械臂耦合的移动操作臂系统 |
| FSM | Finite State Machine | `MMControllerFSM` 在控制器节点中调度状态与轨迹跟踪的状态机 |
| OMPL | Open Motion Planning Library | 系统编译时通过 `libompl-dev` 接入的运动规划基础库 |
| RViz | ROS Visualization | 启动脚本加载场景可视化与接收 `2D Nav Goal` 触发目标的工具 |

## 为什么重要

移动操作臂在高自由度耦合空间（底盘位姿 + 多关节机械臂）中做全身避障规划时，常规全局采样搜索耗时长、而把底盘与机械臂拆开两阶段规划则难以穿过狭窄通道或门洞。REMANI-Planner 在统一全身表征下结合环境自适应搜索与时空轨迹优化，并在仓库内提供轻量化仿真环境（地图生成、CUDA 点云/深度渲染与伪实机状态反馈）以支撑快速算法消融。

## 核心机制与资料入口

仓库采用多 catkin 功能包协同结构，核心链路清晰划分为规划、控制、仿真与工具四层：

1. **全身规划核心（`remani_planner/`）**：由环境建图 `plan_env`、运动学/动力学配置 `mm_config`、自适应路径搜索 `path_searching` 与规划管理节点 `remani_planner_node` 组成。`advanced_param_sim.xml` 将规划节点接入底盘里程计 `/mm/car/odom`、机械臂关节状态 `/mm/mani/joint_state`、夹爪状态及局部感知深度/点云话题，并向外发布 `planning/trajectory`（`quadrotor_msgs::PolynomialTraj`）与夹爪指令。
2. **全身控制器（`mm_controller/`）**：`mm_controller_node.cpp` 以 100 Hz 频率运行 `MMController::MMControllerFSM`（状态机不依赖反馈触发，按固定周期 `fsm.process()` 处理），订阅 `odom`、`joint_states` 与 `planning/trajectory` 下发底层关节与底盘指令。
3. **仿真与感知支撑（`mm_simulator/`、`Utils/`）**：`map_generator` 生成密集长方体或桥梁等测试场景；`local_sensing` 包含基于 CUDA 的 `depth_render.cu`、`pcl_render_node` 与 `pointcloud_render_node` 模拟相机局部传感；`fake_mm` 通过 `cmd_2_state` 与 `model_vis` 将控制指令转为状态反馈并在 RViz 显示。

### 项目流程

```mermaid
flowchart LR
    A["map_generator 生成 3D 环境"] --> B["local_sensing (CUDA 深度/点云仿真)"]
    B --> C["remani_planner_node (plan_env + path_searching + 时空优化)"]
    D["RViz 2D Nav Goal 目标触发"] --> C
    C --> E["发布 PolynomialTraj 至 planning/trajectory"]
    E --> F["mm_controller_node (100Hz FSM)"]
    F --> G["fake_mm 运动学积分与可视化反馈"]
    G --> C
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "exp0.launch / run_in_sim.launch"
    participant Sim as "fake_mm & local_sensing"
    participant Plan as "remani_planner_node"
    participant Ctrl as "mm_controller_node (MMControllerFSM)"
    participant RViz as "RViz (2D Nav Goal)"

    Launch->>Sim: "启动地图生成、点云渲染与 fake_mm 仿真节点"
    Launch->>Plan: "加载 exp0_param.yaml、mm_param.yaml 与规划参数"
    Launch->>Ctrl: "启动 100 Hz 控制循环与状态机"
    RViz->>Plan: "发送目标触发信号"
    loop "闭环规划与控制"
        Sim-->>Plan: "输入 /mm/car/odom、/mm/mani/joint_state 与局部深度/点云"
        Plan->>Ctrl: "输出 PolynomialTraj 至 planning/trajectory"
        Ctrl->>Sim: "下发底盘与机械臂关节控制指令 (/mm_controller_node/joint_cmd)"
    end
```

> 图依据：`remani_planner/plan_manage/launch/exp0.launch`、`run_in_sim.launch`、`advanced_param_sim.xml` 与 `mm_controller/src/mm_controller_node.cpp`。

## 工程实践

- **系统与头文件前置配置**：README 明确测试环境为 Ubuntu 20.04 + ROS Noetic，需先安装 `libompl-dev` 与 `libeigen3-dev`，并将 `/usr/include/eigen3/Eigen` 和 `unsupported` 软链接至 `/usr/include/` 后再执行 `catkin_make -DCMAKE_BUILD_TYPE=Release`。
- **CUDA 依赖提示**：`mm_simulator/local_sensing` 包含 `.cu` 核函数与 `FindCUDA.cmake`，完整构建仿真渲染需要 CUDA 工具链支持。
- **内置仿真入口**：`roslaunch remani_planner exp0.launch` 启动密集障碍物场景，`exp1.launch` 启动过桥场景，均在 RViz 中使用 `2D Nav Goal` 触发导航规划。
- **许可协议混用提示**：顶层 `LICENSE` 与 README 声明 GPL-3.0，而 `Utils/mm_utils`、`Utils/rviz_plugins` 标 `LGPLv3`，`Utils/quadrotor_msgs` 标 `BSD`，自研功能包 `mm_controller` 等 `package.xml` 留空为 `TODO`，工程衍生前需注意 GPLv3 传染条款。

## 局限

本文档仅在固定提交 `2ddc9b2` 完成 ROS 启动链路、功能包依赖与控制器源码的静态核对，未执行 `catkin_make` 编译、`exp0.launch`/`exp1.launch` 仿真测试或实时规划耗时评估；内置 `fake_mm` 运动学仿真不能直接替代实机动力学与抓取碰撞验证。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)

## 参考来源

- [上游 GitHub](https://github.com/Robotics-STAR-Lab/REMANI-Planner)
- [核对的 README](https://github.com/Robotics-STAR-Lab/REMANI-Planner/blob/2ddc9b2b6383855de9724c706d847a6f1adab9d1/README.md)
- [示例启动脚本 exp0.launch](https://github.com/Robotics-STAR-Lab/REMANI-Planner/blob/2ddc9b2b6383855de9724c706d847a6f1adab9d1/remani_planner/plan_manage/launch/exp0.launch)
- [仿真配置 run_in_sim.launch](https://github.com/Robotics-STAR-Lab/REMANI-Planner/blob/2ddc9b2b6383855de9724c706d847a6f1adab9d1/remani_planner/plan_manage/launch/run_in_sim.launch)
- [控制器节点 mm_controller_node.cpp](https://github.com/Robotics-STAR-Lab/REMANI-Planner/blob/2ddc9b2b6383855de9724c706d847a6f1adab9d1/mm_controller/src/mm_controller_node.cpp)
- [档案与版本信息](../../sources/repos/repo-robotics-star-lab-remani-planner.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
