---
type: entity
status: complete
project_id: repo-anujjain-dev-unitree-go2-ros2
updated: '2026-12-10'
tags:
- repo
- github
summary: anujjain-dev/unitree-go2-ros2 的独立仓库级详情；归纳 Unitree Go2 与 CHAMP 框架在 ROS 2 Humble 下的功能包组成、launch 启动流及状态估计/控制节点架构。
code: https://github.com/anujjain-dev/unitree-go2-ros2
repository_owner: anujjain-dev
original:
- ../../sources/repos/repo-anujjain-dev-unitree-go2-ros2.md
sources:
- ../../sources/repos/repo-anujjain-dev-unitree-go2-ros2.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/robot-simulation-integration.md
---

# unitree-go2-ros2 仓库详情 | anujjain-dev/unitree-go2-ros2

## 一句话定义

`anujjain-dev/unitree-go2-ros2` 是基于 ROS 2 Humble 将宇树 Unitree Go2 四足机器人 URDF 模型与开源 CHAMP 四足控制框架集成的仿真与配置仓库。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| ROS 2 | Robot Operating System 2 | 本仓库的目标中间件版本（Ubuntu 22.04 + ROS 2 Humble） |
| CHAMP | Open-source Quadruped Controller Framework | 基于 MIT Cheetah 步态调制与阻抗控制思想的开源四足控制框架 |
| EKF | Extended Kalman Filter | 由 `robot_localization` 包运行的扩展卡尔曼滤波定位节点 |
| URDF | Unified Robot Description Format | 描述 Go2 连杆、关节与 `ros2_control` 标签的机器人模型文件 |
| IMU | Inertial Measurement Unit | 惯性测量单元，为状态估计提供姿态与角速度信息 |

## 为什么重要

官方 Go2 描述文件通常面向实机或 ROS 1 / 特定 SDK，而在 ROS 2 Humble 中开展运动控制、激光雷达感知或 Gazebo 仿真验证时，需要补齐 `ros2_control` 标签、关节/步态映射表及 `ament_cmake` 启动链。该仓库将 `unitree_ros` 的 `go2_description` 与 CHAMP 控制器、`gazebo_ros2_control` 及 Velodyne/Hokuyo 传感器插件打通，省去手工移植 ROS 2 Humble 仿真栈的大量适配工作。

## 核心机制与资料入口

仓库默认分支为 `humble`，由三组核心功能包协同构成：

1. **CHAMP 控制器核心栈（`champ/`）**：
   - `champ`：纯 C++ 核心库（逆运动学、步态相位生成、足端轨迹规划、机身控制等头文件）。
   - `champ_base`：ROS 2 C++ 驱动与控制节点包，包含 `quadruped_controller_node`（实例化 `QuadrupedController`）、`state_estimation_node`（实例化 `StateEstimation`）及 `message_relay_node`。
   - `champ_bringup`：通过 `bringup.launch.py` 加载 `champ_description`、`quadruped_controller_node`、`state_estimation_node`，并启动 `robot_localization` 的 `base_to_footprint_ekf`（输出 `odom/local`）和 `footprint_to_odom_ekf`（输出 `odom`）。
   - `champ_gazebo`、`champ_msgs`、`champ_navigation` 与 `champ_teleop`：分别负责 Gazebo 仿真插件与 `ros2_control` 接入、自定义消息、Nav2/SLAM 骨架及遥控支持。
2. **Go2 模型与配置包（`robots/`）**：
   - `robots/descriptions/go2_description`：升级为 ROS 2 Humble 的 Go2 Xacro/URDF 模型（含 DAE 网格、`ros2_control` 标签以及 `velodyne.xacro` / `laser.xacro` 激光雷达挂载选项）。
   - `robots/configs/go2_config`：包含 `config/gait/gait.yaml`、`config/joints/joints.yaml`、`config/links/links.yaml` 与 `config/ros_control/ros_control.yaml`，以及 `launch/gazebo.launch.py`、`launch/gazebo_velodyne.launch.py` 等入口。
3. **仿真与传感器入口**：
   - 运行 `ros2 launch go2_config gazebo.launch.py` 时，传入 `joint_group_effort_controller/joint_trajectory` 等参数并同时拉起 `champ_bringup/launch/bringup.launch.py` 与 `champ_gazebo/launch/gazebo.launch.py`，可配合 `teleop_twist_keyboard` 发布 `/cmd_vel` 实现步态行走。

### 项目流程

```mermaid
flowchart LR
    A["go2_description (Xacro/URDF + ros2_control)"] --> B["go2_config (gait/joints/links/ros_control YAML)"]
    B --> C["go2_config/launch/gazebo.launch.py"]
    C --> D["champ_bringup/launch/bringup.launch.py"]
    C --> E["champ_gazebo/launch/gazebo.launch.py"]
    D --> F["champ_base 控制与状态估计节点"]
    D --> G["robot_localization 双 EKF 融合"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "ros2 launch go2_config"
    participant Go2Launch as "go2_config/launch/gazebo.launch.py"
    participant Bringup as "champ_bringup/launch/bringup.launch.py"
    participant Gazebo as "champ_gazebo/launch/gazebo.launch.py"
    participant Ctrl as "quadruped_controller_node"
    participant Est as "state_estimation_node & ekf_node"

    CLI->>Go2Launch: 启动仿真 (传递 use_sim_time, rviz, robot_name)
    Go2Launch->>Bringup: IncludeLaunchDescription (加载 go2 YAML 与 URDF)
    Go2Launch->>Gazebo: IncludeLaunchDescription (生成 Gazebo 世界与 Go2 实体)
    Bringup->>Ctrl: 启动 QuadrupedController 节点 (重映射 /cmd_vel)
    Bringup->>Est: 启动 StateEstimation 节点与双 ekf_node
    CLI->>Ctrl: teleop_twist_keyboard 发布 /cmd_vel
    Ctrl->>Gazebo: 发布 joint_group_effort_controller/joint_trajectory
    Gazebo-->>Est: 反馈关节状态、IMU 与仿真时钟
    Est-->>Bringup: 输出 odom/local 与 odom TF 变换
```

> 图依据：`robots/configs/go2_config/launch/gazebo.launch.py`、`champ/champ_bringup/launch/bringup.launch.py`、`champ/champ_base/src/quadruped_controller_node.cpp` 与 `champ/champ_base/src/state_estimation_node.cpp` 源码。

## 工程实践

- **系统依赖与构建**：需预先通过 `apt` 安装 `ros-humble-gazebo-ros2-control`、`ros-humble-robot-localization`、`ros-humble-ros2-controllers`、`ros-humble-velodyne*` 等包，再使用 `rosdep install` 与 `colcon build` 构建。
- **雷达切换方式**：在 `robots/descriptions/go2_description/xacro/robot_VLP.xacro` 中切换 `velodyne.xacro` 与 `laser.xacro` 的引用即可在 3D Velodyne（点云话题 `/velodyne_points`）与 2D Hokuyo 激光雷达间切换。
- **步态调参**：`go2_config/config/gait/gait.yaml` 中的 `stance_duration`、`leg_swing_height`、`robot_walking_height`、`com_x_translation` 与 `odom_scaler` 直接影响站立稳定性和航位推算精度。

## 局限

本文档是对上游提交 `fdac259518` 的静态源码与配置文件核对，并非本地 `colcon build` 或 Gazebo 仿真运行报告。根据上游 README 标注，Gazebo 下的 SLAM 与 Nav2 集成功能尚未完成；此外仓库根目录未附带统一的顶层 `LICENSE` 文件，子包分别标有 BSD 与 Apache 2.0，商用或二次分发前需逐包核实授权。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/anujjain-dev/unitree-go2-ros2)
- [核对的 README](https://github.com/anujjain-dev/unitree-go2-ros2/blob/fdac259518930c8f03e79189c4d0fdd00fc47483/README.md)
- [Go2 Gazebo Launch 入口](https://github.com/anujjain-dev/unitree-go2-ros2/blob/fdac259518930c8f03e79189c4d0fdd00fc47483/robots/configs/go2_config/launch/gazebo.launch.py)
- [CHAMP Bringup Launch](https://github.com/anujjain-dev/unitree-go2-ros2/blob/fdac259518930c8f03e79189c4d0fdd00fc47483/champ/champ_bringup/launch/bringup.launch.py)
- [四足控制器入口节点](https://github.com/anujjain-dev/unitree-go2-ros2/blob/fdac259518930c8f03e79189c4d0fdd00fc47483/champ/champ_base/src/quadruped_controller_node.cpp)
- [档案与版本信息](../../sources/repos/repo-anujjain-dev-unitree-go2-ros2.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
