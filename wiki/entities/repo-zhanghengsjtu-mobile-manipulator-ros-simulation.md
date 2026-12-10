---
type: entity
status: complete
project_id: repo-zhanghengsjtu-mobile-manipulator-ros-simulation
updated: '2026-12-10'
tags:
- repo
- github
summary: zhanghengsjtu/mobile_manipulator_ros_simulation 的独立仓库级详情；面向 ROS1/Gazebo 提供 AGV 建图导航、UR5 MoveIt! 规划及移动操作复合机器人联合仿真工作空间。
code: https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation
repository_owner: zhanghengsjtu
original:
- ../../sources/repos/repo-zhanghengsjtu-mobile-manipulator-ros-simulation.md
sources:
- ../../sources/repos/repo-zhanghengsjtu-mobile-manipulator-ros-simulation.md
related:
- ../methods/imitation-learning.md
- ../methods/robotic-manipulation-systems.md
---

# mobile_manipulator_ros_simulation 仓库详情 | zhanghengsjtu/mobile_manipulator_ros_simulation

## 一句话定义

`zhanghengsjtu/mobile_manipulator_ros_simulation` 是基于 ROS1 与 Gazebo 的移动操作复合机器人仿真工作空间，集成了 AGV 建图导航、UR5 机械臂 MoveIt! 规划与复合系统联合控制启动配置。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| AGV | Automated Guided Vehicle | 自动导引移动底盘，由 `agv_stack` 建模并等效为三自由度平面关节 |
| URDF | Unified Robot Description Format | 统一机器人描述格式，仓库通过 Xacro 组合底盘与 UR5 机械臂 |
| OMPL | Open Motion Planning Library | MoveIt! 默认调用的运动规划库（见 `mm_moveit_config/launch/move_group.launch`） |
| TEB | Timed Elastic Band | 局部路径规划器，仓库 `move_base` 配置采用 `teb_local_planner/TebLocalPlannerROS` |

## 为什么重要

在 ROS1 + Gazebo 联合仿真移动操作机器人时，开发者常遇到两大工程障碍：一是机械臂在力矩/速度控制接口下因缺少 PID 调节而在重力作用下下坠或与底盘惯量失配导致倾覆；二是 MoveIt Setup Assistant 生成的默认配置包仅带假控制器，无法直接通过 `FollowJointTrajectory` Action 驱动 Gazebo 中的关节。该仓库提供了可直接对照修改的 `mm_stack`/`agv_stack`/`arm_stack` 完整模板与排错说明，降低了移动底盘导航与机械臂规划联合调试的门槛。

## 核心机制与资料入口

- **三层 Catkin 功能包结构（`src/`）**：
  - `agv_stack`：包含 `agv_description`（Xacro/URDF、Gazebo 仿真世界如 `dy_grasp.world` 与关节组控制器）、`map_builder`（`slam_gmapping` 建图）、`agv_navigation`（`map_server`、`fake_localization` + 静态 `/odom->/map` TF、`move_base` 使用 `GlobalPlanner` 与 20 Hz 的 `TebLocalPlannerROS`）以及 `agv_control`。
  - `arm_stack`：包含带限制关节角度的 `ur_description`（`hardware_interface/PositionJointInterface`）与 `ur_moveit_config`。
  - `mm_stack`：`mm_description/urdf/mm.xacro` 引入 `ur5.urdf.xacro` 与 `agv.urdf.xacro`，通过圆柱立柱 `ur5_support`（`turnGravityOff=true`）与固定关节 `ur5_2_agv` 将 UR5 底座固定至 `agv_base_link`；`mm_moveit_config` 提供完整 MoveIt! 规划与 Gazebo 轨迹执行配置。
- **等效平面底盘与 `/cmd_vel` 桥接（`agv_vel_controller.cpp`）**：为避免低层速度/力矩接口调参复杂与重力偏移，AGV 底座被建模为 `x_joint`、`y_joint`、`angle_joint` 三个位置控制关节；C++ 节点 `agv_vel_controller` 订阅 `joint_states` 获取当前位姿和偏航角，在 `twistCallback` 中将机器人坐标系下的 `cmd_vel`（`geometry_msgs/Twist`）旋转到世界系并按 `delta_t`（超过 `0.5 s` 清零以防突变）积分，发布 `std_msgs/Float64MultiArray` 至 `agv_joint_group_controller/command`。
- **复合联调入口（`mm_moveit_config/launch/demo_gazebo.launch`）**：先调用同包 `gazebo.launch` 启动 Gazebo、`spawn_gazebo_model`、加载 `gazebo_controllers.yaml` 并拉起 `mm_joint_state_controller`、`arm_traj_controller`、`agv_joint_group_controller` 及 `agv_vel_controller`，随后启动 `robot_state_publisher`、`move_group`（OMPL + `mobile_manipulator` 控制器管理器）与 RViz；配合运行 `agv_navigation/launch/agv_navigation_impl.launch` 即可在同一场景下并行触发底盘导航与机械臂轨迹规划。

### 复合机器人联合仿真数据流

```mermaid
flowchart LR
  Nav["move_base (GlobalPlanner + TEB)"] -->|"geometry_msgs/Twist (/cmd_vel)"| VelBridge["agv_vel_controller (agv_control)"]
  VelBridge -->|"Float64MultiArray (位置积分)"| AgvCtrl["agv_joint_group_controller (x/y/angle_joint)"]
  MoveGroup["move_group (OMPL)"] -->|"FollowJointTrajectory Action"| ArmCtrl["arm_traj_controller (UR5 6轴)"]
  AgvCtrl --> Gazebo["Gazebo 物理引擎 (dy_grasp.world)"]
  ArmCtrl --> Gazebo
  Gazebo -->|"/joint_states / /scan / TF"| Nav
  Gazebo -->|"/joint_states"| MoveGroup
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor User as "用户 (RViz / roslaunch)"
  participant Demo as "mm_moveit_config/demo_gazebo.launch"
  participant GazLaunch as "mm_moveit_config/gazebo.launch"
  participant VelNode as "agv_vel_controller"
  participant Nav as "agv_navigation_impl.launch (move_base)"
  participant MoveIt as "move_group (OMPL)"

  User->>Demo: "roslaunch mm_moveit_config demo_gazebo.launch"
  Demo->>GazLaunch: "启动 Gazebo、加载 mm.xacro 并 spawn 控制器"
  GazLaunch->>VelNode: "启动 cmd_vel_controller 并等待 /joint_states"
  Demo->>MoveIt: "启动 move_group (mobile_manipulator_moveit_controller_manager)"
  User->>Nav: "roslaunch agv_navigation agv_navigation_impl.launch"
  User->>Nav: "RViz 发送 2D Nav Goal"
  Nav->>VelNode: "发布 /cmd_vel (20 Hz)"
  VelNode->>GazLaunch: "旋转积分后发布 agv_joint_group_controller/command"
  User->>MoveIt: "RViz 点击 Plan and Execute"
  MoveIt->>GazLaunch: "发送 FollowJointTrajectory 至 arm_traj_controller"
```

图依据：基于提交 `2e13261a30928a26e725afe5f75265823379cf41` 的 [`demo_gazebo.launch`](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/mm_stack/mm_moveit_config/launch/demo_gazebo.launch)、[`gazebo.launch`](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/mm_stack/mm_moveit_config/launch/gazebo.launch)、[`agv_vel_controller.cpp`](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/agv_stack/agv_control/src/agv_vel_controller.cpp) 与 [`agv_navigation_impl.launch`](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/agv_stack/agv_navigation/launch/agv_navigation_impl.launch) 源码通读。

## 工程实践

- **Gazebo 控制接口与惯量配置经验（`src/gazebo不同控制接口对比.md`）**：文档记录在力矩/速度接口下若未配置底层 PID，关节易在重力作用下下沉或因质量/惯量不合理而倾覆；本仓库采用 `PositionJointInterface` 简化稳定性调试，并将底盘通过平面三自由度关节与世界系连接。文档另提及 Gazebo 7 下 `y` 方向控制器偶发失效而 Gazebo 9 正常。
- **MoveIt! 与 Gazebo 联动改法（`README.md`）**：说明了在 ROS Kinetic 等环境下将 `moveit_setup_assistant` 默认生成的假控制器改为真实 Gazebo `FollowJointTrajectory` 执行的三处关键修改（`ros_controllers.yaml`、新建 `gazebo_controllers.yaml` 及修改 `gazebo.launch`）。
- **定位假设**：`agv_navigation_impl.launch` 使用 `fake_localization` 与静态 `/odom -> /map` 变换直接将 Gazebo 仿真真值映射到定位输出，未启用真实传感器 AMCL 蒙特卡洛定位。

## 局限

- 本条目为针对提交 `2e13261a` 的静态源码与 launch 配置核对，未在本地 ROS1（Kinetic/Melodic/Noetic）+ Gazebo 环境中编译工作空间或实测仿真运行。
- 仓库采用平面位置关节等效替代差速/麦克纳姆轮物理接触与摩擦动力学，不适用于验证真实轮地打滑、电机力矩或动力学特性。
- 仓库根目录未包含 `LICENSE` 文件（GitHub 识别为无许可声明），二次分发或商用前需联系作者确认授权条款。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)

## 参考来源

- [上游 GitHub](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation)
- [核对的 README](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/README.md)
- [src/agv_stack/agv_control/src/agv_vel_controller.cpp](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/agv_stack/agv_control/src/agv_vel_controller.cpp)
- [src/mm_stack/mm_moveit_config/launch/demo_gazebo.launch](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/mm_stack/mm_moveit_config/launch/demo_gazebo.launch)
- [src/gazebo不同控制接口对比.md](https://github.com/zhanghengsjtu/mobile_manipulator_ros_simulation/blob/2e13261a30928a26e725afe5f75265823379cf41/src/gazebo%E4%B8%8D%E5%90%8C%E6%8E%A7%E5%88%B6%E6%8E%A5%E5%8F%A3%E5%AF%B9%E6%AF%94.md)
- [档案与版本信息](../../sources/repos/repo-zhanghengsjtu-mobile-manipulator-ros-simulation.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
