---
type: entity
status: complete
project_id: repo-anubhav1772-6-dof-robotic-arm
updated: '2026-12-10'
tags:
- repo
- github
summary: anubhav1772/6-dof-robotic-arm 的独立仓库级详情；集成 ROS Noetic、Gazebo 11、MoveIt、IKFast 与点云 OctoMap 感知规划的六自由度机械臂仿真平台。
code: https://github.com/anubhav1772/6-dof-robotic-arm
repository_owner: anubhav1772
original:
- ../../sources/repos/repo-anubhav1772-6-dof-robotic-arm.md
sources:
- ../../sources/repos/repo-anubhav1772-6-dof-robotic-arm.md
related:
- ../methods/imitation-learning.md
- ../methods/robotic-manipulation-systems.md
---

# 6-dof-robotic-arm 仓库详情 | anubhav1772/6-dof-robotic-arm

## 一句话定义

`anubhav1772/6-dof-robotic-arm` 是基于 ROS Noetic、Gazebo 11 与 MoveIt 的六自由度机械臂操作仿真工作空间，集成了 Robotiq 2F-140 夹爪、IKFast 解析逆解插件以及配合 OctoMap 的感知避障规划示例。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| DoF | Degrees of Freedom | 机械臂六个旋转关节构成的自由度 |
| URDF | Unified Robot Description Format | `owr_description` 描述连杆与关节的机器人模型格式 |
| IKFast | Inverse Kinematics Fast | 作为 MoveIt 插件集成的解析逆运动学求解器 |
| PCL | Point Cloud Library | 用于预处理深度相机点云再建图的点云库 |

## 为什么重要

该仓库完整展示了经典 ROS 1（Noetic）工业机械臂软件栈的分包组织方式：将机器人模型描述（`owr_description`）、物理仿真与 `ros_control` 控制器（`owr_gazebo`）、自定义解析逆解插件（`owr_gripper_ikfast_arm_manipulator_plugin`）、MoveIt 配置（`owr_moveit_config`）与 C++ 抓取控制例程（`owr_manipulation`）拆分为独立功能包，为对比传统运动规划栈与端到端策略提供清晰工程基线。

## 核心机制与资料入口

仓库由五个 catkin 功能包构成（顶层 `CMakeLists.txt` 指向 ROS catkin 入口）：

1. **建模与仿真启动**：`owr_description` 提供 6 轴串联臂（`BJ`、`SJ`、`EJ`、`W1J`、`W2J`、`W3J`）、Robotiq 2F-140 夹爪、FTS300 力/力矩传感器与仿真 Kinect RGB-D 相机的 URDF/Xacro 模型。`owr_gazebo/launch/owr_spawn.launch` 启动 `empty_world.launch`（默认 `demo.world`，可选 `setup_1.world`、`setup_2.world`、`factory.world` 等），加载 `robot_description` 并在 Gazebo 中生成 `owr_gripper` 模型。
2. **解析逆解与 MoveIt 规划**：`owr_gripper_ikfast_arm_manipulator_plugin` 通过 `pluginlib` 导出 `owr_gripper_arm_manipulator_moveit_ikfast_plugin_description.xml` 供 `move_group` 调用；`owr_moveit_config/launch/owr_simulation_execution.launch` 启动 `robot_state_publisher`、Kinect 静态 TF、`move_group`（OMPL 管道）、RViz 以及配套仓库 `robot_vision` 的 `point_cloud_preprocessing` 节点，形成「RGB-D 点云 -> PCL 滤波 -> OctoMap -> MoveIt 规划场景」闭环。
3. **C++ 操作与轨迹控制节点**：`owr_manipulation/CMakeLists.txt` 构建 `ArmMotion`、`joint_trajectory_control`、`PickNPlace`、`PickNPlaceTest` 与 `planning_scene_node` 等可执行节点，`owr_moveit_config/CMakeLists.txt` 构建 `setHomePose` 与 `owr_ik_tests`（依赖 `trac_ik_lib` 与 `orocos_kdl`）。

### 项目流程

```mermaid
flowchart LR
    A["URDF/Xacro 描述 (owr_description)"] --> B["Gazebo 物理仿真 (owr_gazebo)"]
    B --> C["关节状态与 ros_control 反馈"]
    B --> D["仿真 Kinect RGB-D 点云"]
    D --> E["robot_vision PCL 滤波与 OctoMap"]
    E --> F["MoveIt 规划场景 (move_group + IKFast)"]
    C --> F
    F --> G["JointTrajectoryController 执行轨迹"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "ROS launch 用户"
    participant Gazebo as "owr_spawn.launch (Gazebo)"
    participant Exec as "owr_simulation_execution.launch"
    participant Vision as "robot_vision (PCL / OctoMap)"
    participant MoveIt as "move_group (OMPL + IKFast)"
    participant Manip as "owr_manipulation C++ 节点"

    User->>Gazebo: "启动 Gazebo 世界并 spawn_model (owr_gripper)"
    User->>Exec: "启动 robot_state_publisher、TF、move_group 与 RViz"
    Gazebo-->>Exec: "发布 /joint_states 与仿真深度相机点云"
    Exec->>Vision: "运行点云预处理节点并更新 OctoMap 占用栅格"
    Manip->>MoveIt: "提交目标位姿或 PickNPlace 规划请求"
    MoveIt->>MoveIt: "调用 IKFast 插件与碰撞场景生成关节轨迹"
    MoveIt-->>Gazebo: "下发 JointTrajectoryController 控制指令"
```

> 图依据：`owr_gazebo/launch/owr_spawn.launch`、`owr_moveit_config/launch/owr_simulation_execution.launch` 与 `owr_manipulation/CMakeLists.txt`。

## 工程实践

- **配套外部仓库依赖**：完整运行感知规划与交互 GUI 需要额外克隆 `anubhav1772/robot_vision`（提供 `owr_simulation_execution.launch` 引用的点云预处理节点）及可选的 `anubhav1772/trajectory_planning_gui`。
- **环境目标锁定 ROS 1**：README 明确面向 Ubuntu 20.04 + ROS Noetic + Gazebo 11.11.0，尚未迁移至 ROS 2，且顶层 `CMakeLists.txt` 仍残留 Kinetic 路径链接。
- **仅限仿真工作流**：README 指出文档覆盖的均为仿真流程，迁移至实体机械臂仍需补充硬件控制器接口、安全检查与标定。

## 局限

本文档仅在固定提交 `8d76e5c` 对上游配置文件与启动脚本进行静态核对，未执行 `catkin_make` 编译、Gazebo 物理仿真或 MoveIt 规划测试；全部功能包 `package.xml` 的 `<license>` 字段均标注为 `TODO`，商用或再分发前需联系维护者确认授权条款。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)

## 参考来源

- [上游 GitHub](https://github.com/anubhav1772/6-dof-robotic-arm)
- [核对的 README](https://github.com/anubhav1772/6-dof-robotic-arm/blob/8d76e5ccaaa273f8cf89a71e06b8918b0e2b1f09/README.md)
- [Gazebo 生成启动文件](https://github.com/anubhav1772/6-dof-robotic-arm/blob/8d76e5ccaaa273f8cf89a71e06b8918b0e2b1f09/owr_gazebo/launch/owr_spawn.launch)
- [MoveIt 仿真执行启动文件](https://github.com/anubhav1772/6-dof-robotic-arm/blob/8d76e5ccaaa273f8cf89a71e06b8918b0e2b1f09/owr_moveit_config/launch/owr_simulation_execution.launch)
- [操作节点构建配置](https://github.com/anubhav1772/6-dof-robotic-arm/blob/8d76e5ccaaa273f8cf89a71e06b8918b0e2b1f09/owr_manipulation/CMakeLists.txt)
- [档案与版本信息](../../sources/repos/repo-anubhav1772-6-dof-robotic-arm.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
