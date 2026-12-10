---
type: entity
status: complete
project_id: repo-husky-husky-manipulation
updated: '2026-12-10'
tags:
- repo
- github
summary: husky/husky_manipulation 的仓库级技术档案；Clearpath Husky 移动底盘与 UR、Franka、Kinova 机械臂及 Robotiq 夹爪的 ROS1 MoveIt 移动操作集成包。
code: https://github.com/husky/husky_manipulation
repository_owner: husky
original:
- ../../sources/repos/repo-husky-husky-manipulation.md
sources:
- ../../sources/repos/repo-husky-husky-manipulation.md
related:
- ../methods/imitation-learning.md
- ../methods/robotic-manipulation-systems.md
---

# husky_manipulation 仓库详情 | husky/husky_manipulation

## 一句话定义

`husky/husky_manipulation` 是 Clearpath Husky 无人车底盘集成单/双臂机械臂与夹爪的官方 ROS1（`noetic-devel`）移动操作软件栈，统一提供 URDF 描述扩展、硬件驱动 bringup 与 MoveIt 运动规划配置。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| URDF | Unified Robot Description Format | 统一机器人描述格式，仓库通过 `URDF_EXTRA` 环境变量将机械臂 xacro 挂载到 Husky 底盘 |
| SRDF | Semantic Robot Description Format | 语义机器人描述格式（如 `husky.srdf`），供 MoveIt 定义规划组、自碰撞矩阵与默认位姿 |
| OMPL | Open Motion Planning Library | 开源运动规划库，作为 MoveIt `move_group` 的默认采样规划插件（另有 CHOMP 可选） |
| IK | Inverse Kinematics | 逆运动学，双臂 UR 配置中引用 `trac_ik_kinematics_plugin` 求解关节角目标 |

## 为什么重要

在移动操作（Mobile Manipulation）工程落地中，把机械臂正确安装到底盘坐标系、打通真实控制器（`follow_joint_trajectory`）与 MoveIt 规划管线往往涉及繁琐的 URDF 拼装与驱动分支对齐。`husky_manipulation` 为科研与工业界常用的 Husky 平台提供了即用型参考构型，涵盖 Universal Robots（单/双 UR5 及 Robotiq 2F-85 夹爪）、Franka Panda 与 Kinova Gen3（单/双臂），是典型的 ROS1 移动双臂集成模板。

## 核心机制与资料入口

从 `docs/README.md` 与各子包 `package.xml` 可见仓库按“描述-驱动-规划”三层组织：
1. **模型扩展层（`*_description`）**：包含 `husky_ur_description`、`husky_franka_description`、`husky_kinova_description`。用户按 `docs/README.md` 指引在独立 xacro 中引入对应文件（如 `husky_ur5_description.urdf.xacro`）并导出 `URDF_EXTRA` 环境变量，使其在启动时自动附加到 `husky_description` 模型上。
2. **硬件启动层（`*_bringup`）**：`husky_ur_bringup` 依赖 `ur_modern_driver` 与 `tf2_ros`；`husky_franka_bringup` 依赖 `franka_control`、`franka_hw`、`franka_gripper` 与 `joint_trajectory_controller`；`husky_kinova_bringup` 依赖 `kortex_driver`。
3. **MoveIt 规划与仿真层（`*_moveit_config`）**：覆盖 `husky_ur_moveit_config`、`husky_dual_ur_moveit_config`、`husky_dual_ur_robotiq_2f_85_moveit_config`、`husky_franka_moveit_config`、`husky_gen3_moveit_config` 与 `husky_dual_gen3_moveit_config`。以 `husky_dual_ur_moveit_planning_execution.launch` 为例，其在 `sim:=true` 时将 `/follow_joint_trajectory` 重映射至 `/arm_controller/follow_joint_trajectory`，并拉起 `move_group.launch` 加载 OMPL/CHOMP 规划管线、`ros_controllers.yaml` 及可选 RViz/Gazebo 环境。

### 项目流程

```mermaid
flowchart LR
    Env["设置 URDF_EXTRA (xacro 拼装 Husky + 机械臂)"] --> Bringup["硬件或 Gazebo 启动 (bringup / demo_gazebo.launch)"]
    Bringup --> TF["robot_state_publisher 发布 TF 树"]
    Bringup --> MoveGroup["MoveIt move_group (OMPL / CHOMP + TRAC-IK)"]
    MoveGroup --> Remap["follow_joint_trajectory Action 话题映射"]
    Remap -->|真机| Driver["机械臂驱动 (ur_modern_driver / franka_control / kortex_driver)"]
    Remap -->|仿真| Gazebo["joint_trajectory_controller (Gazebo)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "开发者 (roslaunch)"
    participant Bringup as "底盘与臂驱动 (bringup / Gazebo)"
    participant Exec as "规划启动 (husky_dual_ur_moveit_planning_execution.launch)"
    participant MoveGroup as "MoveIt 核心 (move_group)"
    participant Ctrl as "关节轨迹控制器 (follow_joint_trajectory)"

    User->>Bringup: "加载 URDF_EXTRA 并启动底盘与机械臂控制器"
    Bringup-->>MoveGroup: "发布 /joint_states 与机器人 TF 树"
    User->>Exec: "启动 planning_execution.launch (可选 sim:=true)"
    Exec->>Exec: "按 sim 参数重映射 /follow_joint_trajectory"
    Exec->>MoveGroup: "包含 move_group.launch 并加载 husky.srdf 与运动学插件"
    User->>MoveGroup: "通过 RViz 或 MoveGroup 接口下发末端目标"
    MoveGroup->>Ctrl: "规划无碰撞轨迹并发送 FollowJointTrajectory 目标"
    Ctrl-->>Bringup: "驱动机械臂关节执行并反馈实时关节状态"
```

图依据：基于提交 `1f92531` 下的 `docs/README.md`、`husky_manipulation/package.xml`、`husky_franka_bringup/package.xml` 与 `husky_dual_ur_moveit_config/launch/husky_dual_ur_moveit_planning_execution.launch` 整理。

## 工程实践

- **源码依赖管理**：`docs/README.md` 强调必须使用 `wstool` 配合仓内 `ur.rosinstall`、`robotiq.rosinstall`、`kinova.rosinstall` 拉取经过验证的驱动分支并用 `catkin_make` 编译；唯有 Franka 机械臂支持通过 `rosdep install franka_ros` 直接安装 Noetic 预编译包。
- **克隆方式**：若需使用子模块依赖，应使用 `git clone --recursive`；注意 `husky_franka_moveit_config/package.xml` 中将 `gazebo_ros_control` 与 `warehouse_ros_mongo` 注释以避免强制拉取全部 Gazebo/Mongo 依赖，若跑 Gazebo 仿真需自行补装对应包。
- **元包范围提示**：`husky_manipulation/package.xml` 仅将 `husky_ur_*` 与 `husky_dual_ur_moveit_config` 设为 `exec_depend`，其余构型（Franka、Kinova Gen3、Robotiq 夹爪）作为同仓独立包存在，按需单独编译或启动。

## 局限

- 本页是对固定提交 `1f92531d9cf5e4337564c14537e5fc4a325d7c36` 的静态源码与文档核对，未构建 ROS Noetic 工作空间或执行 Gazebo/真机运动规划测试。
- 仓库默认分支为 ROS1 `noetic-devel`（例如 `husky_ur_bringup` 仍依赖 `ur_modern_driver`），若迁移至 ROS 2 或新版 UR 驱动（`ur_robot_driver`）需重写驱动接口与 MoveIt 2 配置。
- 移动底盘与机械臂默认通过 `move_group` 规划手臂关节运动，若需全身协同移动操作（base+arm 联合规划）需额外配置全身运动学与局部避障控制器。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)

## 参考来源

- [上游 GitHub](https://github.com/husky/husky_manipulation)
- [集成文档 docs/README.md](https://github.com/husky/husky_manipulation/blob/1f92531d9cf5e4337564c14537e5fc4a325d7c36/docs/README.md)
- [元包清单 husky_manipulation/package.xml](https://github.com/husky/husky_manipulation/blob/1f92531d9cf5e4337564c14537e5fc4a325d7c36/husky_manipulation/package.xml)
- [双 UR 执行启动文件](https://github.com/husky/husky_manipulation/blob/1f92531d9cf5e4337564c14537e5fc4a325d7c36/husky_dual_ur_moveit_config/launch/husky_dual_ur_moveit_planning_execution.launch)
- [档案与版本信息](../../sources/repos/repo-husky-husky-manipulation.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
