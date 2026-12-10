---
type: entity
status: complete
project_id: repo-lfatality-ros-moveit-gazebo-ws
updated: '2026-12-10'
tags:
- repo
- github
summary: lFatality/ros_moveit_gazebo_ws 的仓库级技术档案；ROS1 机械臂 URDF 接入 MoveIt Setup Assistant 与 Gazebo 仿真的最小教学工作空间示例。
code: https://github.com/lFatality/ros_moveit_gazebo_ws
repository_owner: lFatality
original:
- ../../sources/repos/repo-lfatality-ros-moveit-gazebo-ws.md
sources:
- ../../sources/repos/repo-lfatality-ros-moveit-gazebo-ws.md
related:
- ../methods/imitation-learning.md
- ../methods/robotic-manipulation-systems.md
---

# ros_moveit_gazebo_ws 仓库详情 | lFatality/ros_moveit_gazebo_ws

## 一句话定义

`lFatality/ros_moveit_gazebo_ws` 是一个最小化的 ROS1 Catkin 教学示例工作空间，演示如何将自定义机械臂 URDF 通过 MoveIt Setup Assistant 配置并接入 Gazebo 物理仿真与 RViz 运动规划。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| URDF | Unified Robot Description Format | 统一机器人描述格式，存放于 `src/arm_description/urdf/arm_urdf.urdf` |
| SRDF | Semantic Robot Description Format | MoveIt 语义配置文件（`manipulator.srdf`），记录规划组与自碰撞免检矩阵 |
| OMPL | Open Motion Planning Library | MoveIt 默认采样规划管线，仓库同时包含 `run_benchmark_ompl.launch` 基准入口 |

## 为什么重要

初学者在把自研机械臂 URDF 导入 MoveIt 与 Gazebo 时，常常卡在传动标签（transmission）、`gazebo_ros_control` 插件、`joint_state_controller` 缺失以及 `robot_state_publisher` 与 `robot_description` 参数冲突等细节上。该仓库以不到 50 个文件的极简结构配合分步 README 文档，完整保留了从纯几何/惯量 URDF 到 Gazebo + MoveIt 闭环联调的最小可用模板。

## 核心机制与资料入口

从 `README.md` 与 `src/` 目录结构可见工作空间仅由两个 Catkin 包组成：
1. **机器人模型包（`src/arm_description`）**：存放 `urdf/arm_urdf.urdf`，作为 MoveIt Setup Assistant 的初始输入；README 提示初始 URDF 无需手写 `<transmission>` 与 Gazebo 控制插件，可由 Setup Assistant 辅助生成或补全。
2. **MoveIt 与仿真配置包（`src/arm_moveit_config`）**：包含 `manipulator.srdf`、`ompl_planning.yaml`、`chomp_planning.yaml`、`ros_controllers.yaml`、`joint_limits.yaml` 与完整 `launch/` 集合：
   - 纯运动学演示：`demo.launch` 加载 `planning_context.launch`、`joint_state_publisher`（读取 `move_group/fake_controller_joint_states`）与开启 `fake_execution=true` 的 `move_group.launch`；
   - Gazebo 联合仿真：可按 README 分开启动 `gazebo.launch`、`move_group.launch` 与 `moveit_rviz.launch`，或运行整合入口 `demo_gazebo.launch`（由 `gazebo.launch` 启动 `empty_world.launch`、向参数服务器写入 `robot_description`、用 `spawn_model` 生成实体并拉起 `ros_controllers.launch`，再接入 `move_group`）。

### 项目流程

```mermaid
flowchart LR
    URDF["arm_urdf.urdf (arm_description)"] --> Assistant["MoveIt Setup Assistant 生成配置"]
    Assistant --> Config["arm_moveit_config (SRDF / OMPL / ros_controllers)"]
    Config -->|纯运动学演示| Demo["demo.launch (fake_execution=true)"]
    Config -->|物理仿真联调| GazeboLaunch["gazebo.launch (spawn_model + ros_controllers)"]
    GazeboLaunch --> MoveGroup["move_group.launch + moveit_rviz.launch"]
    MoveGroup --> Exec["RViz MotionPlanning 规划并驱动 Gazebo 关节"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "用户 (roslaunch)"
    participant Gazebo as "仿真入口 (gazebo.launch / gazebo_ros)"
    participant Ctrl as "控制器 (ros_controllers.launch)"
    participant RSP as "状态发布 (robot_state_publisher)"
    participant MG as "规划核心 (move_group.launch)"
    participant RViz as "可视化 (moveit_rviz.launch)"

    User->>Gazebo: "启动 gazebo.launch 加载 arm_urdf.urdf 至 /robot_description"
    Gazebo->>Gazebo: "spawn_model 在 Gazebo empty_world 生成机械臂实体"
    Gazebo->>Ctrl: "加载 ros_controllers.launch 启动关节控制器"
    User->>MG: "启动 move_group.launch 与 moveit_rviz.launch"
    Ctrl-->>RSP: "发布 /joint_states"
    RSP-->>MG: "广播机器人各连杆 TF 变换"
    User->>RViz: "在 MotionPlanning 插件设置目标姿态并 Plan & Execute"
    RViz->>MG: "请求 OMPL/CHOMP 轨迹规划"
    MG->>Ctrl: "下发关节轨迹指令驱动 Gazebo 机械臂运动"
```

图依据：基于提交 `3c44b28` 下的 `README.md`、`src/arm_moveit_config/launch/gazebo.launch`、`src/arm_moveit_config/launch/demo.launch` 与 `src/arm_moveit_config/launch/demo_gazebo.launch` 整理。

## 工程实践

- **两条启动模式区分**：纯演示（无物理引擎）直接运行 `roslaunch arm_moveit_config demo.launch`；带 Gazebo 物理仿真则按 README 先后启动 `gazebo.launch`、`move_group.launch` 和 `moveit_rviz.launch`（或在 RViz 中将 Fixed Frame 设为 `world` 并添加 `moveit_ros_visualization/MotionPlanning`）。
- **xacro 扩展修改点**：README 指出若实际项目使用 `.urdf.xacro` 而非静态 `.urdf`，需将 `gazebo.launch` 中的 `robot_description` 加载方式改为通过 `$(find xacro)/xacro` 解析，并在 `ros_controllers.launch` 中显式补充 `joint_state_controller` 与 `robot_state_publisher`。
- **规划器基准入口**：仓库另保留了 Setup Assistant 自动生成的 `run_benchmark_ompl.launch`（调用 `moveit_ros_benchmarks/moveit_run_benchmark`），需配合仓库数据库与 `.cfg` 文件使用。

## 局限

- 本页是对固定提交 `3c44b285e46d93caccf813d8728e97b21a2883a3` 的静态源码与文档核对，未配置 ROS1/Gazebo 环境或实际运行仿真联调。
- 仓库为 ROS1（`package.xml` format 2，面向 Kinetic/Melodic/Noetic 时期 MoveIt 1 与经典 Gazebo）教学模板，不支持直接用于 ROS 2 / MoveIt 2 / Gazebo Harmonic。
- 根目录 `LICENSE.md` 为 MIT，`arm_moveit_config/package.xml` 标注 BSD，而 `arm_description/package.xml` 中 `<license>` 仍为模板占位符 `TODO`。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)

## 参考来源

- [上游 GitHub](https://github.com/lFatality/ros_moveit_gazebo_ws)
- [核对的 README](https://github.com/lFatality/ros_moveit_gazebo_ws/blob/3c44b285e46d93caccf813d8728e97b21a2883a3/README.md)
- [Gazebo 启动文件 gazebo.launch](https://github.com/lFatality/ros_moveit_gazebo_ws/blob/3c44b285e46d93caccf813d8728e97b21a2883a3/src/arm_moveit_config/launch/gazebo.launch)
- [联合演示启动文件 demo_gazebo.launch](https://github.com/lFatality/ros_moveit_gazebo_ws/blob/3c44b285e46d93caccf813d8728e97b21a2883a3/src/arm_moveit_config/launch/demo_gazebo.launch)
- [档案与版本信息](../../sources/repos/repo-lfatality-ros-moveit-gazebo-ws.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
