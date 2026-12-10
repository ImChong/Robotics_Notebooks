---
type: entity
status: complete
project_id: repo-ark-electronics-ros2-px4-offboard-example
updated: '2026-12-10'
tags:
- repo
- github
summary: ARK-Electronics/ROS2_PX4_Offboard_Example 的独立仓库级详情；面向 ROS 2 Humble 与 PX4 的无人机 Offboard 速度遥控教学包，包含 Micro XRCE-DDS 仿真启动、键盘遥操作与状态机切换。
code: https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example
repository_owner: ARK-Electronics
original:
- ../../sources/repos/repo-ark-electronics-ros2-px4-offboard-example.md
sources:
- ../../sources/repos/repo-ark-electronics-ros2-px4-offboard-example.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/trajectory-optimization.md
---

# ROS2_PX4_Offboard_Example 仓库详情 | ARK-Electronics/ROS2_PX4_Offboard_Example

## 一句话定义

`ARK-Electronics/ROS2_PX4_Offboard_Example` 是一个面向初学者的 ROS 2 与 PX4 无人机 Offboard 速度控制示例包（`px4_offboard`），通过键盘遥操作和内置解锁/起飞状态机在 Gazebo SITL 中控制旋翼飞行器。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PX4 | PX4 Autopilot | 开源无人机飞控软件栈，本例通过 `release/1.15` 对接 |
| DDS | Data Distribution Service | ROS 2 与 PX4 之间经由 Micro XRCE-DDS 通信的底层中间件 |
| SITL | Software-In-The-Loop | 软件在环仿真，本例默认启动 Gazebo `gz_x500` 模型 |
| NED | North-East-Down | 北-东-地惯性坐标系，PX4 `TrajectorySetpoint` 采用的坐标系 |
| FLU | Forward-Left-Up | 前-左-上机体坐标系，键盘遥操作 `Twist` 指令对应的局部速度约定 |

## 为什么重要

在 ROS 2 与 PX4 集成开发中，常见卡点集中在 `px4_msgs` 版本匹配、QoS 配置一致性、机体系/世界系（FLU/NED）转换以及进入 Offboard 模式前的心跳和解锁/起飞时序。该仓库把整套最小链路封装在单个 `ament_python` 包内，提供了清晰可读的 Python 参考实现（同时 README 标注后续教程已迁移至基于 Custom Modes 的 C++ 仓库 `ARK-Electronics/ros2_px4_teleop_example`）。

## 核心机制与资料入口

核心代码全部位于 `px4_offboard/` 目录下，通过 `ros2 launch px4_offboard offboard_velocity_control.launch.py` 统一拉起四个模块与 RViz2：

1. **仿真与通信拉起（`processes.py`）**：通过 `gnome-terminal` 分标签页执行两条指令：`MicroXRCEAgent udp4 -p 8888` 与 `cd ~/PX4-Autopilot && make px4_sitl gz_x500`（QGroundControl 行默认注释）。
2. **键盘遥操作节点（`control.py`）**：创建 `teleop_twist_keyboard` 节点，采用 `BEST_EFFORT` + `TRANSIENT_LOCAL` QoS 监听终端按键（WASD 控制升降与偏航，方向键控制俯仰/横滚方向平动，空格键翻转 `arm_toggle`），在 `/offboard_velocity_cmd` 发布累积 `Twist` 速度并向 `/arm_message` 发布 `Bool`。
3. **Offboard 控制与状态机节点（`velocity_control.py`）**：`OffboardControl` 类维护两个定时器：
   - `arm_timer_callback`（10 Hz）：实现 `IDLE -> ARMING -> TAKEOFF -> LOITER -> OFFBOARD` 有限状态机，在起飞切入悬停（`NAVIGATION_STATE_AUTO_LOITER`）后发送 `VEHICLE_CMD_DO_SET_MODE` 切入 Offboard。
   - `cmdloop_callback`（50 Hz）：将收到的 FLU 速度转换到 PX4 NED 坐标系，利用 `/fmu/out/vehicle_attitude` 计算的 `trueYaw` 旋转到世界系，持续发布 `/fmu/in/offboard_control_mode`（仅使能 `velocity = True`）与 `/fmu/in/trajectory_setpoint`（位置与加速度填 `NaN`，仅填速度与偏航角速率 `yawspeed`）。
4. **RViz 可视化节点（`visualizer.py`）**：`PX4Visualizer` 订阅 `/fmu/out/vehicle_attitude`、`/fmu/out/vehicle_local_position` 与 `/fmu/in/trajectory_setpoint`，完成 NED 到 ENU 的符号转换后，以 20 Hz 发布 `PoseStamped`、历史 `Path` 与速度箭头 `Marker`。

### 系统运行与数据流

```mermaid
flowchart LR
    K["control.py (键盘输入)"] -->|"/arm_message & /offboard_velocity_cmd"| VC["velocity_control.py (FSM + 坐标变换)"]
    VC -->|"/fmu/in/offboard_control_mode & trajectory_setpoint & vehicle_command"| DDS["MicroXRCEAgent (UDP 8888)"]
    DDS <--> PX4["PX4 SITL (gz_x500)"]
    PX4 -->|"/fmu/out/vehicle_status & attitude & local_position"| VC
    PX4 --> VIZ["visualizer.py (NED->ENU 转换)"]
    VIZ --> RVIZ["rviz2 可视化"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "offboard_velocity_control.launch.py"
    participant Proc as "processes.py (DDS + Gazebo)"
    participant Teleop as "control.py (teleop_twist_keyboard)"
    participant Ctrl as "velocity_control.py (OffboardControl)"
    participant PX4 as "PX4 SITL / MicroXRCEAgent"
    participant Viz as "visualizer.py (PX4Visualizer)"
    Launch->>Proc: 启动 MicroXRCEAgent 与 make px4_sitl gz_x500
    Launch->>Teleop: 在 gnome-terminal 启动键盘监听
    Launch->>Ctrl: 启动 OffboardControl 节点
    Launch->>Viz: 启动 PX4Visualizer 与 rviz2
    Teleop->>Ctrl: 按空格发布 /arm_message=True
    loop arm_timer_callback (0.1s)
        Ctrl->>PX4: 发送解锁 (ARM) 与起飞 (NAV_TAKEOFF) 指令
        PX4-->>Ctrl: /fmu/out/vehicle_status 反馈进入 AUTO_LOITER
        Ctrl->>PX4: 发送 VEHICLE_CMD_DO_SET_MODE 切入 OFFBOARD
    end
    Teleop->>Ctrl: WASD/方向键发布 /offboard_velocity_cmd (Twist)
    loop cmdloop_callback (0.02s)
        Ctrl->>Ctrl: FLU->NED 转换并按 trueYaw 旋转至世界速度
        Ctrl->>PX4: 发布 OffboardControlMode 与 TrajectorySetpoint
        PX4-->>Viz: 回传姿态与本地位置供 RViz2 绘制轨迹
    end
```

> 图依据：本时序图依据 `px4_offboard/launch/offboard_velocity_control.launch.py`、`px4_offboard/px4_offboard/processes.py`、`control.py`、`velocity_control.py` 与 `visualizer.py` 中的实际节点与话题回调绘制。

## 工程实践

- **版本与工作区绑定**：文档要求搭配 Ubuntu 22.04、ROS 2 Humble 及 `release/1.15` 分支的 `PX4-Autopilot` 与 `px4_msgs` 编译运行；工作区需同时构建 `px4_msgs` 与 `px4_offboard`。
- **路径与桌面环境假设**：`processes.py` 硬编码依赖 `gnome-terminal` 且假定 PX4 源码位于 `~/PX4-Autopilot`；关闭仿真时需在 Gazebo 终端按 `Ctrl+C`，避免 `gz_x500` 残留后台。
- **配置一致性细节**：`control.py` 累计叠加按键增量输出速度（无按键归零逻辑），`px4_offboard/setup.py` 中的 `entry_points` 保留了已不存在的 `offboard_control` 入口，且 `package.xml` 标为 `BSD-3` 而 `setup.py` 元数据仍为 `TODO`。此外无 QGroundControl 连接时可能需将 PX4 参数 `NAV_DLL_ACT` 设为 `0`。

## 局限

本页基于提交 `65786c1b5386` 的源码与配置文件静态核对，未实际安装 ROS 2 Humble、编译 `px4_msgs`、运行 Gazebo SITL 仿真或部署至真机飞控；示例代码本身未包含真实飞行器所需的严格安全围栏与完整失效保护，不可直接作为真机飞行安全验证依据。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example)
- [核对的 README](https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example/blob/65786c1b5386c2d20bc256f027b6991030cc610c/README.md)
- [ROS 2 启动文件](https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example/blob/65786c1b5386c2d20bc256f027b6991030cc610c/px4_offboard/launch/offboard_velocity_control.launch.py)
- [Offboard 速度控制核心节点](https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example/blob/65786c1b5386c2d20bc256f027b6991030cc610c/px4_offboard/px4_offboard/velocity_control.py)
- [键盘遥操作节点](https://github.com/ARK-Electronics/ROS2_PX4_Offboard_Example/blob/65786c1b5386c2d20bc256f027b6991030cc610c/px4_offboard/px4_offboard/control.py)
- [档案与版本信息](../../sources/repos/repo-ark-electronics-ros2-px4-offboard-example.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
