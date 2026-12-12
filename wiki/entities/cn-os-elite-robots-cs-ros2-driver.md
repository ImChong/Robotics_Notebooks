---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-elite-robots-cs-ros2-driver
code: https://github.com/Elite-Robots/Elite_Robots_CS_ROS2_Driver
original:
  - ../../sources/repos/elite_robots_cs_ros2_driver.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/elite_robots_cs_ros2_driver.md
summary: "把 CS 系列硬件状态和控制接口接到 ros2_control，并分别提供真实硬件、假硬件及其他集成配置。"
institutions:
  - elite-robot
---

# Elite_Robots_CS_ROS2_Driver：艾利特 CS 系列 ROS 2 与控制器集成

## 一句话定义

**[Elite_Robots_CS_ROS2_Driver](https://github.com/Elite-Robots/Elite_Robots_CS_ROS2_Driver/tree/3e9e8ca8c9a56b5a5965d15ba4ddd751addd7c33)**：把 CS 系列硬件状态和控制接口接到 ros2_control，并分别提供真实硬件、假硬件及其他集成配置。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

真机插件经 RTSI 读关节等状态，写侧只在机器人任务为 PLAYING 且反连存在时向 SDK 下发。可从 [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 查其在公司工具链中的位置。

## 核心原理

真机插件经 RTSI 读关节等状态，写侧只在机器人任务为 PLAYING 且反连存在时向 SDK 下发。已激活的位置、速度或 Freedrive 控制器走不同写函数；无相应活动控制器时发 idle。

```mermaid
flowchart LR
    I["ROS 轨迹及控制器状态"] --> P["硬件接口与驱动分派"] --> O["SDK 与控制板"]
```

## 工程实践

区分 ROS 控制器更新、RTSI 读路径和控制器实际响应。源码创建 RTSI 接口时传入 125 Hz 目标参数，这不等于实测闭环频率。默认轨迹控制器支持速度缩放。

## 局限与风险

use_fake_hardware 选择的是另一条控制路径；不应把可视化通过当成真实工业控制器或 Gazebo 动力学验证。

这里是固定源码的阅读核对，未运行代码或连接机器人。固定树无根 LICENSE，核对的七个 ROS 包各有 Apache-2.0 LICENSE；第三方 SDK 应对照自己的根 MIT。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant A as ROS 2 轨迹控制器
    participant B as Elite CS 硬件插件
    participant C as Elite SDK
    A->>B: controller manager 周期更新
    B->>C: RTSI 读取状态
    C-->>B: 关节状态与任务状态
    B-->>A: 导出状态及速度缩放
    B->>B: 检查任务状态及反连
    B->>C: 合条件时下发位置速度或 idle
```

图依据：[固定提交 3e9e8ca8](https://github.com/Elite-Robots/Elite_Robots_CS_ROS2_Driver/tree/3e9e8ca8c9a56b5a5965d15ba4ddd751addd7c33)。完整仓库 README 与七个包许可证、elite_control.launch.py、control_node、组件装载、硬件接口 read/write 及速度缩放控制器相关代码。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与运行接口。

## 源码运行时序图

入口：`ros2 launch eli_cs_robot_driver elite_control.launch.py robot_ip:=... local_ip:=... cs_type:=...`（真机，`use_fake_hardware:=false`）

```mermaid
sequenceDiagram
    participant L as elite_control.launch.py
    participant CM as eli_ros2_control_node (control_node.cpp)
    participant HW as EliteCSPositionHardwareInterface (hardware_interface.cpp)
    participant D as ELITE::EliteDriver / RtsiIOInterface (Elite CS SDK)
    participant CL as eli_components_loader (load_components.cpp)
    participant SP as controller_manager spawner
    participant JTC as scaled_joint_trajectory_controller
    participant R as 艾利特 CS 控制器

    L->>CM: 启动，传入 robot_description + controllers yaml
    L->>CL: 启动，参数 robot_ip
    CL->>CL: 加载 DashboardClient / PrimaryClient / ScriptNode 三个节点并 spin
    L->>SP: spawn joint_state_broadcaster、io_and_status_controller 等
    L->>SP: spawn 初始关节控制器
    CM->>HW: on_init / on_configure
    HW->>D: rtsiInit(robot_ip)，连接 RTSI 并读 output/input recipe
    HW->>D: make_unique EliteDriver(driver_config_)
    D-->>R: 按 driver_config_ 的 script_sender/reverse/trajectory 端口与机器人交互（细节在 SDK 内，未读）
    HW->>HW: on_configure 末尾启动 asyncThread
    loop 控制周期 (cm->read / update / write)
        CM->>HW: read()
        HW->>D: RTSI getActualJointPositions / Velocity / TCPPose ...
        CM->>JTC: update()（按 speed scaling 采样轨迹）
        CM->>HW: write()
        alt 任务 PLAYING 且机器人已连接
            HW->>D: writeServoj / writeSpeedj / writeFreedrive
            D->>R: 经 reverse 端口下发指令
        else
            HW->>D: writeIdle
        end
    end
    Note over HW,D: IO、payload、speed scaling、freedrive、resend_external_script<br/>等异步命令在 write()/updateAsyncIO() 中转发给 EliteDriver / RTSI
```

图依据：Elite-Robots/Elite_Robots_CS_ROS2_Driver@3e9e8ca，读过 `eli_cs_robot_driver/launch/elite_control.launch.py`、`src/control_node.cpp`、`src/hardware_interface.cpp`（on_configure/read/write 部分）、`src/load_components.cpp`、`CMakeLists.txt`、`doc/Usage_CN.md`（启动命令）、`eli_cs_controllers/src/scaled_joint_trajectory_controller.cpp`（头部）。reverse 端口脚本下发的细节在 SDK（见 Elite_Robots_CS_SDK 页），此处未读 SDK 内部。

## 参考来源

- [Elite_Robots_CS_ROS2_Driver 源码归档](../../sources/repos/elite_robots_cs_ros2_driver.md)（<https://github.com/Elite-Robots/Elite_Robots_CS_ROS2_Driver>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- [官方固定提交 3e9e8ca8](https://github.com/Elite-Robots/Elite_Robots_CS_ROS2_Driver/tree/3e9e8ca8c9a56b5a5965d15ba4ddd751addd7c33)

## 推荐继续阅读

- [艾利特机器人 官方组织](https://github.com/Elite-Robots)
