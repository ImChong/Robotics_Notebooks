---
type: entity
project_id: webots
code: https://github.com/cyberbotics/webots
title_en: "Webots: 3D Robot Simulation and ROS 2 Closed-Loop Integration"
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, linux-foundation]
status: complete
updated: 2026-11-29
summary: "桌面三维机器人仿真器；用 Webots 世界、设备和控制器搭建闭环，并借助独立的 webots_ros2 驱动让仿真与真机共享上层 ROS 2 接口。"
related:
  - ../concepts/sim2real.md
  - ./ros2-control.md
  - ./isaac-lab.md
  - ./humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
  - ./omnisim.md
  - ./tita-rl.md
sources:
  - ../../sources/repos/webots.md
  - ../../sources/repos/webots_ros2.md
  - ../../sources/blogs/guyueju_webots_ros2_2026_11_29.md
  - ../../sources/repos/humanoid-motion-intelligence.md
  - ../../sources/repos/omnisim.md
original:
  - ../../sources/repos/webots.md
  - ../../sources/repos/webots_ros2.md
  - ../../sources/blogs/guyueju_webots_ros2_2026_11_29.md
---

# Webots：三维机器人仿真与 ROS 2 闭环接入

## 一句话定义

Webots 是可交互编辑世界、传感器和控制器的三维仿真器；`webots_ros2` 是独立维护的 ROS 2 桥，能让上层导航或控制节点通过明确接口连接仿真设备。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| ROS | Robot Operating System | 消息、服务与工具链 |
| URDF | Unified Robot Description Format | 机器人结构、惯性、视觉和碰撞描述 |
| TF | Transform Framework | 带时间戳的坐标系变换 |
| RTF | Real-Time Factor | 仿真时间相对墙钟的推进倍率 |

## 为什么重要

同一个[导航方法](../methods/a-star.md)可以接仿真或物理底盘，前提是约定输入和输出，而不是依赖特定模拟器的轮子 API。仿真先隔离话题、坐标、控制方向等集成错误，再按 [Sim2Real](../concepts/sim2real.md) 核对真实延迟、滑移与传感器偏差。

## 主要技术路线（核心机制）

- **场景与设备分离。** `.wbt` 包含世界、`Robot`、`Solid` 和马达/传感器；视觉外观与 `boundingObject` 碰撞几何分开。URDF 可用于导入或挂接驱动描述，但要复核关节轴、碰撞与惯性，转换不等于模型已对齐。
- **闭环接口由插件定义。** 以官方 TurtleBot3 示例为例，桥接 URDF 配置雷达的 `/scan`，启动文件配置差速控制器的命令和里程计重映射。该工程通过 [ros2_control](./ros2-control.md) 驱动速度接口，不要求上层回调直接访问模拟马达。
- **区分不同周期。** 世界 `basicTimeStep` 是仿真步进尺度；控制更新率、传感器采样、ROS 2 定时器和墙钟 RTF 是不同量。调试时用 `/clock`、`use_sim_time` 和消息时间戳确认实际刷新。

### 流程总览

```mermaid
flowchart LR
    WORLD["世界与机器人：关节、碰撞、传感器"] --> BRIDGE["Webots 驱动与插件"]
    BRIDGE --> OBS["激光、里程计和 TF"]
    OBS --> CTRL["ROS 2 导航或控制节点"]
    CTRL --> CMD["速度命令"]
    CMD --> BRIDGE
    BRIDGE --> MOTOR["轮关节速度接口"]
    MOTOR --> WORLD
```

## 源码运行时序图

以下对齐 [固定版本的官方 TurtleBot3 实现](../../sources/repos/webots_ros2.md)，不是公众号片段的运行路径。

```mermaid
sequenceDiagram
    participant L as robot_launch.py
    participant W as WebotsLauncher 与世界
    participant D as WebotsController 与 WebotsNode
    participant C as ros2_control 与差速控制器
    participant N as ROS 2 上层节点
    L->>W: 启动 turtlebot3_burger_example.wbt 与 Supervisor
    L->>D: 连接 TurtleBot3Burger 并提供 URDF 与控制参数
    D-->>L: 控制器连接后启动差速控制器和关节状态广播
    loop 仿真步进
        D->>W: wb_robot_step
        W-->>D: 更新传感器及关节状态
        D-->>N: 雷达插件发布 scan
        N->>C: 发送重映射的速度命令
        D->>C: 控制插件执行周期门控的 read、update、write
        C->>W: 通过硬件接口写轮关节速度
        C-->>N: 反馈里程计和控制器配置的 TF
    end
```

## 工程实践

1. **先跑官方差速包。** 在匹配的 ROS 2 与 Webots 环境安装示例包后执行 `ros2 launch webots_ros2_turtlebot robot_launch.py`。用 `ros2 topic info /cmd_vel` 确认实际类型，再检查 `/scan`、`/odom`、`/clock` 和 TF；按发行版与配置区分 `Twist` 和 `TwistStamped`，不要仅凭话题名判断。
2. **先验方向再闭环。** 若自行实现差速控制，轮半径为 r、轮距为 L 时，左右轮角速度分别是 (v−ωL/2)/r 和 (v+ωL/2)/r。前半式的分子是 m/s，不是马达 `setVelocity` 要的 rad/s。还需核对左/右轮关节方向与限速。
3. **排查无数据与坐标错误。** 检查设备名、enable、参数和订阅条件。例如示例雷达设有 `alwaysOn=false`，不能把无订阅的空闲状态直接判成驱动失效；检查雷达 frame、odom 至机身的 TF、时间戳与重复发布者。
4. **区分启用和可运行。** 古月居的 Python 片段仅算差速并打印，马达调用为注释，不能作为完整驱动。本文核对官方运行链路和配置，未在本次入库实际启动 ROS 2/Webots。
5. **开源状态。** Webots 主仓与 ROS 2 桥均公开，具体支持版本和安装方式以各自官方文档为准。

## 局限与风险

- 话题名称相同并不保证消息类型、单位、坐标和 QoS 一致。迁移实机还要单独校准轮半径、有效轮距、电机响应、传感器位置及噪声。
- 简化碰撞几何可减轻计算负担，但可能改变接触或稳定性。不要用更高渲染帧率推断控制更快。
- [OmniSim](./omnisim.md) 是 Webots 的独立 fork，以 Newton 和 HTTP/MCP 为重点，不等同于 Cyberbotics 的 ROS 2 接入方案。

## 关联页面

- [Sim2Real](../concepts/sim2real.md) · [Sim2Real 纵深 Stage 1](../../roadmap/depth-sim2real.md)
- [ros2_control](./ros2-control.md) · [PID 控制](../methods/pid-control.md)
- [Isaac Lab](./isaac-lab.md) · [tita_rl 的 Webots 仿真链路](./tita-rl.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md) · [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)

## 参考来源

- [Webots 官方仓与历史策展归档](../../sources/repos/webots.md)
- [Webots ROS 2 官方源码](../../sources/repos/webots_ros2.md)
- [古月居 ROS 2 仿真实战正文核对](../../sources/blogs/guyueju_webots_ros2_2026_11_29.md)
- [OmniSim 独立来源归档](../../sources/repos/omnisim.md)

## 推荐继续阅读

- [ROS 2 Humble Webots 入门（官方文档源）](https://github.com/ros2/ros2_documentation/blob/humble/source/Tutorials/Advanced/Simulators/Webots/Setting-Up-Simulation-Webots-Basic.rst)
- [Webots ROS 2 官方源码与文档索引](https://github.com/cyberbotics/webots_ros2)
