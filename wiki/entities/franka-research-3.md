---
type: entity
tags: [manipulator, cobot, force-control, open-source, franka, research]
status: complete
updated: 2026-12-10
summary: "Franka Research 3：Franka Robotics 七轴科研协作臂；官方 docs 站点与 frankarobotics GitHub 组织提供 libfranka、ROS 与示例。"
original: ../../sources/repos/libfranka.md
sources:
  - ../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue02_10_robots.md
  - ../../sources/repos/libfranka.md
related:
  - ../tasks/manipulation.md
  - ../overview/robot-open-source-wechat-issue02-curator.md
  - ../concepts/ros2-basics.md
  - ./kinova-gen3.md
  - ../concepts/null-space-control.md
  - ./paper-cartesian-impedance-controller.md
---

# Franka Research 3

## 一句话定义

**Franka Research 3** 是 **Franka Robotics** 面向 **科研与教育** 的 **七轴力控协作臂**：技术文档在 **[frankarobotics.github.io/docs](https://frankarobotics.github.io/docs/)**，开源 SDK 与驱动在 GitHub 组织 **[frankarobotics](https://github.com/frankarobotics)**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 软件开发工具包 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| API | Application Programming Interface | 应用程序编程接口 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| ROS 2 | Robot Operating System 2 | 机器人系统集成与通信的常用中间件 |

## 为什么重要

- **力控与接触丰富操作基线**：大量 **操作学习 / 遥操作 / Sim2Real** 论文以 Franka 为硬件参照（本仓库多处仿真与 GS 演示亦常出现 Franka 模型）。七轴笛卡尔任务剩 1 维零空间：官方 [libfranka](../../sources/repos/libfranka.md) 用 `cartesian_impedance_control` 做力矩投影，笛卡尔运动生成器用 **elbow** 参数暴露肘角；跨机型实现见 [Cartesian Impedance Controller](./paper-cartesian-impedance-controller.md)。
- **与 Kinova 对照**：两者都强调 **协作安全**，但 **力矩传感器布局与控制 API** 不同，迁移算法时需分别建模。

## 核心机制

Franka Research 3：Franka Robotics 七轴科研协作臂；官方 docs 站点与 frankarobotics GitHub 组织提供 libfranka、ROS 与示例。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 开源入口（策展摘录）

| 类型 | 链接 |
|------|------|
| 文档中心 | [frankarobotics.github.io/docs](https://frankarobotics.github.io/docs/) |
| GitHub 组织 | [github.com/frankarobotics](https://github.com/frankarobotics) |


## 源码运行时序图

入口：`./cartesian_impedance_control <robot-hostname>`（libfranka 示例 `examples/cartesian_impedance_control.cpp`，编译后运行；扭矩回调路径）。示例运行前需在 FCI 中激活并允许外部控制。

```mermaid
sequenceDiagram
    participant APP as cartesian_impedance_control main
    participant R as franka::Robot src/robot.cpp
    participant I as Robot::Impl src/robot_impl.cpp
    participant N as Network src/network.cpp
    participant CL as ControlLoop src/control_loop.cpp
    participant CB as impedance_control_callback
    participant M as franka::Model
    participant RB as Franka 机器人 FCI 服务端

    APP->>R: franka::Robot robot(argv[1])
    R->>I: Robot::Impl(make_unique Network, log_size, realtime_config)
    I->>N: Network(address, kCommandPort) 建立命令连接
    N->>RB: TCP 连接命令端口
    APP->>R: setCollisionBehavior(...)
    APP->>R: loadModel()
    R->>I: loadModel 由机器人 URDF 构造模型
    APP->>R: robot.control(impedance_control_callback)
    R->>CL: ControlLoop(impl, callback, limit_rate, cutoff_frequency)
    CL->>I: startMotion(kExternalController)
    I->>N: tcpBlockingReceiveResponse 等待 Move 响应
    N->>RB: Move 请求（外部扭矩控制）
    loop 直到回调结束或出错
        CL->>I: updateMotion 或 readOnce
        I->>N: udpBlockingReceive 读取 RobotState
        N-->>I: RobotState（q dq O_T_EE tau_J_d 等）
        I-->>CL: RobotState
        CL->>CB: createControlCommand，调用 control_callback_(robot_state, time_step)
        CB->>M: model.coriolis(robot_state)
        CB->>M: model.zeroJacobian(kEndEffector, robot_state)
        M-->>CB: coriolis 与 6x7 雅可比
        CB-->>CL: Torques tau_d（J^T 弹簧阻尼项加 coriolis）
        CL->>CL: 可选低通滤波，limitRate 限制扭矩变化率
        CL->>I: updateMotion(motion_cmd, control_cmd)
        I->>N: udpSend RobotCommand
        N->>RB: 本周期扭矩指令
    end
    CL->>I: finishMotion 结束 Move
    I->>N: tcp 请求结束并等待响应
```

图依据：frankarobotics/libfranka@e88d08f，实际读过 `README.rst`（构建与安装相关章节，grep）、`examples/cartesian_impedance_control.cpp`（main 与扭矩回调，局部阅读）、`src/robot.cpp`（`Robot` 构造与 `control` 重载，grep）、`src/robot_impl.cpp`（`Impl` 构造与 `updateMotion` / `startMotion` / `finishMotion` / `sendRobotCommand` / `receiveRobotState` 的网络调用，grep 与局部阅读）、`src/control_loop.cpp`（`loop` 与 `createControlCommand`，局部阅读）。`src/network.cpp` 的 TCP/UDP 细节与 FCI 服务端协议未展开，RobotState 字段仅按示例中的用法列出。
## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [Manipulation](../tasks/manipulation.md)
- [零空间控制](../concepts/null-space-control.md) — 7 轴肘部自运动与阻抗投影
- [Cartesian Impedance Controller](./paper-cartesian-impedance-controller.md) — 开源多机型零空间阻抗
- [Kinova Gen3](./kinova-gen3.md)
- [ROS 2 基础](../concepts/ros2-basics.md)
- [机器人开源宝库（微信策展第02期）索引](../overview/robot-open-source-wechat-issue02-curator.md)
- [Direct Force Feedback Control（直接力反馈控制）](../methods/direct-force-feedback-control.md) — 与笛卡尔阻抗路线对照接触力控制结构；具体实现还需核对 libfranka 接口与机型能力。

## 参考来源

- [wechat_jixie_robot_open_source_treasury_issue02_10_robots.md](../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue02_10_robots.md)
- [libfranka 仓库归档](../../sources/repos/libfranka.md)
- 源码核对（2026-11-02）：frankarobotics/libfranka@e88d08f，读过 README.rst（grep）、examples/cartesian_impedance_control.cpp、src/robot.cpp（grep）、src/robot_impl.cpp（grep 与局部）、src/control_loop.cpp（局部）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- `libfranka` 与 **FCI** 文档（以官方 docs 当前章节为准）
- [libfranka 仓库归档](../../sources/repos/libfranka.md)
