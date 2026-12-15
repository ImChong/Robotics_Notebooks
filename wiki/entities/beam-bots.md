---
type: entity
project_id: beam-bots
tags: [repo, robotics, elixir, middleware, fault-tolerance]
status: complete
updated: 2026-12-15
summary: "James Harton 发起的 Elixir 机器人框架，按机器人拓扑组织 OTP 监督树，按路径分发消息，并将进程重启和硬件故障确认分开。"
project: https://beambots.dev/
code: https://github.com/beam-bots/bb
repository_owner: beam-bots
original: ../../sources/repos/beam-bots-bb.md
sources:
  - ../../sources/repos/beam-bots-bb.md
related:
  - ../methods/robot-software-integration.md
  - ../tasks/manipulation.md
---

# Beam Bots：用 Elixir 监督树组织机器人运行时 | Beam Bots: Resilient Robotics with Elixir

## 一句话定义

Beam Bots 是 James Harton 发起的开源机器人框架：用 Elixir 声明连杆、关节、传感器与执行器，让 OTP 监督树按机器人拓扑管理驱动与控制进程。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| OTP | Open Telecom Platform | 进程、监督与故障处理机制 |
| DSL | Domain-Specific Language | 用 Elixir 声明机器人拓扑与命令 |
| PubSub | Publish/Subscribe | 按组件路径或子树订阅消息 |
| URDF | Unified Robot Description Format | 可从机器人定义导出供外部工具消费 |

## 为什么重要

把驱动、传感器和命令进程放在不同监督分支后，单个进程崩溃不必让整个应用重启。但多路舵机共用同一电源或总线时，物理故障依然可能影响整个硬件分支。监督树解决的是软件生命周期，不是物理冗余。

## 核心原理

- **拓扑和监督树：** 核心包用 Spark DSL 声明机器人。根监督器使用 `:rest_for_one`，硬件拓扑下的连杆、关节等按独立子树管理。上游运行时失效时，依赖它的后续组件会一起重建，不承诺永远只重启一个进程。
- **命令和遥测：** `BB.Robot.Runtime` 维护运行状态，检查命令可用性，启动受监督的临时命令进程。 `BB.PubSub` 可按路径或子树分发消息，运行时订阅关节状态。
- **硬件掉线：** 拓扑监督子树耗尽重启预算后，安全控制器保留故障、尝试撤防并锁存错误。硬件检查后的故障确认和重新使能是独立动作，不能把命令或电机自动恢复运行视为默认行为。

```mermaid
flowchart TD
  A["Spark DSL：定义关节、传感器、执行器"] --> B["BB.Supervisor"]
  B --> C["运行时和命令监督"]
  B --> D["硬件拓扑监督"]
  B --> E["安全控制器"]
  D --> F["按拓扑管理驱动与传感器"]
  F --> G["PubSub：路径或子树"]
  G --> C
  D -->|"耗尽重启预算"| E
  E --> H["尝试撤防并锁存错误"]
```

## 源码运行时序图

按固定提交的 `BB.Supervisor.start_link/2`、`BB.Robot.Runtime.execute/3`、命令 `:DOWN` 监控及拓扑故障处理绘制。

```mermaid
sequenceDiagram
  participant App as 应用
  participant Sup as 根监督器
  participant Safe as 安全控制器
  participant Run as Runtime
  participant Top as 硬件拓扑监督器
  participant Cmd as 命令进程
  App->>Sup: start_link(robot, opts)
  Sup->>Safe: 注册表后启动，默认撤防
  Sup->>Run: 启动运行时
  Sup->>Top: 启动硬件拓扑
  App->>Run: execute(robot, name, goal)
  Run->>Run: 检查命令与当前状态
  Run->>Cmd: 经 DynamicSupervisor 启动临时进程
  Cmd-->>Run: 结果 / 进程退出
  opt 硬件拓扑耗尽重启预算
    Top-->>Safe: 拓扑退出通知
    Safe->>Safe: 执行撤防回调并保留错误
  end
```

## 工程实践

- 核心包是 Apache-2.0；[SO-101 的官方配套仓](https://github.com/beam-bots/bb_so101)提供对应机械臂的集成入口，不能把所有外设驱动视为核心包内置。
- 推荐先在无执行器的环境验证三类情况：子进程崩溃、总线失联、撤防回调失败。观察哪些进程重启、哪些命令被拒绝、错误是否锁存。此处未启动 Elixir、仿真或硬件。
- 与 ROS 2 / ros2_control 对比时，先确定由哪一层负责设备 IO、控制周期和安全状态，再比较消息接口；导出 URDF 不等于与 ROS 2 控制接口直接兼容。

## 局限与风险

进程监督和参数可变不等于已验证无停机固件热更新，也不保证硬实时、命令连续执行或硬件故障自动修复。撤防回调可能因通信中断而失败；软件错误状态不能代替独立急停、驱动限位和现场确认。

## 关联页面

- [机器人软件集成](../methods/robot-software-integration.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [项目官网](https://beambots.dev/)
- [核心实现及 README](https://github.com/beam-bots/bb/tree/12303b49aa5ade9c3ab0cf9e2c50c13974268b40)
- [源码核对记录](../../sources/repos/beam-bots-bb.md)

## 推荐继续阅读

先看[官方监督架构说明](https://github.com/beam-bots/bb/blob/12303b49aa5ade9c3ab0cf9e2c50c13974268b40/documentation/topics/supervision-architecture.md)，再沿着[撤防回调指南](https://github.com/beam-bots/bb/blob/12303b49aa5ade9c3ab0cf9e2c50c13974268b40/documentation/how-to/implement-safety-callbacks.md)核对实际驱动的停机行为。
