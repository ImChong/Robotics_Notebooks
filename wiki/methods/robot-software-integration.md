---
type: method
tags: [robotics, software, integration]
status: complete
updated: 2026-12-20
summary: "把传感器、控制器和应用接起来，让问题能沿数据链路定位，让故障有明确的处理方式。"
sources:
  - ../../sources/repos/awesome-agentic-robots-survey-index.md
  - ../../sources/sites/platform-method-robot-software-integration.md
original:
  - ../../sources/sites/platform-method-robot-software-integration.md
related:
  - ../entities/tasks-md.md
  - ../concepts/ros2-basics.md
  - robot-control-architecture.md
  - robot-sensor-integration.md
---

# Robot Software System Integration · 机器人软件系统集成

## 一句话定义

把传感器、控制器和应用接起来，并提前说清楚两件事：**数据怎样才算可用，数据不可用时机器人该怎么办。**

比如，雷达话题已经出现，导航却没有更新。先确认导航节点收到消息，再查消息的采集时间、坐标系和对应的变换。**话题可见，只说明发现了接口，不代表下游能用这些数据。**

## 英文缩写速查

| 缩写 | 英文全称 | 在这里指什么 |
|---|---|---|
| ROS | Robot Operating System | 组织机器人软件组件及其通信的生态 |
| DDS | Data Distribution Service | ROS 2 常用的数据分发中间件规范 |
| QoS | Quality of Service | 交付可靠性、缓存历史等通信策略 |
| TF | Transform（ROS 2 的实现为 tf2） | 按时间查询坐标系之间的变换 |
| HIL | Hardware-in-the-Loop | 把真实硬件接入测试回路 |

## 为什么重要

联调最容易卡在两个模块的交界处。驱动正常发布，订阅端却可能因为通信配置不兼容而收不到；也可能收到了，但数据过期，或找不到采集时刻的坐标变换。先按「**收没收到 → 内容对不对 → 还来不来得及**」排查，比先重启整套系统更容易定位。

## 主要技术路线（核心机制）

### 先写清接口，再连节点

为每条话题、服务或动作接口记录：**谁发谁收、消息类型、单位、坐标系、时钟来源和允许延迟**。时间戳要写清是采集时刻还是接收时刻；还要约定超期、断连、重启后怎样处理。控制端不能只凭消息收到就继续执行。

### 按数据的用途选 QoS

ROS 2 按「发布端提供、订阅端请求」匹配 QoS。例如，只提供 `best_effort` 的发布端，不能满足要求 `reliable` 的订阅端，即使话题名称和类型都相同。反过来，提供 `reliable` 的发布端可以满足 `best_effort` 的请求，前提是其他策略也兼容。

- **可靠性**决定是否尝试补传。像点云这种更看重最新帧的数据，可以评估 `best_effort`；不要直接套到控制流。
- **历史和队列深度**决定保留多少条。使用 `keep_last` 时才用深度指定保留条数；增大队列前先确认消费端不会处理一串陈旧样本。
- **持久性**关系到晚启动的订阅端能否收到保留样本。双方采用兼容的 `transient_local` 策略时可获取保留样本；这不适合作为重放旧控制命令的理由。

```mermaid
flowchart TD
    A["定义时间、坐标和超期规则"] --> B["接入驱动并检查通信匹配"]
    B --> C["回放：核对数据和坐标变换"]
    C --> D["仿真：测试启动与重启"]
    D --> E["硬件联调：验证故障处理"]
```

## 工程实践

### 用现象决定先查哪里

- **看得到话题，节点却收不到：** 用 `ros2 topic info -v <topic>` 看端点，再核对消息类型及发布、订阅两端的 QoS。
- **收到数据，定位或导航却不更新：** 检查单位、`frame_id` 和时钟是否一致，再查采集时刻能否查到所需 TF。
- **偶尔超期，日志看不出哪里慢：** 分开记录接收、推理和入队时刻；用 [Perfetto 系统追踪](../entities/perfetto.md) 对照非硬实时边界的线程调度，区分处理慢和排队久。

### 分三步验收

1. **离线回放：** 用已知数据验证单位、时间戳和 TF；通信不通时独立检查端点是否匹配。
2. **仿真联调：** 改变节点启动顺序，重启发布端或订阅端，确认依赖未就绪时系统能等待，恢复后能重新建立连接。
3. **硬件联调：** 处理断连、反馈超期和消费变慢等情况。在安全测试条件下验证系统按约定降级；确认恢复连接不会让旧命令重新生效。

## 源码运行时序图

本页是集成方法，不对应一套统一的可运行源码。流程图是联调顺序，不是源码调用顺序。相关索引的 [README（固定版本 `6a4038a3`）](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/6a4038a38d19e9b5331b9d5e62a4360866db8c8c/README.md) 只汇编案例链接。

## 局限与风险

**可靠送达不等于按时送达。** 即使启用了可靠传输，控制端仍要检查消息是否过期。换用非 ROS 2 的中间件，端点配置会变，但时间、坐标与故障处理规则仍要明确。

## 关联页面
- [Rust 编程语言：所有权与工程工具链](../entities/rust-language.md)：Rust 用所有权和借用约束管理资源；官方 Book、Reference 与 Cargo 分别解释用法、语言规则与构建。

- [TailRemote](../entities/tailremote.md)：远程查看仿真和维护桌面，不承担机器人实时控制。
- [Beam Bots](../entities/beam-bots.md)：用 Elixir 监督树管理驱动进程，分开处理进程重启、撤防和故障确认。

- [ROS 2 基础](../concepts/ros2-basics.md)：了解节点、话题和服务。
- [机器人控制架构](robot-control-architecture.md)：明确控制链路各层的职责与时间要求。
- [机器人传感器集成](robot-sensor-integration.md)：排查时钟、外参和测量数据。
- [RoboOH 2.0](../entities/robooh.md)：了解开源鸿蒙里的本体运行时、模型推理、中间件与板级适配。
- [Multica](../entities/multica.md)：用于分派和审计研发任务，与机器人通信和控制运行时分开。
- [Keploy](../entities/keploy.md)：录制任务服务的 HTTP 请求和依赖调用，用于接口回归；不能替代 ROS 2 时序或硬件联调。
- [Redoc CE](../entities/redoc.md)：由 OpenAPI 生成上层任务服务的参考文档，不替代接口回归测试或实时控制。

## 参考来源

- [ROS 2 Design · Quality of Service Policies](../../sources/sites/platform-method-robot-software-integration.md)

## 推荐继续阅读

- [ROS 2 官方文档：QoS 策略及兼容性](https://docs.ros.org/en/rolling/Concepts/Intermediate/About-Quality-of-Service-Settings.html)
- [ROS 2 QoS 官方设计说明](https://design.ros2.org/articles/qos)

## 联调任务看板

[Tasks.md](../entities/tasks-md.md) 可以把联调卡片和检查步骤保存在独立 Markdown 文件里；卡片链接验收证据，但不代替试验日志、代码审查或变更记录。
