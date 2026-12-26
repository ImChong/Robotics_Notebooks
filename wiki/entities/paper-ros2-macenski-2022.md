---
type: entity
project_id: ros2-macenski-2022
arxiv: "2211.07752"
doi: "10.1126/scirobotics.abm6074"
code: https://github.com/ros2/rclcpp
project: https://docs.ros.org/
tags: [paper, middleware, ros2, dds, open-robotics, samsung]
status: complete
updated: 2026-12-25
venue: Science Robotics 2022
summary: "ROS2 设计综述：通过 RCL/RMW 分层、分布式发现、可配置 QoS、执行器与节点生命周期，支持可组合系统并量化不同进程部署方式的通信开销。"
original: ../../sources/papers/ros2_macenski_arxiv_2211_07752.md
sources:
  - ../../sources/papers/ros2_macenski_arxiv_2211_07752.md
related:
  - ../methods/robot-software-integration.md
  - ../methods/robot-control-architecture.md
  - ./paper-ros-quigley-2009.md
  - ../concepts/ros2-basics.md
---

# ROS2：设计、架构与实际应用（Macenski 等，2022）

## 一句话定义

ROS2 在 ROS1 节点与消息语义的基础上重构中间件、发现、安全及执行调度，使跨进程和跨主机集成更有弹性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DDS | Data Distribution Service | 数据分发标准 |
| RCL | ROS Client Library | 跨语言共用的 C 客户端基础层 |
| RMW | ROS Middleware | 可替换通信实现抽象 |
| QoS | Quality of Service | 可靠性、持久性、历史、寿命等通信契约 |
| SROS2 | Security for ROS 2 | 安全配置工具链 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 三星电子美国研究院、开源机器人组织 |
| 作者 | Steve Macenski、Tully Foote、Brian Gerkey、Chris Lalancette、William Woodall |
| 出处 | Science Robotics 2022 |

## 为什么重要

研究原型面向产品后，丢包、重启、资源分配、跨版本、安全认证及长时间运行成为一等问题。ROS2 分层让这些需求可按场景选择，不把整个系统绑死在单一协议。

## 核心原理

- RCLCPP / RCLPY 给不同语言接口；RCL 提供共享逻辑；RMW 适配底层通信。DDS 默认采用分布式发现并可配置 QoS。
- Topic 连续消息、Service 请求应答、Action 长任务及其反馈、取消和结果；参数/生命周期服务管理节点配置及启停状态。
- 组合节点与 intra-process 通道减少不必要序列化和复制；多进程/多主机隔离更强，但增加通信开销。
- DDS Security 涉及身份认证、访问控制和加密；SROS2 管理证书与策略。安全通信不等于机械系统安全。

```mermaid
flowchart LR
  A["应用节点"] --> B["rclcpp 或 rclpy"]
  B --> C["rcl"]
  C --> D["rmw"]
  D --> E["DDS 发现及传输"]
  B --> F["同进程优化通道"]
  E --> G["对端节点"]
  F --> G
```

## 源码运行时序图

官方 Humble `ros2/examples` 的 minimal_publisher/member_function.cpp：500ms 计时器和队列深度 10。只静态阅读，未运行。

```mermaid
sequenceDiagram
  autonumber
  participant M as main
  participant N as MinimalPublisher
  participant T as Executor Timer
  participant P as Publisher
  M->>N: rclcpp::init 并构造节点
  N->>P: create_publisher topic
  N->>T: create_wall_timer 500ms
  M->>T: rclcpp::spin
  loop 每次定时回调
    T->>N: timer_callback
    N->>P: publish String
  end
  M->>M: rclcpp::shutdown
```

## 同进程与跨进程通信评测对比

论文 Fig.3a 在 2021-09-23 Rolling/CycloneDDS、Fedora34、6核 i7-6800K 3.4GHz、32GB RAM 下对单发布/订阅对做目标 1kHz 消息吞吐实验：

| 条件 | 论文观察 |
|---|---|
| 同进程 intra-process，<8MB | 延迟 p95 <1ms，达到目标发送率 |
| 进程间，8MB | 延迟约 7.85ms，发送约 213Hz |
| 不理想网络 | Fig.3b 用 Mininet、54Mbps、1000字节消息、0–20%丢包，QoS有助于按条件取舍可靠性与吞吐 |

## 工程实践

工程上应独立记录实际消息大小、拷贝次数、端到端时延 p99、反馈频率、调度抖动；不能将消息吞吐当作真机闭环控制频率。OTTO 案例报告客户设施 100+ 机器人，累计约 200 万小时和 150 万公里，是案例陈述而非基准实验。

## 局限与风险

论文以特定硬件与 2021 软件版本做通信测试，五个案例来自访谈、代码和经验；不能直接外推到新硬件、复杂节点图或安全关键控制。DDS 的 QoS 配置仍需验证兼容性、队列深度、时钟与 OS 调度；物理安全另设限制与监督。

## 结论

- 将 DDS 配置、RMW 选择、进程部署和策略执行周期作为独立工程变量。
- 大消息优先验证传输路径与零拷贝条件；低延迟不等于确定性。
- 实际应用案例表明复用与协作价值，但不证明普遍的速度或成本收益。

## 关联页面

- [机器人软件系统集成](../methods/robot-software-integration.md)：对照消息契约、可用性、时间戳与联调排障。
- [机器人控制系统架构](../methods/robot-control-architecture.md)：把中间件消息路径与实际控制/执行器循环分开。

- [ROS1 2009 论文](./paper-ros-quigley-2009.md)
- [ROS2 基础](../concepts/ros2-basics.md)

## 参考来源

- [Science Robotics 原文及源码核查](../../sources/papers/ros2_macenski_arxiv_2211_07752.md)

## 推荐继续阅读

- [原文](https://arxiv.org/abs/2211.07752)
- [ROS2 Humble 文档](https://docs.ros.org/en/humble/index.html)
