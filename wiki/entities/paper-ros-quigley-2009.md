---
type: entity
project_id: ros-quigley-2009
code: https://github.com/ros/ros_comm
project: https://www.ros.org/
tags: [paper, middleware, robot-software, ros, stanford, usc]
status: complete
updated: 2026-12-25
venue: "ICRA Workshop on Open Source Software, 2009"
summary: "ROS 早期论文将异构机器人软件拆分为薄封装节点与可复用库，用 master 名称服务协调点对点消息、同步 service、启动及记录回放工具。"
original: ../../sources/papers/ros_quigley_icra_2009.md
sources:
  - ../../sources/papers/ros_quigley_icra_2009.md
related:
  - ../methods/robot-software-integration.md
  - ../methods/robot-control-architecture.md
  - ./paper-ros2-macenski-2022.md
  - ../concepts/ros2-basics.md
---

# ROS：开源机器人操作系统（Quigley 等，2009）

## 一句话定义

ROS 是运行在主机操作系统之上的机器人通信与集成框架；2009 年论文强调把独立算法库组合成异构分布式节点图，而非实现一个内核级 OS。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ROS | Robot Operating System | 机器人软件通信与集成系统 |
| IDL | Interface Definition Language | 跨语言消息结构定义 |
| RPC | Remote Procedure Call | 同步远程请求/响应 |
| TF | Transform | 随时间维护坐标变换关系 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 斯坦福大学、Willow Garage、南加州大学 |
| 作者 | Morgan Quigley 等9人 |
| 出处 | ICRA 2009 Open Source Software Workshop |

## 为什么重要

大型机器人往往由多团队开发视觉、规划、状态估计和驱动。稳定接口使模块能够单独调试、替换、记录和复现。该设计比把算法、网络和调试工具堆成一个进程更利于多人合作。

## 核心原理

- Master 提供名称服务，发布者与订阅者发现彼此后协商直接连接；中心服务负责发现、不等于中心转发。
- Topic 支持异步一对多或多对多数据流，service 使用定型请求/响应；节点空间和 launch 文件可组合多个相同子系统。
- 用语言中立的 IDL 生成类型代码，减少手写编解码；把驱动和算法放独立库，节点只做薄封装；用 CMake、包依赖工具维护构建。
- 记录与回放复用消息通路，rviz 和 rostopic 为调试提供观测入口，tf 将多个坐标变换组织为树。

```mermaid
flowchart LR
  A["传感器节点"] -->|注册| M["Master 名称服务"]
  B["算法节点"] -->|注册与查询| M
  A -->|点对点 topic| B
  B --> C["规划与控制节点"]
  A --> D["记录与回放"]
  B --> E["可视化与调试"]
```

## 源码运行时序图

后期 Noetic 官方教程 `ros_tutorials/roscpp_tutorials/talker/talker.cpp`（非 2009 当年版本）。源码内注释明确说明注册与 P2P 协商；10Hz 为教程循环设定，不是 ROS 上限。

```mermaid
sequenceDiagram
  autonumber
  participant T as talker
  participant M as ROS master
  participant L as listener
  T->>T: ros::init 和 NodeHandle
  T->>M: advertise chatter
  L->>M: 注册订阅
  M-->>L: 返回发布者信息
  L->>T: 协商连接
  loop 10Hz 教程循环
    T-->>L: publish 定型 String
    T->>T: spinOnce 和 sleep
  end
```

## 工程实践

- 定义消息契约和时间戳、坐标系；通过记录的消息回放复现处理链。
- 记录并固定实际 ROS 发布版和节点参数；历史命令与包工具不可直接照搬现代 ROS2。
- 2009 的开源 SourceForge 实现已变迁，当前 ros_comm 为只读归档；未进行软件运行。

## 设计示例与通信评测对比

论文 §IV 以进程启动、记录回放和动态坐标变换展示模块如何协作。后续的 [ROS2 设计论文](paper-ros2-macenski-2022.md) 给出同进程和跨进程通信实测。对两代系统的延迟或实时性作定量比较需要在相同条件下另做试验。

## 局限与风险

这是设计与示例论文，不是网络延迟或硬实时控制性能的受控实验。Master 为名称发现的单点；ROS1 无现代 ROS2 集成安全机制。部件许可证相互独立，勿把进程隔离误认为法律判定。

## 结论

- 先把消息语义、节点职责与调试证据分离，再选通信实现。
- P2P 数据流不代表无中心发现；区分数据路径与控制路径。
- 对现代产品，进一步核对 ROS2 的发现、QoS、生命周期与安全边界。

## 关联页面

- [机器人软件系统集成](../methods/robot-software-integration.md)：对照消息契约、可用性、时间戳与联调排障。
- [机器人控制系统架构](../methods/robot-control-architecture.md)：把中间件消息路径与实际控制/执行器循环分开。

- [ROS2 2022 论文](./paper-ros2-macenski-2022.md)
- [ROS2 基础](../concepts/ros2-basics.md)

## 参考来源

- [原始论文及版本核查](../../sources/papers/ros_quigley_icra_2009.md)

## 推荐继续阅读

- [Stanford 作者 2009 原文 PDF](https://ai.stanford.edu/~ang/papers/icraoss09-ROS.pdf)（已下载与通读）
- [ROS Noetic 教程代码](https://github.com/ros/ros_tutorials/tree/noetic-devel)
