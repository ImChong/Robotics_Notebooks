---
type: entity
status: complete
project_id: apollo-cyber-rt
project: https://developer.apollo.auto/cyber.html
code: https://github.com/ApolloAuto/apollo/tree/v11.0.0/cyber
code_scope: cyber/
repository_owner: ApolloAuto
project_distinction: Apollo 单仓内独立文档与 API 的运行时子系统；Apollo 仓库详情覆盖构建、感知、定位、规划与控制全栈。
updated: '2026-12-16'
tags:
- repo
- baidu
- middleware
- autonomous-driving
summary: Apollo 的自动驾驶运行时，负责组件装载、消息通信、协程调度及记录回放，不负责计算感知、规划或控制算法。
original:
- ../../sources/repos/apollo-cyber-rt.md
sources:
- ../../sources/repos/apollo-cyber-rt.md
related:
- ./repo-apolloauto-apollo.md
- ../methods/robot-software-integration.md
- ../methods/robot-control-architecture.md
---

# Apollo Cyber RT：百度 Apollo 自动驾驶运行时 | Apollo Cyber RT: Autonomous Driving Runtime

## 一句话定义

Cyber RT 是百度 Apollo 的开源运行时：让感知、定位和规划等组件交换消息、按输入或定时器运行，并记录与回放数据。它不是完整自动驾驶栈，也不定义算法输出。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| DAG | Directed Acyclic Graph | 声明加载哪一个共享库、组件类及输入 Channel |
| SHM | Shared Memory | 混合传输默认的同主机跨进程路径 |
| RTPS | Real-Time Publish-Subscribe | 混合传输默认的跨主机路径 |

## 为什么重要

同一个规划组件可以部署在进程内、与上游分进程部署，或接收离线回放输入。要分开验收三件事：消息能否到达、组件何时被调度、不同传感器的时间戳是否对齐。Cyber RT 提供前两者的机制，不替业务决定第三者。

| 项 | 内容 |
| --- | --- |
| 机构 | 百度（Baidu）Apollo 团队 |
| 核对版本 | Apollo `v11.0.0`（`89a633d`），不是独立 Cyber RT 发布号 |
| 开放范围 | Apollo 主仓中的 `cyber/` 运行时、文档、示例及工具，Apache-2.0 |

## 核心机制

- **启动**：`mainboard -d <dag>` 解析 DAG，`ModuleController` 动态装载组件共享库并调用 `Initialize`。DAG 是组件装载与输入声明，不是自动求解业务依赖和截止时间的调度图。
- **通信**：Node 创建 Reader/Writer 做发布订阅，也可创建 Service/Client 做请求应答。混合模式默认按拓扑分配：同一进程走 INTRA、同机跨进程走 SHM、跨主机走 RTPS。以实际配置为准，不能把三条路径都称作零拷贝。
- **调度与输入**：普通 Component 可在数据到达时触发，TimerComponent 按周期触发。真实运行模式下，多输入 Component 接入 `DataVisitor`、`AllLatest` 与调度器：第一路触发，其他路取各自最近一条已到达的消息；任一路还没数据时不能组成一组。这不是按采样时间同步。

```mermaid
flowchart LR
  cli["mainboard + DAG"] --> load["加载共享库并初始化组件"]
  load --> sub["注册 Reader 与协程任务"]
  msg["上游 Writer"] --> transport["按拓扑选择 INTRA / SHM / RTPS"]
  transport --> cache["主输入触发 + 辅路最近消息"]
  cache --> proc["调度执行 Proc"]
  proc --> out["业务组件可发布结果"]
```

## 源码运行时序图

以 `cyber/examples/common_component_example/common.dag` 的双输入示例为例，区分启动时注册和收到消息后的回调：

```mermaid
sequenceDiagram
    participant M as mainboard / ModuleController
    participant C as CommonComponentSample
    participant V as DataVisitor / AllLatest
    participant S as Scheduler / CRoutine
    participant P as 上游 Writer
    M->>C: 加载共享库，实例化并 Initialize
    C->>C: Init 并创建两个 Reader
    C->>S: 为 DataVisitor 注册协程任务
    P->>V: /apollo/test 到达，缓存辅助输入
    P->>V: /apollo/prediction 到达，主输入触发配对
    S->>V: TryFetch 取两条消息
    S->>C: Process 调用 Proc(msg0, msg1)
    C->>C: 示例仅记录两条消息的 ID
```

依据固定版本 `mainboard/module_controller.cc`、`component/component.h`、`data/data_visitor.h`、`data/fusion/all_latest.h` 和示例 DAG；示例本身不是预测算法。

## 工程实践

先用官方 Talker/Listener 验证收发，再用双输入示例验证「只发辅路 → 不触发；发主路且辅路有值 → 触发」，最后用 `cyber_monitor` 看消息、用 `cyber_recorder` 做隔离回放。对于感知与定位融合，在业务层明确时间戳、最大允许陈旧度与超时处理；对跨进程部署另测尾时延和丢包。

## 局限与风险

记录回放不是仿真闭环，调度优先级也不等于硬实时保证。本页未实际运行示例。

## 关联页面

- [Apollo 全栈仓库](./repo-apolloauto-apollo.md)
- [机器人软件集成](../methods/robot-software-integration.md)
- [机器人控制架构](../methods/robot-control-architecture.md)

## 参考来源

- [Apollo 官方文档与 v11.0.0 源码核对记录](../../sources/repos/apollo-cyber-rt.md)

## 推荐继续阅读

- [官方快速开始](https://github.com/ApolloAuto/apollo/blob/v11.0.0/cyber/doxy-docs/source/CyberRT_Quick_Start.md)
- [官方开发者工具](https://github.com/ApolloAuto/apollo/blob/v11.0.0/cyber/doxy-docs/source/CyberRT_Developer_Tools.md)
