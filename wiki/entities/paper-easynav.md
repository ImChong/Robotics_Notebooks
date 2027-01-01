---
type: entity
project_id: easynav
institution: Intelligent Robotics Lab, Universidad Rey Juan Carlos
repository_owner: EasyNavigation
arxiv: "2611.19894"
project: https://easynavigation.github.io/
code: https://github.com/EasyNavigation/EasyNavigation
tags: [paper, repo, ros2, navigation, real-time, mobile-robot, localization, planning, safety]
status: complete
updated: 2027-01-01
summary: "EasyNav 将导航状态的有效时间与坐标系、跨组件依赖和实时调度显式化，以 ROS 2 单进程插件与共享黑板减少感知到控制命令的响应延迟。"
original:
  - ../../sources/papers/easynav-arxiv-2611-19894.md
sources:
  - ../../sources/papers/easynav-arxiv-2611-19894.md
  - ../../sources/repos/easynav.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../methods/robot-state-estimation-workflow.md
  - ./navigation2.md
  - ../concepts/ros2-basics.md
  - ../methods/robot-control-architecture.md
---

# EasyNav｜异构移动机器人实时导航架构

[论文 v1](https://arxiv.org/abs/2611.19894v1) · [官方项目](https://easynavigation.github.io/) · [主仓库](https://github.com/EasyNavigation/EasyNavigation) · [插件](https://github.com/EasyNavigation/easynav_plugins) · [PlayGrounds](https://github.com/EasyNavigation/easynav_playgrounds)

## 一句话定义

EasyNav 是西班牙 Universidad Rey Juan Carlos Intelligent Robotics Lab 的 ROS 2 导航框架，在单进程中运行生命周期节点，以共享导航状态作为感知、定位、地图、规划、控制模块的协作接口，并明确区分实时和非实时循环。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| RT / NRT | Real-Time / Non-Real-Time | 实时与非实时执行循环 |
| TF | Transform | 时序坐标变换 |
| RTTFBuffer | Real-Time Transform Buffer | EasyNav 共享TF缓冲 |
| GNSS | Global Navigation Satellite System | 卫星定位 |
| WCET | Worst-Case Execution Time | 最坏情况执行时间 |
| SLS / STO | Safely Limited Speed / Safe Torque Off | 安全通道限速/安全转矩关闭，非普通控制 |

## 为什么重要

机器人感知、定位与规划的刷新速率不一样。50Hz 指令发布可能是重复发送旧速度，而不是50次独立控制更新；以服务器“现在”的时刻代替采集时刻还会导致几何错位。EasyNav 试图把观测有效时刻、帧、兼容性和调度顺序作为导航架构设计的一部分，而非仅增加各节点频率。

## 核心原理

1. **显式黑板契约：** 论文用条目 $e=(k,v,t,f)$ 表示键、值、物理有效时刻与坐标系，插件声明读键R与写键W；每个需求键必须有活动生产者。可同时承载预测与校正、二维代价地图与三维表面/体素等表示，但插件仍须兼容具体消费的数据格式。契约自动检查仍未在论文实现。
2. **逐键时间/帧一致：** NavState锁保护每项，跨线程 get_safe 拷贝，get是引用，不能把多次 get_safe 当作跨键同刻原子快照。按数据时刻查TF，内部新变换直接进共享缓存，外部由独立线程摄入。论文容忍明确的局部时间落差，例如定位50Hz且满足更新假设时地图使用最多约20ms旧TF；该值不是过载时无条件保证。当前rolling可配置未来短外推上限（默认50ms，0禁用），须验证运动模型误差。
3. **实时/非实时循环：** 实时顺序感知→定位→控制，感知或定位新值触发可越过频率门控；非RT处理建图、目标、全局规划等，目标变化激活规划。单一进程与配置文件减少链路开销；RT FIFO优先级、PREEMPT_RT与CPU配置仍重要。
4. **最新安全/恢复层：** 当前0.5.2 SystemNode先检查安全监控、随后执行感知/定位/控制/恢复并统一发布，ControllerNode使用mux、超时、非有限值过滤、速度平滑、keepalive。恢复可改命令/请求系统动作。该软件非安全认证组件，需要独立安全通道。

## 流程总览

```mermaid
flowchart TD
  S["传感器与外部 TF"] --> P["SensorsNode"]
  T["RTTFBuffer"] <--> P
  P <--> N["NavState 单键状态"]
  L["Localizer 实时预测、校正"] <--> N
  M["MapsManager 非实时地图"] <--> N
  G["GoalManager"] <--> N
  Q["Planner 非实时规划"] <--> N
  N <--> C["Controller 实时控制提案"]
  N <--> R["Recovery 接管或覆盖"]
  C --> U["Mux 与 CommandGuard"]
  R --> U
  U --> V["速度平滑、限幅与发布"]
  X["独立安全传感器与安全通道"] --> Y["独立安全停车链"]
  X --> U
```

## 源码运行时序图

当前滚动分支 595ea396 的时序，区别于论文0.4.0 Algorithm 1。

```mermaid
sequenceDiagram
  participant S as SystemNode RT
  participant N as NavState
  participant P as Sensors Localizer
  participant C as ControllerNode
  participant R as RecoveryNode
  participant O as Velocity Output
  S->>S: safety cycle and active check
  S->>P: sensor cycle then localizer cycle
  P-->>S: perception OR localization trigger
  P->>N: update per-key state
  S->>C: internal update with trigger
  C->>N: propose only a new command
  S->>R: recovery RT cycle
  R->>N: optional override or takeover
  S->>C: publish_cmd_vel_rt
  C->>N: safe copy channel state and command
  C->>C: guard, mux, smoothing, keepalive
  C-->>O: Twist or TwistStamped
```

## 实验与评测对比

论文表II/III：EasyNav **0.4.0** 对比组成式 Nav2 **1.3.12**（作者匹配配置），不是2027年最新ROS全量版本性能。

| 指标 | 室内 EasyNav / Nav2 | 室外 EasyNav / Nav2 |
|---|---:|---:|
| 平均 CPU (%) | 24.38 / 36.01 | 20.23 / 37.64 |
| 平均内存 MB | 115.83 / 189.96 | 93.83 / 249.70 |
| 指令发布 Hz | 49.41 / 18.11 | 59.92 / 59.97 |
| 新控制更新 Hz | 23.02 / 16.23 | 59.92 / 33.14 |
| 受控阻塞反应延迟 ms | 32.97±7.20 / 377.19±80.16 | 7.86±1.94 / 70.68±16.66 |

独立复算两环境平均时延降低91.26%、88.88%，对应原均值倍率11.44、8.99。室内TurtleBot4/Raspberry Pi4，10次/框架（约9min/次）；室外Summit XL/i7-10700四核Docker环境，两框架各一次2.75km连续试验，资源数据仅描述单次运行内波动。时延另测每平台/框架20次，以注入LiDAR阻塞到首次满足停速阈值的 cmd_vel 为准，**不是真实机械制动时延**。室内 Nav2 裁剪非必要节点且心跳重新配置；双方算法与参数按论文的对称流程预匹配。论文两环境均采用costmap，未定量评估异构地图共存。

## 结论

**用显式时空状态契约和确定顺序减少调度造成的响应开销，而不是仅看指令发送频率。** 选型须分别测新控制更新率、观测年龄、迟到率、p95/p99响应、实际制动距离和独立安全通道；均值不能替代最坏时延。

## 工程实践

- 当前官方主仓 rolling SHA 595ea396、13/13包XML版本均0.5.2、Apache-2.0，最新可见tag0.5.2；截至2027-01-01主仓149 stars、25 forks，并非截图中的4.8k、1.2k或v1.0.0。旧文档标题1.0.0不等于发布版本。
- 从官方 [PlayGrounds](https://github.com/EasyNavigation/easynav_playgrounds) 开始，先核对同一平台ROS分支、插件类型、统一TF帧与数据时钟，区分模拟时钟和系统时钟；在动态遮挡、地图更新、传感器/TF延迟等工况验证配置。
- 官方 [设计](https://easynavigation.github.io/0.5.0/developer_guide/design.html) 与 [安全说明](https://easynavigation.github.io/0.5.0/developer_guide/safety.html) 区分软件防护与独立安全链。速度限值、无更新超时、NaN/Inf处理、停止回执和外部心跳检测需在集成阶段验收。
- 本次静态审读主仓关键实现与测试、独立检查包XML和复算表格；环境未安装ROS，未运行节点、Gazebo、真实硬件或官方gtest。详见 [源码归档](../../sources/repos/easynav.md)。

## 局限与风险

插件兼容性自动验证未完成，单键锁不等于跨键一致，TF过时策略和外推误差需要任务验证；未隔离触发调度的独立消融，论文比较不支持所有场景下必然快于Nav2。安全文档明确 EasyNav 非认证安全组件，尚无WCET分析。图片生产部署表述不是SIL/PL认证或所有工况验证。

## 关联页面

- [机器人导航流程](../methods/robot-navigation-workflow.md) · [机器人状态估计](../methods/robot-state-estimation-workflow.md)
- [Nav2](./navigation2.md) · [ROS2 基础](../concepts/ros2-basics.md) · [机器人控制架构](../methods/robot-control-architecture.md)

## 参考来源

- [论文原文及证据](../../sources/papers/easynav-arxiv-2611-19894.md)
- [源码、版本与测试核查](../../sources/repos/easynav.md)

## 推荐继续阅读

- [Nav2 Navigation Concepts](https://docs.nav2.org/rolling/getting_started/navigation_concepts/)
- [ROS REP 105](https://www.ros.org/reps/rep-0105.html)
