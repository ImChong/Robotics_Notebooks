---
type: entity
project_id: rt-agv
code: https://github.com/userjia123/RT-AGV
repository_owner: userjia123
tags: [repo, mobile-robot, ros, pid, navigation, embedded]
status: complete
updated: 2026-12-30
summary: "ROS Noetic 上位任务、Web巡检与STM32/RT-Thread的麦轮速度闭环集成；录播可独立浏览，实际导航须外部定位与规划栈。"
original: ../../sources/repos/rt-agv.md
sources:
  - ../../sources/repos/rt-agv.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../methods/pid-control.md
---

# RT-AGV：ROS 与 RT-Thread 四轮运输巡检系统

[代码](https://github.com/userjia123/RT-AGV) · [中文使用指南](https://github.com/userjia123/RT-AGV/blob/6006d3d64fa20cea32885e0384acaa70bd8ffa99/docs/guide-zh.md)

## 一句话定义

面向工位间运输与巡检的四轮移动机器人工程，串联网页任务管理、ROS 1导航接口、STM32速度伺服和巡检日志。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| AGV | Automated Guided Vehicle | 自动导引车 |
| PID | Proportional Integral Derivative | 比例积分微分控制 |
| UART | Universal Asynchronous Receiver Transmitter | 异步串行通信 |

## 为什么重要

可以把导航任务编排、地图与定位、速度指令和电机闭环分层学习，区分日志回放与真实闭环验收。

## 核心机制

1. Vue 3与rosbridge提供地图、巡检点与任务发布；Express独立存取地图、快照及日志。
2. 前端逐点发布目标，后端则向任务执行器发送任务，由ROS导航结果驱动下一点。实际move_base、定位、里程计和传感器须外部配置。
3. STM32F407上RT-Thread rosserial解析Twist，队列传给底盘线程，经麦轮运动学、四轮编码器反馈和增量PID输出PWM。代码名义PID周期20ms、rosserial每轮休眠100ms；后者不等于实测反馈频率。

```mermaid
flowchart LR
  U["Vue 操作界面"] --> B["rosbridge"]
  U <--> L["Express 日志与地图"]
  B --> T["ROS 任务执行器"]
  B --> N["move_base"]
  T --> N
  N --> T
  N --> S["rosserial / Twist"]
  S --> P["STM32 麦轮速度 PID"]
  P --> F["编码器与 IMU"]
  F --> P
  F --> S
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as Web
  participant R as TaskExecutor
  participant N as move_base
  participant M as RT-Thread
  U->>R: task_command
  R->>N: next PoseStamped
  N->>M: cmd_vel via rosserial
  M->>M: 20ms nominal wheel PID
  N->>R: navigation result
  R->>U: task_status
```

## 工程实践

先用34个日志文件的录播理解任务和地图，再分层验证ROS接口与底层反馈；4个日期中2026-04-15有11份，不能当任务成功率。原始TaskManager CPU队列8组断言、2 Python AST、5 JS语法检查通过（mock日志，不需要ROS）；未运行整套系统。根GPLv3、Web上游MIT及其他组件各自许可。

## 局限与风险

默认模拟车辆选择不会自动切换ROS命名空间；Python运输执行器只发送第一个目的地。浏览器演示登录与Express无鉴权写接口限定隔离开发网络。控制线程无新指令可复用上次命令，错误阈值与注释时间不符，失联制动/时间戳与实测延迟仍需独立验收。无实车成功率和定位精度报告，不将回放等同真机。

## 关联页面

- [机器人导航流程](../methods/robot-navigation-workflow.md)
- [PID 控制](../methods/pid-control.md)

## 参考来源

- [固定版本 README 与源码](../../sources/repos/rt-agv.md)

## 推荐继续阅读

- [导航纵深路线](../../roadmap/depth-navigation.md)：理解定位、任务、控制与验收边界。
