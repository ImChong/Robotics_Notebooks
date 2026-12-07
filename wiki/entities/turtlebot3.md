---
type: entity
tags: [mobile-robot, education, ros, robotis, turtlebot]
status: complete
updated: 2026-12-07
related:
  - ./robotis.md
  - ./dynamixel-sdk.md
  - ./robotis-mujoco-menagerie.md
  - ../tasks/manipulation.md
  - ../overview/robot-open-source-wechat-issue01-curator.md
  - ../concepts/ros2-basics.md
  - ../overview/robot-open-source-wechat-githubstore-18-projects.md
sources:
  - ../../sources/repos/turtlebot3-robotis.md
  - ../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue01_10_robots.md
  - ../../sources/repos/robotis-git.md
  - ../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md
summary: "TurtleBot3：ROBOTIS 与社区推动的 ROS 教育轮式移动平台，含 Burger/Waffle 等型号；eManual 与 turtlebot3 仓库为主入口。"
original:
  - ../../sources/repos/turtlebot3-robotis.md
---

# TurtleBot3

## 一句话定义

**TurtleBot3** 是 **ROBOTIS** 生态中的 **开源移动机器人** 教育平台：硬件参数、软件栈与仿真入口集中在 **[TurtleBot3 eManual](https://emanual.robotis.com/docs/en/platform/turtlebot3/overview/)**；源码在 **[ROBOTIS-GIT/turtlebot3](https://github.com/ROBOTIS-GIT/turtlebot3)**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| ROS 2 | Robot Operating System 2 | 机器人系统集成与通信的常用中间件 |

## 为什么重要

- **ROS 学习事实标准之一**：大量 SLAM / navigation 教程仍以 TurtleBot3 为硬件参照。
- **型号分叉**：Burger / Waffle / Waffle Pi 在算力与传感器配置上不同，采购前需对照 eManual。

## 核心原理 · 开源入口（策展摘录）

| 类型 | 链接 |
|------|------|
| eManual | [TurtleBot3 overview](https://emanual.robotis.com/docs/en/platform/turtlebot3/overview/) |
| GitHub | [ROBOTIS-GIT/turtlebot3](https://github.com/ROBOTIS-GIT/turtlebot3) |

## 机制与架构图

```mermaid
flowchart LR
    Docs["官方入口 (TurtleBot3 eManual + ROBOTIS-GIT/turtlebot3)"] --> HW["硬件变体 (Burger / Waffle / Waffle Pi)"]
    HW --> Stack["底层与中间件 (Dynamixel SDK + ROS 2)"]
    Stack --> Tasks["典型任务与仿真 (SLAM 建图导航 / 移动操作 / MuJoCo Menagerie)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as ros2 launch
  participant B as robot.launch.py
  participant C as robot_state_publisher
  participant D as TurtleBot3 驱动节点
  A->>B: 读取型号、端口及命名空间
  B->>C: 包含机器人描述发布入口
  B->>D: 启动配置对应的底盘节点
  D->>C: 提供关节与设备状态
```

以 TurtleBot3 ROS 2 bringup 入口为例。

> 核对依据（2026-12-07）：[`ROBOTIS-GIT/turtlebot3@c5b08c4e`](https://github.com/ROBOTIS-GIT/turtlebot3/tree/c5b08c4e58327617071a9438c8dca7d289fe480a) 的 [`README.md`](https://github.com/ROBOTIS-GIT/turtlebot3/blob/c5b08c4e58327617071a9438c8dca7d289fe480a/README.md)、[`turtlebot3_bringup/launch/robot.launch.py`](https://github.com/ROBOTIS-GIT/turtlebot3/blob/c5b08c4e58327617071a9438c8dca7d289fe480a/turtlebot3_bringup/launch/robot.launch.py)。

## 工程实践

先按底盘和 ROS 2 发行版选择 bringup 配置，随后核对串口、TF 和上层导航节点。

## 局限

Burger、Waffle 和附加传感器的硬件结构、话题和参数可能不同。迁移配置时检查型号文档。

## 关联页面

- [ROBOTIS 组织 hub](./robotis.md)
- [Dynamixel SDK](./dynamixel-sdk.md) · [MuJoCo Menagerie](./robotis-mujoco-menagerie.md)
- [Manipulation](../tasks/manipulation.md)（移动操作与导航常与此类平台绑定）
- [ROS 2 基础](../concepts/ros2-basics.md)
- [机器人开源宝库（微信策展第01期）索引](../overview/robot-open-source-wechat-issue01-curator.md)
- [Robot Navigation Workflow · 机器人导航与路径执行](../methods/robot-navigation-workflow.md)：结合 TurtleBot3 作为 ROS 2 教学移动平台的经典应用场景，梳理 SLAM 建图、路径规划与导航闭环执行流程。

## 推荐继续阅读

- [ROBOTIS eManual 下载中心](https://en.robotis.com/service/downloadpage.php?ca_id=7070)（硬件图纸与固件，以官网为准）

## 参考来源

- [ROBOTIS TurtleBot3](../../sources/repos/turtlebot3-robotis.md)

- [wechat_jixie_robot_open_source_treasury_issue01_10_robots.md](../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue01_10_robots.md)
- [sources/repos/robotis-git.md](../../sources/repos/robotis-git.md)
- [wechat_githubstore_18_open_source_robot_projects.md](../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md)（GitHubStore 18 个开源项目清单收录；索引见 [机器人开源项目 18 例](../overview/robot-open-source-wechat-githubstore-18-projects.md)）
