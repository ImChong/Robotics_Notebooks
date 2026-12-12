---
type: entity
tags: [manipulator, open-source, parol6, source-robotics, education, ros]
status: complete
updated: 2026-12-12
related:
  - ../tasks/manipulation.md
  - ../overview/robot-open-source-wechat-issue02-curator.md
  - ../concepts/ros2-basics.md
  - ./elephantrobotics-mycobot-320.md
  - ./rebot-devarm.md
sources:
  - ../../sources/sites/health-rank500-403-parol6-source-robotics.md
  - ../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue02_10_robots.md
summary: "Source Robotics PAROL6：开源桌面六轴机械臂；官网产品页、PAROL-docs 文档站与作者 PCrnjak GitHub 上的硬件/代码仓库。"
original: ../../sources/sites/health-rank500-403-parol6-source-robotics.md
---

# PAROL6（Source Robotics）

## 一句话定义

**PAROL6** 是 **Source Robotics** 推出的 **开源桌面六轴机械臂**：强调 **低成本、可 DIY、ROS 控制**；产品介绍在 **[source-robotics.com/pages/robots](https://source-robotics.com/pages/robots)**，技术文档在 **[PAROL-docs](https://source-robotics.github.io/PAROL-docs/)**，源码与硬件设计多在作者 **[PCrnjak](https://github.com/PCrnjak)** 的 GitHub 仓库中维护。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| ROS 2 | Robot Operating System 2 | 机器人系统集成与通信的常用中间件 |
| DoF | Degrees of Freedom | 六轴臂自由度；选型时对照负载与工作空间 |
| DIY | Do It Yourself | 社区自组装复现路径 |

## 为什么重要

- **教育向开源臂补充**：与 **myCobot**、[reBot-DevArm](./rebot-devarm.md) 等桌面臂并列时，PAROL6 提供另一条 **硬件开源度与社区节奏** 的对比样本。
- **文档独立站**：`PAROL-docs` 将 **组装 / 校准 / ROS** 从营销页拆离，利于长期维护。

## 开源入口（策展摘录）

| 类型 | 链接 |
|------|------|
| 官网 | [source-robotics.com/pages/robots](https://source-robotics.com/pages/robots) |
| 文档站 | [source-robotics.github.io/PAROL-docs](https://source-robotics.github.io/PAROL-docs/) |
| 作者 GitHub | [github.com/PCrnjak](https://github.com/PCrnjak) |

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    CORE["PAROL6 (Source Robotics 开源桌面六轴机械臂)"] --> DOC["PAROL-docs 文档站 (组装 / 校准 / ROS)"]
    CORE --> GIT["PCrnjak GitHub (源码与硬件设计)"]
    CORE --> WEB["官网产品页 (source-robotics.com)"]
    DOC --> ROS["ROS / ROS 2 控制与集成"]
    GIT --> DIY["低成本社区 DIY 复现"]
    ROS --> TASK["Manipulation 抓取与操作任务"]
    DIY --> TASK
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：`PAROL-docs` 官方文档站与 `PCrnjak` 组织入口在原始策展中未锁定单一经核验的可运行控制主仓。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 一手资料复核

手册将硬件 v1.1、控制板 v2.0 与 Python API v0.9.1 列为同版适用边界；以版本选择器为准，不把浏览器路径 latest 当固件最新。

官方手册不等于不同自行打印结构与负载都已实测。

## 关联页面

- [Manipulation](../tasks/manipulation.md)
- [myCobot 320](./elephantrobotics-mycobot-320.md)
- [reBot-DevArm](./rebot-devarm.md) — Seeed 更高负载开源桌面六轴对照
- [ROS 2 基础](../concepts/ros2-basics.md)
- [机器人开源宝库（微信策展第02期）索引](../overview/robot-open-source-wechat-issue02-curator.md)

- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 推荐继续阅读

- PAROL-docs 中 **ROS bringup** 章节（以站点版本为准）

## 参考来源

- [一手资料与原文核对](../../sources/sites/health-rank500-403-parol6-source-robotics.md)

- [wechat_jixie_robot_open_source_treasury_issue02_10_robots.md](../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue02_10_robots.md)
