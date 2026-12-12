---
type: entity
tags: [humanoid, hardware, open-source, robotis, ros, full-size]
status: complete
updated: 2026-12-12
related:
  - ./humanoid-robot.md
  - ../overview/robot-open-source-wechat-issue01-curator.md
  - ./robotis-op3.md
  - ../concepts/ros2-basics.md
original: ../../sources/papers/health-next200-146-robotis-thormang3.md
sources:
  - ../../sources/papers/health-next200-146-robotis-thormang3.md
  - ../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue01_10_robots.md
summary: "ROBOTIS THORMANG3：全尺寸人形开源平台，文档与资源在 eManual；手册 Markdown 位于 ROBOTIS-GIT/emanual 的 thormang3 目录。"
---

# ROBOTIS THORMANG3

## 一句话定义

**ROBOTIS THORMANG3** 是 **ROBOTIS** 的 **全尺寸人形** 开源平台：产品介绍与开发指引在 **[THORMANG3 eManual](https://emanual.robotis.com/docs/en/platform/thormang3/introduction/)**；手册源码在 GitHub **[emanual …/thormang3](https://github.com/ROBOTIS-GIT/emanual/tree/master/docs/en/platform/thormang3)**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ROS 2 | Robot Operating System 2 | 机器人系统集成与通信的常用中间件 |

## 为什么重要

- **全尺寸人形公开资料栈**：在 **硬件架构 / 电气 / ROS 接口 / 运动调试** 上提供较完整的官方叙述，适合与 **OP3** 做尺寸与维护策略对照。
- **与 ROS 生态绑定**：部署与仿真环境需严格对齐 eManual 给出的发行版与依赖。

## 开源入口（策展摘录）

| 类型 | 链接 |
|------|------|
| eManual | [THORMANG3 introduction](https://emanual.robotis.com/docs/en/platform/thormang3/introduction/) |
| 手册源码树 | [ROBOTIS-GIT/emanual/docs/en/platform/thormang3](https://github.com/ROBOTIS-GIT/emanual/tree/master/docs/en/platform/thormang3) |

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    D["THORMANG3 eManual 与手册源码 (硬件/电气/运动调试)"] --> P["ROBOTIS THORMANG3 全尺寸人形平台"]
    P --> R["ROS 接口与对齐发行版环境"]
    R --> S["全尺寸人形仿真与真机部署"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：`ROBOTIS-GIT/emanual` 中 THORMANG3 资料以硬件/装配文档为主，原始策展索引未定位独立且经核验的可运行整机控制主仓。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 关联页面

- [人形机器人](./humanoid-robot.md)
- [ROBOTIS OP3](./robotis-op3.md)
- [ROS 2 基础](../concepts/ros2-basics.md)
- [机器人开源宝库（微信策展第01期）索引](../overview/robot-open-source-wechat-issue01-curator.md)
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)：ROBOTIS THORMANG3 为全尺寸人形双足行走与全身运动调试提供了公开的硬件与软件参考平台。
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：其官方 eManual 给出了与 ROS 发行版对齐的系统接口与部署规范，便于集成传感、控制与运动调试模块。

## 推荐继续阅读

- [ROBOTIS-GIT 组织](https://github.com/ROBOTIS-GIT)（检索 `thormang3` 相关仓库）

## 参考来源

- [固定版本原文核对](../../sources/papers/health-next200-146-robotis-thormang3.md)

- [wechat_jixie_robot_open_source_treasury_issue01_10_robots.md](../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue01_10_robots.md)

## 原文核对：评测口径

厂家规格表列 29 DOF、137.5 cm、42 kg；Intel RealSense 与 Hokuyo 列为可选件，不是标准配置的承诺。

该文档为厂家配置参考，不是现代 ROS 2 兼容或所有选配件可购的保证。
