---
type: entity
tags: [repo, china-embodied-opensource, project]
status: complete
updated: 2026-12-12
related:
  - ../methods/robot-control-architecture.md
  - ../tasks/humanoid-locomotion.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/dobot_atom_ros2.md
summary: "dobot_atom_ros2 公开 ATOM 的 ROS 2 接口、描述资源、控制示例和 DDS 话题文档。"
institutions:
  - dobot
original:
  - ../../sources/repos/dobot_atom_ros2.md
---

# Dobot ATOM ROS 2 支持包：dobot_atom_ros2

## 一句话定义

dobot_atom_ros2 公开 ATOM 的 ROS 2 接口、描述资源、控制示例和 DDS 话题文档。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| DDS | Data Distribution Service | 消息中间件标准 |

## 为什么重要

上位机采样、底层发布和 DDS 传输不是同一时钟；可以拿只读示例单独核对双手状态接口。

## 核心原理

源码中的 `HandsStateReader` 订阅 ROS 2 `/hands/state` 并输出两侧手的状态字段；DDS 接口文档另给 `rt/hands/state` 约 125 Hz 的典型发布频率，不能拿它当本读取器的实测频率。

## 源码运行时序图

以下为[固定提交](https://github.com/Dobot-Arm/dobot_atom_ros2/tree/695c8da4bca8da43b4e2171480f3e63cc9239c0e)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as ROS 2 启动方
    participant B as HandsStateReader
    participant C as 手状态话题
    A->>B: 创建只读节点
    B->>C: 订阅双手状态
    C-->>A: 回调输出字段
```

## 工程实践

按仿真或实机的配置明确 DDS 和设备连接，并对照关节表与接口文档；先在隔离环境对比包中的读取节点和预期消息类型。

## 局限与风险

- 仿真依赖、控制器和真实力矩性能均未实测；接口文档中的周期不是现场时延保证。
- 未见固定快照根目录独立许可证；公开源码与接口文档不自动授予再分发条款。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人运控软件架构](../methods/robot-control-architecture.md)
- [人形运动](../tasks/humanoid-locomotion.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/dobot_atom_ros2.md)
- [官方项目仓库](https://github.com/Dobot-Arm/dobot_atom_ros2)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/Dobot-Arm/dobot_atom_ros2/blob/695c8da4bca8da43b4e2171480f3e63cc9239c0e/atom_control_examples/src/hands_state_reader.cpp)
