---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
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
  - ../../sources/repos/engineai_ros2_workspace.md
summary: "engineai_ros2_workspace 提供众擎人形产品的 ROS 2 消息契约、关节桥接和模式对应的上位机示例。"
institutions:
  - engineai
original:
  - ../../sources/repos/engineai_ros2_workspace.md
---

# 众擎人形接口示例：engineai_ros2_workspace

## 一句话定义

engineai_ros2_workspace 提供众擎人形产品的 ROS 2 消息契约、关节桥接和模式对应的上位机示例。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| DDS | Data Distribution Service | 消息中间件标准 |

## 为什么重要

同一消息类型并不意味着实机处于接收模式，且项目文档限制模拟器验证的运行方式。

## 核心原理

Python 关节桥示例读取关节与运动状态，等待首帧后建立轨迹和定时器；运行时检查 joint bridge 状态并向对应接收方发布关节消息。RL launch 是单独入口。

## 源码运行时序图

以下为[固定提交](https://github.com/engineai-robotics/engineai_ros2_workspace/tree/42c0f1227058adb55b0455bd1b724e5428c91448)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as 接口示例节点
    participant B as 关节与模式订阅
    participant C as 命令发布器
    A->>B: 等待状态，检查当前模式
    B->>C: 首帧后按定时器组织命令
    C-->>A: 向该模式的消息接口发布
```

## 工程实践

部署规划应按型号、仿真和硬件模式分别审查 YAML、消息字段、关节顺序与中间件参数，不跨版本复用现成配置。

## 局限与风险

- 固定 README 说明模拟器当前仅支持 joint bridge；不据此宣称完整运动控制器已发布或可直接用模拟验证所有实机模式。
- 根目录 BSD 3-Clause；外部仿真器、模型和固件另核。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人运控软件架构](../methods/robot-control-architecture.md)
- [人形运动](../tasks/humanoid-locomotion.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/engineai_ros2_workspace.md)
- [官方项目仓库](https://github.com/engineai-robotics/engineai_ros2_workspace)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/engineai-robotics/engineai_ros2_workspace/blob/42c0f1227058adb55b0455bd1b724e5428c91448/src/interface_example/launch/rl_basic_example.launch.py)
