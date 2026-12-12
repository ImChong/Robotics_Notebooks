---
type: entity
tags: [repo, china-embodied-opensource, project]
status: complete
updated: 2026-12-12
related:
  - ../methods/robot-sensor-integration.md
  - ../tasks/teleoperation.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/xense-ros.md
summary: "xense-ros 是 xensesdk 的 ROS 1/ROS 2 封装，负责将触觉输出与设备状态打包为 ROS 话题。"
institutions:
  - qianjue
original:
  - ../../sources/repos/xense-ros.md
---

# 千觉触觉数据 ROS 桥：xense-ros

## 一句话定义

xense-ros 是 xensesdk 的 ROS 1/ROS 2 封装，负责将触觉输出与设备状态打包为 ROS 话题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

采集录包时需要区分 SDK 输出与消息封装；ROS 消息频率不等同于传感器内部帧率。

## 核心原理

ROS 2 的 `XensePublisher` 由 launch 启动，定时读取 SDK 结果并发布力阵列、合力、整流图、深度、标记点及状态；某些输出须成功读取后才发布。

## 源码运行时序图

以下为[固定提交](https://github.com/XenseRobotics/xense-ros/tree/c8395f5bc279575e6a19e36181d09d5b6e3804cf)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as ROS 2 launch
    participant B as XensePublisher
    participant C as xensesdk
    A->>B: 启动传感器节点
    B->>C: 定时通过 SDK 取选定输出
    C-->>A: 发布可用的观测和状态
```

## 工程实践

根据 ROS 版本选择 catkin 或 ROS 2 包，先测试 SDK、命名空间与状态话题，再核对订阅侧的类型和触觉时钟。

## 局限与风险

- ROS 封装无法补足设备或 SDK 本身的模型、驱动和同步边界；错误状态不代表一定持续输出其他通道。
- 未见固定快照根目录独立许可证；ROS 2 包 `package.xml` 声明 MIT，不据此替独立 SDK 下结论。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人传感器接入](../methods/robot-sensor-integration.md)
- [遥操作](../tasks/teleoperation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/xense-ros.md)
- [官方项目仓库](https://github.com/XenseRobotics/xense-ros)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/XenseRobotics/xense-ros/blob/c8395f5bc279575e6a19e36181d09d5b6e3804cf/src/xense_ros2/package.xml)
