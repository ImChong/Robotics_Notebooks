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
  - ../../sources/repos/ros_gforce.md
summary: "ros_gforce 将 OYMotion gForce-pro 的肌电与惯性数据转换为 ROS 1 消息。"
institutions:
  - ohand
original:
  - ../../sources/repos/ros_gforce.md
---

# ROS 1 腕带发布节点：ros_gforce

## 一句话定义

ros_gforce 将 OYMotion gForce-pro 的肌电与惯性数据转换为 ROS 1 消息。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| EMG | Electromyography | 肌电信号 |

## 为什么重要

发布层的节点与消息可以纳入遥操作记录；它本身不负责将原始肌电映射为关节动作。

## 核心原理

发布器 `src/gforce_pub.py` 按收到的数据类型发布肌电以及四元数、加速度、角速度等；依赖 README 指定的 bluepy，并非新的 Bleak 包。

## 源码运行时序图

以下为[固定提交](https://github.com/oymotion/ros_gforce/tree/1b91a0f4230144846ca1fc95ce5336c2823c2d00)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as 腕带
    participant B as onData 回调
    participant C as ROS 1 发布器
    A->>B: 蓝牙通知到达
    B->>C: 按数据类别构造 ROS 消息
    C-->>A: 向订阅者发布肌电或惯性观测
```

## 工程实践

从文档给出的 Ubuntu 16.04 和 ROS Kinetic 组合出发核对旧接口；迁移记录格式前检查话题、消息类型及订阅方的时间戳处理。

## 局限与风险

- 没有 ROS 2 或现代系统兼容性的静态保证；没有查到该包替上层手势分类或指令控制背书。
- 未见固定快照根目录独立许可证，`package.xml` 的 license 值为 TODO。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人传感器接入](../methods/robot-sensor-integration.md)
- [遥操作](../tasks/teleoperation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/ros_gforce.md)
- [官方项目仓库](https://github.com/oymotion/ros_gforce)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/oymotion/ros_gforce/blob/1b91a0f4230144846ca1fc95ce5336c2823c2d00/src/gforce_pub.py)
