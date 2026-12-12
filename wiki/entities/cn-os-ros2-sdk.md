---
type: entity
tags: [repo, china-embodied-opensource, open-source, project, ti5robot]
status: complete
updated: 2026-12-12
related:
  - ../methods/robotic-manipulation-systems.md
  - ../tasks/manipulation.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/ros2_sdk.md
  - ../../sources/repos/linkerhand-ros2-sdk.md
summary: "LinkerHand ROS 2 SDK 发布多款手型的 ROS 2 节点、设备参数与控制示例。"
institutions:
  - roboterax
original:
  - ../../sources/repos/ros2_sdk.md
---

# 灵心巧手 ROS 2 SDK：LinkerHand

## 一句话定义

LinkerHand ROS 2 SDK 发布多款手型的 ROS 2 节点、设备参数与控制示例。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

手型、左右手、传输后端和压力选项需要在驱动入口对齐，否则话题存在也不代表状态与操控维度匹配。

## 核心原理

单手 launch 通过 Node 启动 `linker_hand_sdk`，传入手侧、手型、压力开关及 CAN 或 Modbus 配置；双手 README 给另一启动入口。

## 源码运行时序图

以下为[固定提交](https://github.com/linker-bot/linkerhand-ros2-sdk/tree/0035f236c98b644aba6d9e972359df3fa1af4342)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as ROS 2 launch
    participant B as linker_hand_sdk 节点
    participant C as 设备适配器
    A->>B: 传入手型和传输参数
    B->>C: 按相应配置接入设备
    C-->>A: 由 ROS 2 节点组织状态输出
```

## 工程实践

按具体手型及适配器核对参数文件，独立验证反馈与触觉选项；现场权限采用受控配置，不照搬扩大权限的安装示例。

## 局限与风险

- 支持型号随快照变化；配置允许启用压力读数并不证明实际传感器已安装或校准。
- 根目录 Apache-2.0，关联硬件、依赖和闭源组件另核。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [机器人操作](../tasks/manipulation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/ros2_sdk.md)
- [官方项目仓库](https://github.com/linker-bot/linkerhand-ros2-sdk)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/linker-bot/linkerhand-ros2-sdk/blob/0035f236c98b644aba6d9e972359df3fa1af4342/examples/setting_info/setting_info/setting_info_node.py)
