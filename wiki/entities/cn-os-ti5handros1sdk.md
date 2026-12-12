---
type: entity
tags: [repo, china-embodied-opensource, project]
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
  - ../../sources/repos/ti5handros1sdk.md
summary: "Ti5HandROS1SDK 提供 ROS 1 Noetic 工作区，演示将上层命令数组转换为灵巧手串口输出。"
institutions:
  - ti5robot
original:
  - ../../sources/repos/ti5handros1sdk.md
---

# 钛虎灵巧手历史接口：Ti5HandROS1SDK

## 一句话定义

Ti5HandROS1SDK 提供 ROS 1 Noetic 工作区，演示将上层命令数组转换为灵巧手串口输出。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

命令发出与手真正收到或执行是两个证据层；此发布更适合了解接口骨架，不可直接当作闭环驱动。

## 核心原理

键盘节点发布整数数组，`hand_control_node` 订阅 `hand_command` 并经串口发出；在当前 `send_command` 中，串口读取被注释且 `read_bytes` 固定为 0，日志不能作为设备应答证据。

## 源码运行时序图

以下为[固定提交](https://github.com/ti5robot/Ti5HandROS1SDK/tree/d56aaeb5f6cebb6eec125a7c5064a7a1351d12b8)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as 键盘发布节点
    participant B as hand_control_node
    participant C as 串口传输
    A->>B: 发布 hand_command 意图数组
    B->>C: 解析并发送串口命令
    C-->>A: 当前示例不读物理应答
```

## 工程实践

从源包和节点接口而不是仓内旧 build 文件核对 ROS 环境；测试回执与断线行为时不要把示例输出当作验收。

## 局限与风险

- 未验证设备应答、输入失配或经过现场保护的关节状态读取；此处仅为已公开控制节点的静态阅读。
- 未见固定快照根目录独立许可证，源包 `package.xml` 的 license 值为 TODO。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [机器人操作](../tasks/manipulation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/ti5handros1sdk.md)
- [官方项目仓库](https://github.com/ti5robot/Ti5HandROS1SDK)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/ti5robot/Ti5HandROS1SDK/blob/d56aaeb5f6cebb6eec125a7c5064a7a1351d12b8/hand_ws/src/hand_control/src/keyboard_publisher.cpp)
