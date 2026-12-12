---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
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
  - ../../sources/repos/rohand_ros_pkg.md
summary: "rohand_ros_pkg 为 ROHand 多款型号提供独立 Modbus、SerialCtrl 和 CAN 适配入口。"
institutions:
  - ohand
original:
  - ../../sources/repos/rohand_ros_pkg.md
---

# 傲意灵巧手 ROS 装配包：rohand_ros_pkg

## 一句话定义

rohand_ros_pkg 为 ROHand 多款型号提供独立 Modbus、SerialCtrl 和 CAN 适配入口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

不同协议与设备类型的命令和反馈不共享同一契约，不能只按串口名替换启动。

## 核心原理

Lite S001 的 Modbus 节点独立处理关节目标回调与后台轮询，后者读寄存器并发布 joint state；该函数的力寄存器示例被注释，不应宣称同时输出力反馈。

## 源码运行时序图

以下为[固定提交](https://github.com/oymotion/rohand_ros_pkg/tree/2f7dd3566af90804c880663517c0726ca0dae81a)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as ROS 上层
    participant B as Lite S001 Modbus 节点
    participant C as 手部寄存器接口
    A->>B: 关节目标回调与状态轮询并行
    B->>C: 轮询读关节寄存器
    C-->>A: 发布关节状态但该分支不填力反馈
```

## 工程实践

按设备工具的协议设置选择入口，核对设备 ID、消息映射及目标回调和状态线程的职责。

## 局限与风险

- README 混有 ROS 1 命令及特定 ROS 2 示例；此处所核对的 Modbus 脚本用 rospy，不从一个节点外推所有 ROS 版本与型号。
- 根目录 MIT；硬件、固件与依赖条款另查。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [机器人操作](../tasks/manipulation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/rohand_ros_pkg.md)
- [官方项目仓库](https://github.com/oymotion/rohand_ros_pkg)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/oymotion/rohand_ros_pkg/blob/2f7dd3566af90804c880663517c0726ca0dae81a/scripts/roh_lites001_node/rohand_modbus_lites001.py)
