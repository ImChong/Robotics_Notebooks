---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-alicia-d-leader-ros
code: https://github.com/Synria-Robotics/Alicia-D-Leader-ROS
original:
  - ../../sources/repos/alicia-d-leader-ros.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/alicia-d-leader-ros.md
summary: "通过 ROS 1 串口读取主端舵机与夹爪按钮状态，转换并发布可由遥操上层订阅的关节消息。"
institutions:
  - xuanya
---

# Alicia-D-Leader-ROS：Alicia-D 主端遥操作 ROS 驱动

## 一句话定义

**[Alicia-D-Leader-ROS](https://github.com/Synria-Robotics/Alicia-D-Leader-ROS/tree/dd971f12cb49ae4804720f19595e22e662c6ab45)**：通过 ROS 1 串口读取主端舵机与夹爪按钮状态，转换并发布可由遥操上层订阅的关节消息。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

这个仓库提供主端状态采集，不包含从端跟踪策略。可从 [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 查其在公司工具链中的位置。

## 核心原理

这个仓库提供主端状态采集，不包含从端跟踪策略。串口线程完成有效帧筛选后，Python 节点拆分夹爪、按钮与舵机消息；状态节点按舵机到关节的映射生成 ArmJointState。

```mermaid
flowchart LR
    I["主端串口状态"] --> P["帧校验和关节映射"] --> O["ROS 关节消息"]
```

## 工程实践

目标环境为 Melodic 或 Noetic。配置串口和波特率后，先核对 /arm_joint_state 的单位和关节顺序，再接数据记录器或另一个从端驱动。固定快照的 /gripper_angle 实际消息是 Float32MultiArray（角度弧度与按钮），不是 README 表里写的 UInt32MultiArray。

## 局限与风险

兼容数组与结构化 ArmJointState 是两种输出，不意味着采集到从端执行轨迹或实现闭环跟随。

这里是固定源码的阅读核对，未运行代码或连接机器人。未见根许可证文件；ROS 包清单标为 BSD，未确认具体条款版本。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant A as 主端串口
    participant B as 串口节点与 Python 状态节点
    participant C as ROS 订阅示例
    A-->>B: 返回控制板状态帧
    B->>B: 校验帧并按命令 ID 拆分
    B->>B: 按舵机索引转换关节状态
    B-->>C: 发布 ArmJointState
    C->>C: 显示关节和按钮
```

图依据：[固定提交 dd971f12](https://github.com/Synria-Robotics/Alicia-D-Leader-ROS/tree/dd971f12cb49ae4804720f19595e22e662c6ab45)。完整 README、包清单、serial_server.launch、C++ 串口入口及读写、Python 帧分类／状态映射／读状态示例，边界止于话题。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [Teleoperation](../tasks/teleoperation.md)：对照相关方法与适用场景。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照相关方法与适用场景。

## 参考来源

- [Alicia-D-Leader-ROS 源码归档](../../sources/repos/alicia-d-leader-ros.md)（<https://github.com/Synria-Robotics/Alicia-D-Leader-ROS>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- [官方固定提交 dd971f12](https://github.com/Synria-Robotics/Alicia-D-Leader-ROS/tree/dd971f12cb49ae4804720f19595e22e662c6ab45)

## 推荐继续阅读

- [玄雅科技 官方组织](https://github.com/Synria-Robotics)
