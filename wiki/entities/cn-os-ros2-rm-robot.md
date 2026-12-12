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
  - ../../sources/repos/ros2_rm_robot.md
summary: "ros2_rm_robot 集成睿尔曼机械臂的 ROS 2 驱动、模型启动、状态消息与规划示例。"
institutions:
  - realman
original:
  - ../../sources/repos/ros2_rm_robot.md
---

# 睿尔曼机械臂 ROS 2 栈：ros2_rm_robot

## 一句话定义

ros2_rm_robot 集成睿尔曼机械臂的 ROS 2 驱动、模型启动、状态消息与规划示例。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

世代间型号命名可变，且同一型号的仿真/真实模式入口不是设备能力的等价证明。

## 核心原理

`GetArmState` 示例向驱动请求关节状态、软件版本和力信息，并订阅各自结果；README 的统一入口分别列出仿真和真实机械臂配置，并说明 6fb/6f 的命名兼容。

## 源码运行时序图

以下为[固定提交](https://github.com/RealManRobot/ros2_rm_robot/tree/5f6c295d4f181c8428302e211e9cb53a4c3983bf)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as GetArmState 示例
    participant B as ROS 2 请求话题
    participant C as rm_driver
    A->>B: 发布状态与版本等查询
    B->>C: 驱动按独立结果话题回报
    C-->>A: 回调读取并输出返回字段
```

## 工程实践

按控制器版本检查型号、仿真开关与驱动地址；优先单独核对读取结果中的数组长度、单位和力坐标系。

## 局限与风险

- 不据读到六维力消息推断每个机型都具有同样传感器，也未验证实机动作。
- 根目录 Apache-2.0；固件、硬件与依赖的条款独立。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [机器人操作](../tasks/manipulation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/ros2_rm_robot.md)
- [官方项目仓库](https://github.com/RealManRobot/ros2_rm_robot)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/RealManRobot/ros2_rm_robot/blob/5f6c295d4f181c8428302e211e9cb53a4c3983bf/rm_arm_examples/get_arm_state/src/api_Get_Arm_State_demo.cpp)
