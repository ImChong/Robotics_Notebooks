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
  - ../../sources/repos/xarm_ros2.md
summary: "xarm_ros2 将 UFACTORY 机械臂接入 ROS 2 的硬件插件、控制器与 MoveIt 规划，另有 fake 和 Gazebo 示例。"
institutions:
  - zhongwei
original:
  - ../../sources/repos/xarm_ros2.md
---

# UFACTORY ROS 2 设备包：xarm_ros2

## 一句话定义

xarm_ros2 将 UFACTORY 机械臂接入 ROS 2 的硬件插件、控制器与 MoveIt 规划，另有 fake 和 Gazebo 示例。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

相同的模型和规划参数可以进入不同后端；模型可视化或 fake 响应不能证明真机指令链已经打通。

## 核心原理

移动底座示例的 fake launch 使用 `UFRobotFakeSystemHardware`，realmove 使用 `UFRobotSystemHardware`；两者都会装载模型与 MoveIt、ros2_control。仓含 SDK 子模块。

## 源码运行时序图

以下为[固定提交](https://github.com/xArm-Developer/xarm_ros2/tree/34f6b7667a47d8b2b934411701e85e76b6dab239)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as launch 入口
    participant B as 描述与控制配置
    participant C as 控制器管理器
    A->>B: 生成描述和 MoveIt 配置
    B->>C: 装载对应后端与控制器参数
    C-->>A: 根据 fake 或真实插件管理接口
```

## 工程实践

先固定 ROS 发行版分支及子模块，再分开核对 fake、Gazebo 和 realmove 的控制器名、关节和网络连接。

## 局限与风险

- 不同 ROS 发行版的配置不保证互换；插件选对也不代表实际运动或现场保护已验证。
- 根目录为 UFACTORY BSD 3-Clause 文本，第三方插件与子模块条款另查。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [机器人操作](../tasks/manipulation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/xarm_ros2.md)
- [官方项目仓库](https://github.com/xArm-Developer/xarm_ros2)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/xArm-Developer/xarm_ros2/blob/34f6b7667a47d8b2b934411701e85e76b6dab239/demo/mbot_demo/launch/mbot_moveit_realmove.launch.py)
