---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-alicia-d-ros2
code: https://github.com/Synria-Robotics/Alicia-D-ROS2
original:
  - ../../sources/repos/alicia-d-ros2.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/alicia-d-ros2.md
summary: "面向 ROS 2 Humble 的 Alicia-D 串口驱动，兼有独立话题驱动和 MoveIt 2 经 ros2_control 的执行路径。"
institutions:
  - xuanya
---

# Alicia-D-ROS2：Alicia-D 机械臂 ROS 2 与 MoveIt 2 接入

## 一句话定义

**[Alicia-D-ROS2](https://github.com/Synria-Robotics/Alicia-D-ROS2/tree/2c35df8879b82b3ee0009083970d995b4d7b882a)**：面向 ROS 2 Humble 的 Alicia-D 串口驱动，兼有独立话题驱动和 MoveIt 2 经 ros2_control 的执行路径。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

MoveIt 2 实机启动会加载 robot_description、ros2_control_node、关节与夹爪控制器。可从 [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 查其在公司工具链中的位置。

## 核心原理

MoveIt 2 实机启动会加载 robot_description、ros2_control_node、关节与夹爪控制器。硬件插件把位置指令交给串口控制解析器；读取路径定期请求设备状态并使用后台线程取得的结果。

```mermaid
flowchart LR
    I["MoveIt 关节指令"] --> P["ros2_control 硬件插件"] --> O["串口状态及回传"]
```

## 工程实践

先明确使用 MoveIt 动作接口还是独立节点话题接口，避免把两者当成一条启链。控制器配置是 200 Hz，读路径请求关节状态约每 50 ms 一次；这两个配置量不等同于设备实测速率。

## 局限与风险

插件在未连接分支会复制命令为状态并返回 OK；判断实机是否执行，不能只看控制器返回成功或可视化关节变化。

这里是固定源码的阅读核对，未运行代码或连接机器人。该快照 README 有 GPL-3.0 徽章但无根 LICENSE；driver 清单为 Apache-2.0、MoveIt 清单为 BSD，不能给全仓统一许可结论。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant A as MoveIt 2 实机启动
    participant B as ros2_control 与硬件插件
    participant C as 串口和解析线程
    A->>B: 启动 manager 并依次拉起控制器
    B->>C: 已连接时写入关节及夹爪目标
    B->>C: 周期性请求关节反馈
    C-->>B: 最新已解析状态
    B-->>A: joint_state_broadcaster 报告状态
```

图依据：[固定提交 2c35df88](https://github.com/Synria-Robotics/Alicia-D-ROS2/tree/2c35df8879b82b3ee0009083970d995b4d7b882a)。完整中文 README、包清单、实机／独立节点 launch、控制器 YAML、ros2_control Xacro、硬件接口的初始化及读写、串口控制解析的对接。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械臂、末端与控制接口。

## 参考来源

- [Alicia-D-ROS2 源码归档](../../sources/repos/alicia-d-ros2.md)（<https://github.com/Synria-Robotics/Alicia-D-ROS2>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- [官方固定提交 2c35df88](https://github.com/Synria-Robotics/Alicia-D-ROS2/tree/2c35df8879b82b3ee0009083970d995b4d7b882a)

## 推荐继续阅读

- [玄雅科技 官方组织](https://github.com/Synria-Robotics)
