---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-10
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/arcs_ros2_git.md
summary: "遨博智能 开源项目 arcs_ros2（工程与工具）：面向AUBO ARCS控制系统提供ROS2硬件接口、机器人描述和轨迹控制示例。…"
institutions:
  - aubo
original: ../../sources/repos/arcs_ros2_git.md
---

# arcs_ros2

## 一句话定义

**arcs_ros2** 是 [遨博智能](https://github.com/AuboRobot) 公开的 **工程与工具** 开源项目：面向AUBO ARCS控制系统提供ROS2硬件接口、机器人描述和轨迹控制示例。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 遨博智能 |
| 类别 | 工程与工具 |
| 官方组织 | https://github.com/AuboRobot、https://gitee.com/aubo-nxrobo |

```mermaid
flowchart LR
  ARCS["AUBO ARCS 控制系统"] <--> ROS["arcs_ros2<br/>(ROS 2 硬件接口 · 描述 · 轨迹示例)"]
  ROS --> INT["控制系统架构与软件系统集成"]
```

## 源码运行时序图

依据 Gitee `aubo-nxrobo/arcs_ros2` `aubo_bringup/launch/aubo.launch.py`、`aubo_servoing.launch.py` 与 `aubo_controllers`、`aubo_description` 模块结构，展示 ROS 2 Humble 下的机械臂启动、控制器加载及 MoveIt2 Servo 实时伺服流。

```mermaid
sequenceDiagram
  autonumber
  participant Launch as "aubo_bringup/launch/aubo.launch.py"
  participant Desc as "aubo_description (aubo.urdf.xacro)"
  participant Ctrl as "ros2_control & aubo_controllers"
  participant HW as "aubo_hardware (ARCS 驱动接口)"
  participant Servo as "aubo_servoing.launch.py (MoveIt2 Servo)"
  Launch->>Desc: 解析 URDF/SRDF 与 joint_limits.yaml 参数
  Launch->>Ctrl: 启动 controller_manager 并加载位置/GPIO 控制器
  Ctrl->>HW: 周期下发关节位置目标并读取机器人状态广播
  opt 实时视觉/手柄伺服模式
    Servo->>Ctrl: 将伺服速度/位姿增量发送给激活控制器
  end
```

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `arcs_ros2` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- **开源状态**：以仓库 README 与 release 为准（入库日按文章描述归纳，未逐仓 clone 验证）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与运行接口。

## 参考来源

- [arcs_ros2 源码归档](../../sources/repos/arcs_ros2_git.md)（<https://gitee.com/aubo-nxrobo/arcs_ros2.git>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [遨博智能 官方组织](https://github.com/AuboRobot)
