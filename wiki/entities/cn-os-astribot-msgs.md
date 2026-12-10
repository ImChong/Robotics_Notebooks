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
  - ../../sources/repos/astribot_msgs.md
summary: "星尘智能 开源项目 astribot_msgs（仿真环境）：公开星尘智能机器人软件栈使用的自定义消息定义，为仿真与上层模块通信提供接口基础。…"
institutions:
  - astribot
original: ../../sources/repos/astribot_msgs.md
---

# astribot_msgs

## 一句话定义

**astribot_msgs** 是 [星尘智能](https://github.com/Astribot-Dev) 公开的 **仿真环境** 开源项目：公开星尘智能机器人软件栈使用的自定义消息定义，为仿真与上层模块通信提供接口基础。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 星尘智能 |
| 类别 | 仿真环境 |
| 官方组织 | https://github.com/Astribot-Dev |

### 架构流程图

依据 [Astribot-Dev/astribot_msgs](https://github.com/Astribot-Dev/astribot_msgs) 仓库 README 与顶层文件结构：

```mermaid
flowchart LR
  DEF["接口定义目录: msg/ 与 srv/ 与 action/"] --> ROS1["ROS1 Noetic 构建 (CMakeLists_ros1.txt / package_ros1.xml / catkin_make install)"]
  DEF --> ROS2["ROS2 构建清单 (CMakeLists_ros2.txt / package_ros2.xml)"]
  ROS1 --> SUB["作为 Submodule 集成"]
  SUB --> SIM["astribot_simulation (仿真通信)"]
  SUB --> SDK["astribot_sdk (ros1 分支: 真机控制通信)"]
```

## 源码运行时序图

**不适用**：经核查 `Astribot-Dev/astribot_msgs` 仓库（`README.md`、`CMakeLists_ros2.txt`、`msg/*.msg`、`srv/*.srv`、`action/*.action`），该仓仅为 ROS1/ROS2 接口数据结构定义包，供上游 `astribot_simulation` 与 `astribot_sdk` 作为子模块引用，自身不包含可执行节点。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `astribot_msgs` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- **开源状态**：以仓库 README 与 release 为准（入库日按文章描述归纳，未逐仓 clone 验证）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人仿真环境集成](../methods/robot-simulation-integration.md)：了解模型、控制与仿真接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与运行接口。

## 参考来源

- [astribot_msgs 源码归档](../../sources/repos/astribot_msgs.md)（<https://github.com/Astribot-Dev/astribot_msgs>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [星尘智能 官方组织](https://github.com/Astribot-Dev)
