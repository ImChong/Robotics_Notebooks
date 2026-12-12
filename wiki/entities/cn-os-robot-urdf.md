---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: cn-os-robot-urdf
code: https://github.com/HighTorque-Robotics/HT_Robot_URDF
original:
  - ../../sources/repos/ht_robot_urdf.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/ht_robot_urdf.md
summary: "高擎 Mini Hi、Pi 和 Pi Plus 的 URDF/MuJoCo XML、网格及 ROS 1 可视化示例。"
institutions:
  - hightorque
---

# HT_Robot_URDF：高擎 Mini Hi、Pi 与 Pi Plus 模型资产

## 一句话定义

**[HT_Robot_URDF](https://github.com/HighTorque-Robotics/HT_Robot_URDF/tree/5675b9aa238d5c0431bd376f9fc708308c617d7b)**：高擎 Mini Hi、Pi 和 Pi Plus 的 URDF/MuJoCo XML、网格及 ROS 1 可视化示例。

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

固定树有 Mini Hi 25 和 Pi 12 的 URDF/MJCF，同时有 Pi Plus 24 轴 URDF 与 20 轴 XML。RViz 路径通过 ROS 1 robot_description 和关节状态显示模型；Gazebo 另从 URDF 文件生成模型。固定树内未见 USD。

## 工程实践

- 选同一机型、同一关节集合的描述和轨迹。不要直接把 Pi Plus 24 轴 URDF 对应的动作送进 20 轴 XML。
- Mini Hi 的 Gazebo 启动文件包含 empty_world、静态坐标变换、spawn_model -urdf、发布 /calibrated；这与 MuJoCo XML/scene 是独立的载入路径。

## 局限与风险

- RViz 中能调关节只表示模型可以被展示，不代表接触参数、惯量、关节限位或真机零位已经验收。README 中的 Pi 默认角度是训练示例，不是通用标定值。

## 源码运行时序图

入口：ROS 1 的 `hi_25dof/launch/display.launch`（`gazebo.launch` 为单独的仿真加载流程，本图未展开）。

```mermaid
sequenceDiagram
    participant U as 用户终端
    participant L as hi_25dof/launch/display.launch
    participant P as ROS 参数 robot_description
    participant JG as joint_state_publisher_gui
    participant RSP as robot_state_publisher
    participant R as rviz (launch/urdf.rviz)
    U->>L: 加载 hi_25dof 的 display.launch
    L->>P: param robot_description 读取 urdf/hi_25dof.urdf（textfile）
    L->>JG: node joint_state_publisher_gui
    L->>RSP: node robot_state_publisher
    L->>R: node rviz，-d launch/urdf.rviz
    JG-->>RSP: /joint_states 关节角（GUI 滑条输入）
    P-->>RSP: 模型描述（URDF 连杆与关节树）
    RSP-->>R: /tf 坐标变换
    R-->>U: 显示 hi_25dof 模型
```

图依据：[HighTorque-Robotics/HT_Robot_URDF@5675b9aa](https://github.com/HighTorque-Robotics/HT_Robot_URDF/tree/5675b9aa238d5c0431bd376f9fc708308c617d7b)。完整 README（双语更新日志）、固定文件树、三个 package.xml、hi_25dof 的 display.launch 与 gazebo.launch。未启动 ROS/Gazebo，也未核对每个模型的惯量值。 ROS 标准包的 /joint_states 与 /tf 是接口关系，并未逐行核查其上游实现。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：了解连杆、关节和模型资产。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照模型在软件工具链中的接入。

## 参考来源

- [官方仓库固定提交 `5675b9aa`](https://github.com/HighTorque-Robotics/HT_Robot_URDF/tree/5675b9aa238d5c0431bd376f9fc708308c617d7b)。三个 ROS 包清单写 BSD；固定树无根 LICENSE，不推定具体 BSD 变体或全部网格的许可。
- [robot_urdf 源码归档](../../sources/repos/ht_robot_urdf.md)（<https://github.com/HighTorque-Robotics/HT_Robot_URDF>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)


## 推荐继续阅读

- [高擎机电 官方组织](https://github.com/HighTorque-Robotics)
