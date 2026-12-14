---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-15
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/mobile_aloha_sim.md
summary: "松灵机器人 开源项目 mobile_aloha_sim（仿真环境）：官方仿真环境与模型接入：联调、策略回放与 Sim2Sim 验证…"
institutions:
  - agilex
original:
  - ../../sources/repos/mobile_aloha_sim.md
---

# mobile_aloha_sim

## 一句话定义

**mobile_aloha_sim** 是 [松灵机器人](https://github.com/agilexrobotics) 公开的 **仿真环境** 开源项目：官方仿真环境与模型接入：联调、策略回放与 Sim2Sim 验证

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
| 机构 | 松灵机器人 |
| 类别 | 仿真环境 |
| 官方组织 | https://github.com/agilexrobotics |

## 流程总览

```mermaid
flowchart LR
    N0["DaBai 或 D435 启动参数"] --> N1["URDF 与 GUI 关节状态"]
    N1["URDF 与 GUI 关节状态"] --> N2["robot_state_publisher"]
    N2["robot_state_publisher"] --> N3["RViz 模型与坐标系"]
```

## 工程实践

先用顶层 README 指向的 DaBai launch 检查关节命名、姿态以及 URDF 随动。若实际装的是 D435，相应 launch 加载另一份 URDF，需核对相机安装坐标。

## 局限与风险

发布内容覆盖模型、网格和 RViz 显示入口。虽然 package.xml 声明 Gazebo 依赖，本文核对的两个 display launch 只启动状态发布与 RViz，动力学与控制策略需另行接入。

## 源码运行时序图

入口：`roslaunch aloha_new_description display_aloha_tracer2_dabai.launch`（README 写作「执行 display_aloha_tracer2_dabai.launch」，roslaunch 为 ROS1 标准命令）

该 launch 只做模型展示（URDF + rviz），不含控制或仿真逻辑。

```mermaid
sequenceDiagram
    participant U as 用户终端
    participant L as display_aloha_tracer2_dabai.launch
    participant P as ROS 参数服务器
    participant JS as joint_state_publisher_gui 节点
    participant RS as robot_state_publisher 节点
    participant RV as rviz 节点
    U->>L: roslaunch 执行 launch 文件
    L->>P: param robot_description 由 textfile 读入 urdf/aloha_tracer2_dabai_dark.urdf
    L->>JS: 启动 joint_state_publisher_gui（GUI 滑条调关节角）
    L->>RS: 启动 robot_state_publisher
    L->>RV: 启动 rviz，-d rviz/aloha.rviz
    JS-->>RS: 关节状态（ROS 约定话题 joint_states，非本仓库代码）
    RS->>P: 读取 robot_description 并发布坐标变换
    RS-->>RV: 模型与 TF 显示
```

图依据：agilexrobotics/mobile_aloha_sim@f799ae0，读过 README.MD、aloha_new_description/README.MD、aloha_new_description/launch/display_aloha_tracer2_dabai.launch、aloha_new_description/launch/display_aloha_tracer2_d435.launch、aloha_new_description/CMakeLists.txt、aloha_new_description/package.xml；urdf 仅核对存在、未读内容。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人仿真环境集成](../methods/robot-simulation-integration.md)：了解模型、控制与仿真接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照仿真与软件模块的接口。

## 参考来源

- [mobile_aloha_sim 源码归档](../../sources/repos/mobile_aloha_sim.md)（<https://github.com/agilexrobotics/mobile_aloha_sim>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 源码核对（2026-11-02）：agilexrobotics/mobile_aloha_sim@f799ae0，读过 README.MD、aloha_new_description/README.MD、aloha_new_description/launch/display_aloha_tracer2_dabai.launch、aloha_new_description/launch/display_aloha_tracer2_d435.launch、aloha_new_description/CMakeLists.txt、aloha_new_description/package.xml；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [松灵机器人 官方组织](https://github.com/agilexrobotics)
