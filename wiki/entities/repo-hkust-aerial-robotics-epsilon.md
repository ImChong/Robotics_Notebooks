---
type: entity
status: complete
project_id: repo-hkust-aerial-robotics-epsilon
updated: '2026-12-10'
tags:
- repo
- github
summary: HKUST-Aerial-Robotics/EPSILON 的独立仓库级详情；IEEE T-RO 2021 面向高交互驾驶场景的自动驾驶行为与轨迹规划系统（EUDM + SSC），含 ROS1 轻量级多智能体仿真器。
code: https://github.com/HKUST-Aerial-Robotics/EPSILON
repository_owner: HKUST-Aerial-Robotics
original:
- ../../sources/repos/repo-hkust-aerial-robotics-epsilon.md
sources:
- ../../sources/repos/repo-hkust-aerial-robotics-epsilon.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/trajectory-optimization.md
---

# EPSILON 仓库详情 | HKUST-Aerial-Robotics/EPSILON

## 一句话定义

`HKUST-Aerial-Robotics/EPSILON` 是 IEEE T-RO 2021 论文 *EPSILON: An Efficient Planning System for Automated Vehicles in Highly Interactive Environments* 的官方 C++/ROS 1 实现，虽然归属在 HKUST Aerial Robotics 组织下，但其实际面向高交互城市与高速驾驶环境，集成了不确定性感知行为决策（EUDM）、时空语义走廊轨迹生成（SSC）与多智能体物理仿真器。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| EUDM | Efficient Uncertainty-aware Decision-Making | 面向高交互交通场景的引导分支行为规划器，对应 `eudm_planner` |
| SSC | Spatio-Temporal Semantic Corridor | 时空语义走廊轨迹生成器，基于 B 样条与 QP 求解安全轨迹 |
| OOQP | Object-Oriented Quadratic Programming | 仓库用于求解轨迹优化二次规划问题的开源求解器 |
| ROS | Robot Operating System | 机器人操作系统（本仓库针对 ROS 1 Kinetic/Melodic） |

## 为什么重要

在高密度变道、环岛汇入等强交互驾驶场景中，传统“预测-规划”单向串联容易产生过度保守或频繁重规划问题。EPSILON 将语义地图管理、带交互前向模拟的分支决策（EUDM）以及基于凸时空走廊的二次规划轨迹生成（SSC）解耦为模块化 ROS 包，并自带轻量级 `phy_simulator` 与人机交互脚本 `terminal_server.py`，是研究交互式自动驾驶规划管线与走廊式轨迹优化的经典开源基线。

## 核心机制与资料入口

仓库按 ROS Catkin 工作区组织为 `core/`（基础算法与仿真）、`app/`（集成测试入口）与 `aux_tools/`（交互工具）：

1. **核心功能包分层（`core/`）**：
   - `common`：提供状态定义（Frenet/FreeState）、IDM/MOBIL 交互模型、RSS 安全检查、Bezier/样条工具与 `OOQP` 二次规划接口（`core/common/thirdparty/` 内含 OOQP、`nlohmann/json`、`moodycamel` 无锁队列与 `tk_spline`）。
   - `phy_simulator` & `forward_simulator` & `motion_predictor`：分别负责物理级多车仿真、沿车道前向推演与基于语义环境的多模态预测。
   - `semantic_map_manager` & `route_planner` & `behavior_planner`：管理动静态语义障碍与参考车道，配合 `eudm_planner` 与 `ssc_planner` 输出可执行的车辆控制轨迹。
2. **集成启动与运行机制（`app/planning_integrated/`）**：通过 `roslaunch planning_integrated test_ssc_with_eudm_ros.launch` 启动 `test_ssc_with_eudm` 节点（支持 `test_ssc_with_mpdm_ros.launch` 切换），串联地图适配器、20 Hz 行为决策服务端与 20 Hz SSC 轨迹规划服务端，配合 `phy_simulator`、`ai_agent_planner`、RViz 与 `aux_tools/src/terminal_server.py`（W-A-S-D 控制周车行为）完成闭环交互测试。

### 系统模块架构

```mermaid
flowchart LR
    Sim["phy_simulator / ai_agent_planner"] -->|"/arena_info_static & /arena_info_dynamic"| SMM["SemanticMapManager + RosAdapter"]
    SMM -->|"SemanticMapUpdateCallback"| EUDM["EudmPlannerServer (20 Hz 行为决策)"]
    EUDM -->|"BehaviorUpdateCallback"| SSC["SscPlannerServer (20 Hz 时空语义走廊 QP)"]
    SSC -->|"/ctrl/agent_0"| Sim
    Aux["aux_tools/terminal_server.py"] -->|"W-A-S-D 改写周车意图"| Sim
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "test_ssc_with_eudm_ros.launch"
    participant Main as "test_ssc_with_eudm.cc"
    participant SMM as "SemanticMapManager / RosAdapter"
    participant BP as "EudmPlannerServer (20 Hz)"
    participant SSC as "SscPlannerServer (20 Hz)"
    participant Sim as "phy_simulator / RViz"
    Launch->>Main: 加载 ego_id, agent_config, eudm/ssc_config.pb.txt
    Main->>SMM: 初始化并注册 SemanticMapUpdateCallback
    Main->>BP: 初始化 EudmPlannerServer 并注册 BehaviorUpdateCallback
    Main->>SSC: 初始化 SscPlannerServer 并调用 Start()
    Sim-->>SMM: 发布 /arena_info_static 与 /arena_info_dynamic
    SMM->>BP: "PushSemanticMap(smm) 触发行为规划"
    BP->>SSC: "PushSemanticMap(smm) 传入决策语义与参考意图"
    SSC->>Sim: 求解走廊 QP 轨迹并发布 /ctrl/agent_0 控制指令
```

> 图依据：本时序图依据 `app/planning_integrated/launch/test_ssc_with_eudm_ros.launch`、`app/planning_integrated/src/test_ssc_with_eudm.cc` 与 `README.md` 中的节点启动与回调绑定绘制。

## 工程实践

- **ROS 1 与第三方库版本要求**：README 仅验证过 Ubuntu 16.04（ROS Kinetic）与 18.04（ROS Melodic），编译需安装 `libgoogle-glog-dev`、`libdw-dev`、`libopenblas-dev`、`gfortran`、Protobuf、`OOQP`（注意 `core/common/cmake/FindOOQP.cmake`）以及 Python `empy`/`pygame`；若迁移到 Ubuntu 20.04 Noetic 或 ROS 2，需调整 C++ 标准与相关 API。
- **启动顺序敏感**：README 明确说明应先启动 `roscore`、RViz、规划器与 AI 代理节点，最后再启动 `roslaunch phy_simulator phy_simulator_planning.launch`。

## 局限

本页基于提交 `155f1b1c4dae` 的源码与配置文件静态核对，未搭建 ROS 1 Kinetic/Melodic 与 OOQP/Protobuf 环境进行 `catkin_make` 编译或闭环仿真运行；部分子包 `package.xml` 中的 `<license>` 标签仍保留 `TODO`（根 `LICENSE` 与 README 声明 MIT）。该仓库为研究型仿真原型（面向自动驾驶车辆，而非无人机飞行控制），不可直接用于实车安全关键部署。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/HKUST-Aerial-Robotics/EPSILON)
- [核对的 README](https://github.com/HKUST-Aerial-Robotics/EPSILON/blob/155f1b1c4dae3ae29287d5b0b967d7d6ce230c73/README.md)
- [集成测试 Launch 文件](https://github.com/HKUST-Aerial-Robotics/EPSILON/blob/155f1b1c4dae3ae29287d5b0b967d7d6ce230c73/app/planning_integrated/launch/test_ssc_with_eudm_ros.launch)
- [集成节点源码 test_ssc_with_eudm.cc](https://github.com/HKUST-Aerial-Robotics/EPSILON/blob/155f1b1c4dae3ae29287d5b0b967d7d6ce230c73/app/planning_integrated/src/test_ssc_with_eudm.cc)
- [档案与版本信息](../../sources/repos/repo-hkust-aerial-robotics-epsilon.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
