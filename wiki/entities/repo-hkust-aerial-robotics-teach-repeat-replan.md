---
type: entity
status: complete
project_id: repo-hkust-aerial-robotics-teach-repeat-replan
updated: '2026-12-10'
tags:
- repo
- github
summary: HKUST-Aerial-Robotics/Teach-Repeat-Replan 的仓库级技术解析；记录其无人机示教-复飞-重规划流水线（飞行走廊生成、全局时空轨迹优化与局部 B 样条避障）及 ROS/求解器边界。
code: https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan
repository_owner: HKUST-Aerial-Robotics
original:
- ../../sources/repos/repo-hkust-aerial-robotics-teach-repeat-replan.md
sources:
- ../../sources/repos/repo-hkust-aerial-robotics-teach-repeat-replan.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/trajectory-optimization.md
---

# Teach-Repeat-Replan 仓库详情 | HKUST-Aerial-Robotics/Teach-Repeat-Replan

## 一句话定义

`HKUST-Aerial-Robotics/Teach-Repeat-Replan` 是面向复杂环境下四旋翼高速自主飞行的 ROS 系统仓库，通过“手动示教飞行 → 安全飞行走廊与全局时空优化 → 局部 ESDF 梯度重规划”实现高速自主复飞与动态避障。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| ESDF | Euclidean Signed Distance Field | 局部感知模块 `local_perception` 维护用于局部避障优化的距离场地图 |
| QP | Quadratic Programming | 后端轨迹与时间分配优化采用的二次规划求解（结合 OOQP 与 MA27） |
| UAV | Unmanned Aerial Vehicle | 仓库所面向的四旋翼无人飞行平台 |
| ROS | Robot Operating System | 仓库各节点、Nodelet 与仿真模块依托的通信框架（指定 ROS Kinetic） |

## 为什么重要

在无人机竞速、巡检与搜救等任务中，人类飞手可以给出大致安全拓扑路线但往往飞得顿挫慢速。`Teach-Repeat-Replan` 把“拓扑走廊示教”与“动力学最优光滑复飞 + 局部未知障碍避让”打通为完整 ROS 软件栈，也是后续 Fast-Planner 等轻量化局部重规划架构的重要前序系统之一。

## 核心机制与资料入口

核对 `README.md` 与 `global_planner`、`local_replanner` 核心源码，系统主要分为以下层级：

1. **凸多面体飞行走廊与全局时空优化（`polyhedron_generator` & `global_planner/src/teach_repeat_planner.cpp`）**：`trr_global_planner_node` 订阅点云地图（`map`）、里程计（`odometry`）与摇杆指令（`joystick`）。示教阶段记录人工飞行轨迹点（或从文件读取 `_manual_path`），按下执行键后先用 `gridPathFinder::AstarSearch` 将当前位置衔接至示教起点，再调用 `polyhedronGenerator` 构建凸多面体安全飞行走廊，随后经空间优化器（`spatial_optimizer`，Bezier 多项式）与时间分配器（`temporal_optimizer`）生成满足速度/加速度约束的全局时空轨迹 `space_time_traj`。
2. **局部感知与梯度带 B 样条重规划（`local_replanner/`）**：`local_sensing` 渲染局部深度图或点云（支持 CUDA 开关），`local_perception`（`SDFMap`）实时更新局部 ESDF；`replanner_node.cpp` 订阅 `quadrotor_msgs::ReplanCheck` 请求，检查当前全局参考轨迹是否碰撞或超限，触发后调用 `BsplineReplanner`（`grad_band_optimizer` + `NonUniformBspline`）局部重规划并发布 `quadrotor_msgs::Bspline` 控制轨迹。
3. **仿真闭环与真机分支（`simulation/` & `experiment` 分支）**：`master` 分支自带 `so3_quadrotor_simulator`、`cascade_control`、`state_machine`、`router` 与 `mission_template` 用于仿真闭环验证；真实无人机实验所需的 `DenseSurfelMapping`、`VINS-Fusion` 与机载 SE(3) 控制器则独立托管在 `experiment` 分支。

### 项目流程

```mermaid
flowchart LR
    A["人工遥控 / 键盘示教飞行"] --> B["记录路径点与全局地图"]
    B --> C["polyhedronGenerator 生成凸飞行走廊"]
    C --> D["teach_repeat_planner 时空优化 (Bezier + 时间分配)"]
    D -->|"space_time_traj"| E["状态机与轨迹跟踪检查 (ReplanCheck)"]
    F["local_sensing + SDFMap 更新局部 ESDF"] --> G["replanner_node 局部 B 样条梯度重规划"]
    E -->|"发现碰撞/触发重规划"| G
    G -->|"Bspline / PositionCommand"| H["cascade_control / so3_quadrotor_simulator"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Joy as "Joystick / Keyboard"
    participant GP as "trr_global_planner_node (teach_repeat_planner.cpp)"
    participant Poly as "polyhedronGenerator / Optimizer"
    participant Sim as "local_sensing & SDFMap"
    participant LP as "replanner_node.cpp (BsplineReplanner)"

    Joy->>GP: rcvJoyCallBack() 触发自主复飞按钮 (buttons[7] == 1.0)
    GP->>Poly: AstarSearch 衔接当前点并生成凸多面体飞行走廊
    Poly-->>GP: spatial_optimizer & temporal_optimizer 返回 Bezier 轨迹
    GP-->>LP: 发布 space_time_traj 供执行跟踪与碰撞检查
    loop 复飞执行与局部避障
        Sim->>LP: 更新 SDFMap 局部 ESDF 距离场
        Sim->>LP: 发送 ReplanCheck (rcvReplanRequestCallBack)
        LP->>LP: gradLocalReplan() 优化 NonUniformBspline
        LP-->>Sim: 发布局部避障 Bspline / 紧急轨迹
    end
```

图依据：`global_planner/src/teach_repeat_planner.cpp` 与 `local_replanner/local_replanner/src/replanner_node.cpp`。

## 工程实践

- **系统环境与商业/学术求解器依赖**：原仓库针对 Ubuntu 16.04 + ROS Kinetic（仿真器 C++17 需通过 `config_gcc.sh` 切换 `gcc-7`），且强依赖 **Mosek**（需自行申请学术/个人许可并放置于 `~/mosek`）以及 **OOQP**（需先从 HSL Archive 获取 **MA27** 编译 `libma27.a`，再解压仓库内置 `installation/OOQP.zip` 编译安装）。
- **CUDA 与重规划触发细节**：`local_sensing` 与 `polyhedron_generator` 默认 `ENABLE_CUDA false`（纯 CPU 点云广播）；README 特别指出在 `ENABLE_CUDA false` 模式下由于假定传感器观测完美，复飞阶段可能不会触发重规划，开启 `ENABLE_CUDA true` 渲染真实带噪声深度图后才可正常触发避障重规划（需按 GPU 算力调整 `CUDA_NVCC_FLAGS`）。

## 局限

- 本页是对固定提交 `98505a7` 的静态源码与文档核对，未配置 ROS Kinetic、Mosek 许可及 OOQP/MA27 环境编译运行，也未做任何仿真或实机飞行测试。
- 主仓库许可证为 `GPLv3`（个别仿真子包标注 `LGPLv3`），且依赖带授权限制的 Mosek 与 MA27，商业部署前须逐一核对求解器及各子模块许可证；机载实机代码需另行检出 `experiment` 分支。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan)
- [核对的 README](https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan/blob/98505a7f74b13c8b501176ff838a38423dbef536/README.md)
- [teach_repeat_planner.cpp](https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan/blob/98505a7f74b13c8b501176ff838a38423dbef536/global_planner/src/teach_repeat_planner.cpp)
- [replanner_node.cpp](https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan/blob/98505a7f74b13c8b501176ff838a38423dbef536/local_replanner/local_replanner/src/replanner_node.cpp)
- [档案与版本信息](../../sources/repos/repo-hkust-aerial-robotics-teach-repeat-replan.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
