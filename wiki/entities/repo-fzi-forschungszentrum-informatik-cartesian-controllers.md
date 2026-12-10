---
type: entity
status: complete
project_id: repo-fzi-forschungszentrum-informatik-cartesian-controllers
updated: '2026-12-10'
tags:
- repo
- github
summary: fzi-forschungszentrum-informatik/cartesian_controllers 的独立仓库级详情；基于前向动力学虚拟孪生求解器的 ROS2-control 笛卡尔运动、力控与柔顺控制器套件。
code: https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers
repository_owner: fzi-forschungszentrum-informatik
original:
- ../../sources/repos/repo-fzi-forschungszentrum-informatik-cartesian-controllers.md
sources:
- ../../sources/repos/repo-fzi-forschungszentrum-informatik-cartesian-controllers.md
related:
- ../methods/engineering-simulation-workflow.md
- ../methods/robot-simulation-integration.md
---

# cartesian_controllers 仓库详情 | fzi-forschungszentrum-informatik/cartesian_controllers

## 一句话定义

`fzi-forschungszentrum-informatik/cartesian_controllers` 是面向 `ros2_control`（兼提供 `ros1` 分支）的机械臂笛卡尔空间控制器套件，通过虚拟动力学孪生前向积分求解逆运动学，支持运动、纯力控及弹簧-阻尼柔顺控制。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| FDCC | Forward Dynamics Compliance Control | 前向动力学柔顺控制，本仓库论文提出的核心虚拟模型求解方法 |
| IK | Inverse Kinematics | 逆运动学，本库通过 `pluginlib` 加载（默认 `forward_dynamics` 求解器） |
| KDL | Kinematics and Dynamics Library | 运动学与动力学库，用于从 URDF 构建 `robot_base_link` 到末端链 |
| PD | Proportional-Derivative | 比例-微分控制，由 `SpatialPDController` 计算 6 维空间误差反馈输入 |

## 为什么重要

在视觉伺服、遥操作、力控装配与策略学习等需要高频直接操作空间闭环控制的场景中，引入 MoveIt 等完整运动规划栈往往过于笨重，而传统导纳控制器对传感器噪声和接触刚度极为敏感。`fzi-forschungszentrum-informatik/cartesian_controllers`（对应 Stefan Scherzinger 等人的 IROS 2017 FDCC 等系列论文）利用虚拟机械臂模型的前向动力学积分，将末端笛卡尔误差平滑积分成关节位置或速度指令，在保持零延迟响应和抑制高频噪声的同时，对超出工作空间的目标也能表现物理合理。

## 核心机制与资料入口

- **模块化包架构**：仓库 `ros2` 分支包含 8 个包：
  1. `cartesian_controller_base`：实现 `CartesianControllerBase` 生命周期（`on_init` / `on_configure` / `on_activate` / `on_deactivate`）、KDL 链解析、`SpatialPDController`、实时位姿/速度反馈发布（`realtime_tools::RealtimePublisher`）以及可插拔的 `IKSolver` 插件接口（含 `ForwardDynamicsSolver`、`JacobianTransposeSolver`、`DampedLeastSquaresSolver`、`SelectivelyDampedLeastSquaresSolver`）。
  2. `cartesian_motion_controller` 与 `cartesian_force_controller`：分别基于目标位姿误差或力/力矩传感器读数计算 6 维控制误差。
  3. `cartesian_compliance_controller`：通过菱形多重继承同时组合 `CartesianMotionController` 与 `CartesianForceController`，在 `computeComplianceError()` 中将随动参考系 `compliance_ref_link` 下的刚度矩阵 `stiffness` 乘以位姿误差并叠加力误差，在外部控制周期内迭代 `solver.iterations` 个固定内部步（`0.02` 秒）。
  4. `cartesian_controller_handles`、`cartesian_controller_utilities`、`cartesian_controller_simulation`（基于 MuJoCo 的硬件接口仿真与 `simulation.launch.py`）与 `cartesian_controller_tests`。

### 项目流程

```mermaid
flowchart LR
  URDF["URDF 描述与关节配置<br/>(robot_base_link -> end_effector_link)"] --> CFG["on_configure()<br/>KDL 链解析与 IKSolver 加载"]
  CFG --> ACT["on_activate()<br/>绑定关节 position/velocity 句柄"]
  ACT --> ERR["update() 计算 6D 误差<br/>(Motion / Force / Compliance)"]
  ERR --> FD["computeJointControlCmds()<br/>SpatialPD + IKSolver 内部前向积分"]
  FD --> CMD["writeJointControlCmds()<br/>NaN 检查并写入硬件接口"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant CM as "ros2_control controller_manager"
  participant Comp as "CartesianComplianceController"
  participant Base as "CartesianControllerBase"
  participant IK as "IKSolver (ForwardDynamicsSolver)"
  participant HW as "关节硬件/仿真接口"
  CM->>Comp: "on_configure() / on_activate()"
  Comp->>Base: "解析 URDF/KDL 链并校准 ft_sensor_ref_link"
  Base->>IK: "setStartState(m_joint_state_pos_handles)"
  loop "每个控制周期 update(time, period)"
    Comp->>IK: "synchronizeJointPositions(m_joint_state_pos_handles)"
    loop "i = 1 .. m_iterations (内部步长 0.02s)"
      Comp->>Comp: "computeComplianceError() 叠加刚度力与力传感器误差"
      Comp->>Base: "computeJointControlCmds(error, internal_period)"
      Base->>IK: "getJointControlCmds() 与 updateKinematics()"
    end
    Comp->>Base: "writeJointControlCmds()"
    Base->>HW: "检查 NaN 后写入 position/velocity 命令句柄"
  end
```

*图依据：基于 `cartesian_controller_base/src/cartesian_controller_base.cpp`、`cartesian_compliance_controller/src/cartesian_compliance_controller.cpp` 与 `cartesian_controller_simulation/config/controller_manager.yaml` 源码整理。*

## 工程实践

- **构建与仿真启动**：在 ROS2 工作区 `colcon build` 时可用 `--packages-skip cartesian_controller_simulation cartesian_controller_tests` 仅编译实机所需控制器；若安装了 MuJoCo 仿真依赖，可通过 `ros2 launch cartesian_controller_simulation simulation.launch.py` 启动预设六轴示例环境（更新频率 `100 Hz`）。
- **命令接口与关键约束**：控制器支持 `position`、`velocity` 或两者同时输出；`controller_manager.yaml` 注释指出 `position` 接口因二次积分更平滑适合作为默认选项，而高接触任务下 `velocity` 接口周期更快但噪声略高。此外，`ft_sensor_ref_link` 与 `compliance_ref_link` 必须位于 `robot_base_link` 到 `end_effector_link` 的运动学链上，否则 `on_configure()` 会直接报错退出；运行时若虚拟模型出现 `NaN`，`writeJointControlCmds()` 会主动关闭节点以保证安全。

## 局限

- 本页是对 `ros2` 分支提交 `f8aad776` 的静态源码核对，未执行 `colcon build` 编译、MuJoCo 仿真测试或真机控制验证。
- 据 `README.md` 说明，本套件聚焦无碰撞检查的直接操作空间控制，不负责全局路径规划或自碰撞/环境避障检查。

## 关联页面

- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers)
- [核对的 README](https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers/blob/f8aad77697802d9b9ca08d044b87ce58167e4bf9/README.md)
- [基类源码 cartesian_controller_base.cpp](https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers/blob/f8aad77697802d9b9ca08d044b87ce58167e4bf9/cartesian_controller_base/src/cartesian_controller_base.cpp)
- [柔顺控制器源码 cartesian_compliance_controller.cpp](https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers/blob/f8aad77697802d9b9ca08d044b87ce58167e4bf9/cartesian_compliance_controller/src/cartesian_compliance_controller.cpp)
- [仿真配置 controller_manager.yaml](https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers/blob/f8aad77697802d9b9ca08d044b87ce58167e4bf9/cartesian_controller_simulation/config/controller_manager.yaml)
- [档案与版本信息](../../sources/repos/repo-fzi-forschungszentrum-informatik-cartesian-controllers.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
