---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/deep-robotics-sdk2.md
summary: "提供机器人运行接入及 DR02 Pro 状态机示例，区分用户命令、状态管理和策略执行。"
institutions:
  - deeprobotics
original:
  - ../../sources/repos/deep-robotics-sdk2.md
---

# Deep Robotics SDK2｜云深处机器人 SDK

## 一句话定义

提供机器人运行接入及 DR02 Pro 状态机示例，区分用户命令、状态管理和策略执行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 设备及策略接入 |
| FSM | Finite State Machine | 运行状态机 |
| AMP | Adversarial Motion Priors | 示例中的动作先验控制状态 |

## 为什么重要

能启动策略并不等价于已经走完进入、退出和异常交接的验证。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。

## 核心原理

DR02 Pro 示例通过入口创建状态机；运行状态和策略适配由各自接口组织。 可执行入口以 DR2PRO 实例运行 Start、Run、Stop。状态机源码设置 2 ms 循环计时器；这是目标周期，不是实测抖动。

| 字段 | 内容 |
|------|------|
| 机构 | 云深处科技 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/DeepRoboticsLab |

## 工程实践

确认机器人型号、控制周期和策略输入输出，分别观察状态切换与低层读写。

固定 [源码快照](https://github.com/DeepRoboticsLab/deep-robotics-sdk2/tree/c8925238614e785fa95483b49b5c4818004af85e) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

本次静态核对并未在 DR02 Pro 上执行，也不以样例状态机推断所有平台行为。

许可：根目录 BSD 3-Clause，模型及外部依赖的条款另查。 本次仅静态核对。

## 源码运行时序图

入口：`ros2 run dr02_pro state_machine`（`src/dr02_pro/docs/STATE_MACHINE.md`；可执行文件由 `src/dr02_pro/state_machine/CMakeLists.txt` 的 `add_executable(state_machine main.cpp)` 生成）。本仓库是 ROS 2 SDK，含 `dr02_pro`、`dr02_std` 两个产品包以及大量单话题示例（`high_level/`、`low_level/`、`peripherals/` 等）；下图只取 `dr02_pro` 状态机这一条主路径，`dr02_std` 与各示例未核对。消息类型来自外部仓库 `deep-robotics-msg`（包名 `drdds`）。

```mermaid
sequenceDiagram
    participant Main as main.cpp main()
    participant FSM as HumanoidStateMachine
    participant UC as UserCommandInterface
    participant RI as DR2ProInterface（RobotInterface）
    participant St as 状态：Idle、ZeroPos、StandUp、RLControlAMP / Mimic
    participant PR as AMP / Mimic PolicyRunner（ONNX Runtime）
    participant Bus as ROS 2 话题（机器人或 MuJoCo 仿真）

    Main->>FSM: rclcpp::init，构造 HumanoidStateMachine(DR2PRO)
    Main->>FSM: Start()
    FSM->>UC: 创建订阅 /GAMEPAD_KEY、/STEER、/REAL_STEER
    FSM->>RI: 创建 DR2ProInterface(node_)
    FSM->>St: 构造各 State，current_controller_ = IdleState
    FSM->>RI: Start()：发布 /JOINTS_CMD，订阅 /JOINTS_DATA、/IMU_DATA_HEAD、/IMU_DATA_BASE
    RI->>Bus: WaitDataUpdate 等首帧关节数据
    FSM->>St: current_controller_.OnEnter()
    Main->>FSM: Run()
    FSM->>FSM: 后台线程 rclcpp::spin(node_)
    loop 2 ms LoopTimer
        FSM->>RI: RefreshRobotData()
        FSM->>St: current_controller_.Run()
        FSM->>St: GetNextStateName()
        opt 状态变化
            FSM->>St: OnExit()，新状态 OnEnter()
        end
    end
    Note over St,PR: 进入 RLControlAMP 后
    St->>St: OnEnter 启动 PolicyRunner 线程
    St->>PR: GetRobotAction(robot_state, user_command) 每 decimation 个周期一次
    PR-->>St: 21 维动作
    St->>St: MapToJointCommand 转成 31 维关节指令
    St->>RI: SetJointCommand(joint_cmd)
    RI->>Bus: 发布 /JOINTS_CMD（kp、position、kd、velocity、torque）
```

图依据：DeepRoboticsLab/deep-robotics-sdk2@c892523，读过 `README.md`、`src/dr02_pro/docs/STATE_MACHINE.md`、`src/dr02_pro/state_machine/main.cpp`、`src/dr02_pro/state_machine/humanoid_state_machine.hpp`、`src/dr02_pro/state_machine/interface/robot_interface.hpp`（`Start`、`SetJointCommand`）、`src/dr02_pro/state_machine/interface/user_command_interface.hpp`（订阅部分）、`src/dr02_pro/state_machine/state/rl_control_amp_state.hpp`（`OnEnter`、`Run`、`PolicyRunner` 片段）、`src/dr02_pro/state_machine/run_policy/amp_policy_runner.hpp`（成员声明片段）；`Mimic` 状态与 `AMP` 状态的差异、`SafeController`、`StandUp`/`ZeroPos` 的具体插值、`PolicyRunner` 内部观测拼装与 `session_.Run` 调用细节未读；`/JOINTS_DATA` 等话题的另一端（机器人驱动或 `deep-robotics-simulation`）不在本仓库。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [deep-robotics-sdk2 源码归档](../../sources/repos/deep-robotics-sdk2.md)（<https://github.com/DeepRoboticsLab/deep-robotics-sdk2>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [云深处科技 官方组织](https://github.com/DeepRoboticsLab)
