---
type: entity
status: complete
project_id: repo-pmy9527-quad-mpc-sim-hw
updated: '2026-12-10'
tags:
- repo
- github
summary: PMY9527/QUAD-MPC-SIM-HW 的仓库级技术解析；记录其基于 unitree_guide FSM 与 Quadprog++ 构建的 Unitree A1/Go1 单刚体 MPC 仿真与实机控制架构。
code: https://github.com/PMY9527/QUAD-MPC-SIM-HW
repository_owner: PMY9527
original:
- ../../sources/repos/repo-pmy9527-quad-mpc-sim-hw.md
sources:
- ../../sources/repos/repo-pmy9527-quad-mpc-sim-hw.md
related:
- ../methods/sim2real-transfer-workflow.md
- ../methods/robot-policy-learning.md
---

# QUAD-MPC-SIM-HW 仓库详情 | PMY9527/QUAD-MPC-SIM-HW

## 一句话定义

`PMY9527/QUAD-MPC-SIM-HW` 是基于 `unitree_guide` 状态机框架扩展的四足机器人模型预测控制（MPC）C++ 仓库，以 Quadprog++ 求解单刚体动力学 QP 问题，支持 Unitree A1/Go1 的 Gazebo 仿真与 Go1 Air 实机部署。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MPC | Model Predictive Control | `State_MPC` 中基于 13 维单刚体线性化模型在线滚动优化足端地面反作用力的核心控制器 |
| FSM | Finite State Machine | 协调 Passive、FixedStand、Trotting 与 MPC 等控制状态切换的有限状态机 |
| QP | Quadratic Programming | 仓库使用 `Quadprog++` 求解带摩擦锥与单边约束的二次规划问题 |
| CoM | Center of Mass | `State_MPC` 13 维状态向量中跟踪的质心位置与速度基准 |

## 为什么重要

《四足机器人控制算法——建模、控制与实践》配套的官方 `unitree_guide` 默认提供力矩分配平衡控制（BalanceCtrl），而未包含完整的 MIT Cheetah 风格凸 MPC 控制器。该仓库在保持 `unitree_guide` 状态估计（`Estimator`）、步态调度（`GaitGenerator`）与 Gazebo/实机 I/O 抽象不变的前提下，新增了基于 `Quadprog++` 的 `State_MPC` 并接通 `free_dog_sdk_cpp`（`IOFREE`），使非教育版（Air）Unitree Go1 也能在同一套 C++ 工程下完成从仿真到实机的凸 MPC 控制验证。

## 核心机制与资料入口

核对 `CMakeLists.txt`、`src/main.cpp`、`src/FSM/FSM.cpp` 与 `src/FSM/State_MPC.cpp`，关键机制如下：

1. **条件编译与通信接口抽象（`CMakeLists.txt` & `src/main.cpp`）**：编译前通过 `CMakeLists.txt` 选择 `ROBOT_TYPE`（`A1`/`Go1`）、`PLATFORM`（`amd64`/`arm64`）并互斥开启 `SIMULATION` 或 `REAL_ROBOT`。`main()` 设置 `SCHED_FIFO` 实时调度优先级后实例化 `IOInterface`（仿真用 `IOROS` 对接 Gazebo，实机默认 `IOFREE` 对接 `free_dog_sdk_cpp` 或切换为 `IOSDK`），将 `ctrlComp->dt` 设为 `0.002` s（500 Hz），再驱动 `ControlFrame` 主循环。
2. **有限状态机主循环（`src/FSM/FSM.cpp`）**：每个 2 ms 周期内，`FSM::run()` 依次调用 `_ctrlComp->sendRecv()`、`runWaveGen()`、`estimator->run()`，执行安全保护检查 `checkSafty()`（超限则回退 `setPassive()`），随后运行当前激活的 `FSMState` 并处理状态转换（启动后默认处于 `Passive`，按 `'2'` 进入 `FixedStand`，再按 `'6'` 切入 `MPC`）。
3. **13 维单刚体 MPC 求解（`src/FSM/State_MPC.cpp`）**：状态向量涵盖欧拉角、质心位置、角速度、质心线速度与重力常数项共 13 维（`nx = 13`），控制输入为四足 12 维足端力（`nu = 12`）。`State_MPC::run()` 读取 `Estimator` 估计的机身位置、速度与足端位置，根据用户速度指令更新 `GaitGenerator` 摆动足端目标，随后调用 `calcTau()` 组装 QP 矩阵与摩擦锥约束（`miuMat`）通过 `Quadprog++` 求解最优足端反力并映射到关节力矩，配合 `calcQQd()` 计算摆动腿关节位置/速度指令发往 `_lowCmd`。

### 项目流程

```mermaid
flowchart LR
    A["CMakeLists.txt 选择 Go1/A1 与 SIMULATION/REAL_ROBOT"] --> B["junior_ctrl (SCHED_FIFO, dt=2ms)"]
    B --> C["IOInterface (IOROS Gazebo / IOFREE 实机)"]
    C --> D["Estimator 状态估计 + WaveGenerator 步态相位"]
    D --> E["FSM 状态切换 (Passive -> FixedStand -> State_MPC)"]
    E --> F["State_MPC 构建 13 维单刚体 QP + Quadprog++ 求解"]
    F --> G["calcTau() / calcQQd() 输出关节力矩与 PD 指令"]
    G --> C
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "junior_ctrl (src/main.cpp)"
    participant IO as "IOInterface (IOROS / IOFREE)"
    participant FSM as "FSM::run (FSM.cpp)"
    participant Est as "Estimator"
    participant MPC as "State_MPC (State_MPC.cpp)"

    Main->>Main: setProcessScheduler(SCHED_FIFO) 并设 dt = 0.002
    Main->>IO: 实例化 IOROS (Gazebo) 或 IOFREE (Go1 Air 实机)
    loop 每 2 ms 实时控制周期
        FSM->>IO: _ctrlComp->sendRecv() 收发电机状态与控制指令
        FSM->>Est: estimator->run() 更新质心位置/速度/足端位置
        FSM->>FSM: checkSafty() 安全检查
        FSM->>MPC: _currentState->run() (切入 MPC 状态后)
        MPC->>MPC: getUserCmd() + _gait->run() 生成参考轨迹
        MPC->>MPC: calcTau() 组装 QP 并由 Quadprog++ 求解足端反力
        MPC->>MPC: calcQQd() 计算摆动腿位置/速度并写入 _lowCmd
        FSM->>FSM: absoluteWait() 对齐 2 ms 控制周期
    end
```

图依据：`CMakeLists.txt`、`src/main.cpp`、`src/FSM/FSM.cpp` 与 `src/FSM/State_MPC.cpp`。

## 工程实践

- **编译宏与默认配置切换**：提交 `943dc9e` 中的 `CMakeLists.txt` 默认设置 `ROBOT_TYPE Go1`、`SIMULATION OFF`、`REAL_ROBOT ON`；若要在 Gazebo（`launch/gazeboSim.launch`）运行仿真，必须将 `SIMULATION` 改为 `ON`、`REAL_ROBOT` 改为 `OFF` 并重新 `catkin_make`，同时按 README 将本仓库放入 ROS 工作空间 `src/unitree_guide/unitree_guide` 覆盖同名目录，并搭配 `unitree_ros`、`unitree_legged_msgs` 与 `free_dog_sdk_cpp`（注意 README 强调不要引入 `unitree_legged_real`）。
- **实机安全与实时权限**：`main.cpp` 使用 `SCHED_FIFO` 实时调度，README 运行步骤要求通过 `sudo su` 提权执行 `rosrun unitree_guide junior_ctrl`；实机连接需配置 `192.168.123.162/24` 静态网段并先通过遥控器组合键让 Go1 Air 进入低层控制模式，且务必使键盘焦点停留在控制器终端以响应空格急停。

## 局限

- 本页是对固定提交 `943dc9e` 的静态源码核对，未配置 ROS Noetic/Gazebo 或宇树 SDK 执行编译，也未在仿真或 Go1 Air 实机上实测源码注释中提及的 300 Hz 求解速率与爬楼梯指标。
- 仓库根目录没有 `LICENSE` 文件且 `package.xml` 中 `<license>` 标为 `TODO`，其中继承自 `unitree_guide` 的部分带有 Unitree Robotics 版权声明，使用与分发前必须独立核对上游协议与 `free_dog_sdk_cpp` 的许可边界。

## 关联页面

- [sim2real-transfer-workflow](../methods/sim2real-transfer-workflow.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/PMY9527/QUAD-MPC-SIM-HW)
- [核对的 README](https://github.com/PMY9527/QUAD-MPC-SIM-HW/blob/943dc9ee8871fa540a81dfae2941abb518a70700/README.md)
- [CMakeLists.txt](https://github.com/PMY9527/QUAD-MPC-SIM-HW/blob/943dc9ee8871fa540a81dfae2941abb518a70700/CMakeLists.txt)
- [src/main.cpp](https://github.com/PMY9527/QUAD-MPC-SIM-HW/blob/943dc9ee8871fa540a81dfae2941abb518a70700/src/main.cpp)
- [src/FSM/State_MPC.cpp](https://github.com/PMY9527/QUAD-MPC-SIM-HW/blob/943dc9ee8871fa540a81dfae2941abb518a70700/src/FSM/State_MPC.cpp)
- [档案与版本信息](../../sources/repos/repo-pmy9527-quad-mpc-sim-hw.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
