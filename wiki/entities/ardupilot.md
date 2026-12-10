---

type: entity
project_id: ardupilot
institutions: [ardupilot-foundation]
project: https://ardupilot.org/
code: https://github.com/ArduPilot/ardupilot
tags: [repo, autopilot, ardupilot, mavlink, uav, multirotor, open-source, sitl]
status: complete
updated: 2026-12-10
original: ../../sources/repos/ardupilot.md
related:
  - ../overview/multirotor-simulation-planning-control-stack.md
  - ./px4-autopilot.md
  - ./mavsdk.md
  - ./project-quiver.md
  - ./xtdrone.md
sources:
  - ../../sources/repos/ardupilot.md
summary: "ArduPilot 是覆盖多旋翼、固定翼、地面与水下车辆的开源自动驾驶仪软件栈，支持多种飞控板卡，并通过 MAVLink 接入地面站、伴机与仿真工具。"
---

# ArduPilot

## 一句话定义

**ArduPilot**（[官方文档](https://ardupilot.org/) · [ArduPilot/ardupilot](https://github.com/ArduPilot/ardupilot)）是一个覆盖多旋翼、固定翼、地面车与水下航行器的 **GPL-3.0** 开源自动驾驶仪软件栈，通过 HAL 适配飞控硬件与 SITL 仿真，并以 MAVLink 连接地面站与伴机。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MAVLink | Micro Air Vehicle Link | 飞行器与地面站、伴机之间常用的消息协议 |
| SITL | Software in the Loop | 在软件仿真环境中运行固件的测试方式 |
| GPL | GNU General Public License | ArduPilot 主仓库采用的开源许可证系列 |

## 为什么重要

它提供了横跨四类载具的统一飞控代码库与成熟地面站/伴机生态，并借助 `AP_HAL_SITL` 让控制、路径规划与状态估计模块能在无真机飞控板时先行闭环验证。

ArduPilot 是社区开发的项目；官方捐赠说明将 ArduPilot Foundation 列为优先捐赠对象，该澳大利亚非营利协会承担项目资金支持。所属机构记录用于标识这一项目支持关系。

## 核心原理：覆盖的载具与飞控调度

| 固件 | 载具类型 |
|------|----------|
| **ArduCopter** | 多旋翼与传统直升机 |
| **ArduPlane** | 固定翼飞机 |
| **ArduRover** | 地面车辆 |
| **ArduSub** | 水下车辆 |

官方文档还列出 Antenna Tracker 等配套类型。不同固件、板卡和传感器的支持范围有差异，实施时应按具体机型查官方文档。

## 主要接口与开发方式

- **MAVLink**：连接地面站、伴机和上层控制应用，支持遥测、参数配置与任务控制。
- **SITL**：软件在环仿真，可在无实体飞控硬件时运行固件进行开发和测试。
- **多种飞控板卡**：通过硬件抽象与板卡支持层适配不同自动驾驶仪；选型需核对处理器、传感器、接口和目标固件要求。
- **地面站与工具生态**：可按任务配合 Mission Planner、MAVProxy 等工具；更高层应用也可经 MAVLink/MAVSDK 接入。

## 与 PX4 的关系

- [PID Control（比例-积分-微分控制）](../methods/pid-control.md) — 姿态与角速度反馈需按机型、输出混控和日志整定，MAVLink 通信不替代飞控内环。
- [机器人自主探索](../tasks/autonomous-exploration.md) — 自动驾驶仪可执行上游航点，探索系统仍需独立完成地图、目标选择与路径规划。

ArduPilot 与 [PX4 Autopilot](./px4-autopilot.md) 是两套独立的开源飞控软件栈，均可通过 MAVLink 与地面站和伴机系统集成。它们在固件架构、参数体系、板卡支持、仿真工作流和工具生态上各有实现，工程选型应按目标载具、硬件与已有流程验证，不能把两者的参数或固件直接互换。

[Project Quiver](./project-quiver.md) 是一个采用 ArduPilot 的开源机架项目；机架设计与飞控固件是不同层级的资源。

## 源码运行时序图

入口（以 ArduCopter 的 SITL 仿真为例）：`Tools/autotest/sim_vehicle.py -v ArduCopter`，它先 `waf build --target <frame_options["waf_target"]>` 编译，再通过 `start_vehicle` 启动飞控二进制（并可接 MAVProxy）。飞控进程由 `ArduCopter/Copter.cpp` 末尾的 `AP_HAL_MAIN_CALLBACKS(&copter)` 接入 HAL，SITL 板级主循环在 `libraries/AP_HAL_SITL/HAL_SITL_Class.cpp` 的 `HAL_SITL::run`。下图只画 Copter 的主循环；Plane、Rover、Sub 等其它载具、真实硬件板级 HAL（ChibiOS 等）和 SITL 物理模型未读。

```mermaid
sequenceDiagram
    participant Sim as sim_vehicle.py
    participant HAL as HAL_SITL::run (AP_HAL_SITL)
    participant V as AP_Vehicle::setup / loop
    participant C as Copter (Copter.cpp, system.cpp)
    participant S as AP_Scheduler
    participant Att as AC_AttitudeControl / flightmode->run()
    participant M as AP_Motors

    Sim->>Sim: waf build --target，start_vehicle(binary, opts)
    Sim->>HAL: 启动飞控二进制
    HAL->>V: callbacks->setup()
    V->>C: init_ardupilot()
    C->>C: barometer / gps / compass.init，init_rc_in，init_rc_out，gcs().setup_uarts
    C->>C: startup_INS_ground：ahrs.init，ins.init
    C->>C: set_mode(g.initial_mode)
    loop callbacks->loop() 反复调用
        HAL->>V: loop()
        V->>S: scheduler.loop()
        S->>S: ins.wait_for_sample，tick()，run(time_available)
        S->>C: 按 scheduler_tasks 顺序执行 FAST_TASK：ins.update 在前
        C->>Att: run_rate_controller_main：attitude_control->rate_controller_run()
        C->>M: motors_output_main：motors_output()
        C->>C: read_AHRS：ahrs.update(true)
        C->>Att: update_flight_mode：flightmode->run()
        Att->>M: 如 ModeStabilize：attitude_control 计算，motors->set_desired_spool_state
        S->>C: SCHED_TASK：rc_loop 250Hz、GCS update_receive/send 400Hz、gps.update 50Hz、ekf_check 10Hz 等
    end
```

图依据：ArduPilot/ardupilot@5fdd5da，读过 ArduCopter/Copter.cpp（scheduler_tasks、read_AHRS、AP_HAL_MAIN_CALLBACKS）、ArduCopter/system.cpp（init_ardupilot、startup_INS_ground）、ArduCopter/Attitude.cpp（run_rate_controller_main）、ArduCopter/motors.cpp（motors_output_main）、ArduCopter/mode.cpp（update_flight_mode）、ArduCopter/mode_stabilize.cpp（片段）、libraries/AP_Vehicle/AP_Vehicle.cpp（setup、loop）、libraries/AP_Scheduler/AP_Scheduler.cpp（loop）、libraries/AP_HAL_SITL/HAL_SITL_Class.cpp（run）、Tools/autotest/sim_vehicle.py（函数清单与 waf 调用行）。`using_rate_thread` 为真时速率控制与电机输出改由独立线程执行（此处按 `!using_rate_thread` 的主循环路径画），该线程与 EKF 内部、MAVLink 处理细节未读。

## 工程实践

- 多旋翼无真机仿真调试可通过 `Tools/autotest/sim_vehicle.py -v ArduCopter` 编译并拉起 SITL 与 MAVProxy。
- 伴机自主导航开发通常通过 MAVLink / MAVSDK 对接飞控外环接口，内环姿态与角速度 PID 仍在飞控固件参数体系内整定。

## 局限与风险

- 采用 **GPL-3.0** 许可证，商业产品固件集成需遵守开源传染性条款。
- 与 PX4 参数体系、模块架构和驱动生态互不兼容，工程选型与参数调优不可直接互换。

## 参考来源

- [ArduPilot 官方文档](https://ardupilot.org/)
- [ArduPilot Foundation 捐赠说明](https://ardupilot.org/dev/docs/common-donation.html)
- [ArduPilot 官方代码仓库](https://github.com/ArduPilot/ardupilot)
- [支持的载具类型](https://ardupilot.org/ardupilot/docs/common-all-vehicle-types.html)
- [ArduPilot Copter 介绍](https://ardupilot.org/copter/docs/introduction.html)
- [向 ArduPilot 项目捐赠](https://ardupilot.org/dev/docs/common-donation.html)

- 源码核对（2026-11-02）：ArduPilot/ardupilot@5fdd5da，读过 ArduCopter/{Copter.cpp,system.cpp,Attitude.cpp,motors.cpp,mode.cpp,mode_stabilize.cpp}、libraries/AP_Vehicle/AP_Vehicle.cpp、libraries/AP_Scheduler/AP_Scheduler.cpp、libraries/AP_HAL_SITL/HAL_SITL_Class.cpp、Tools/autotest/sim_vehicle.py（片段）；时序图依据以上文件，未运行代码。

## 关联页面

- [PX4 Autopilot](./px4-autopilot.md) — 独立的开源飞控栈
- [MAVSDK](./mavsdk.md) — 通过 MAVLink 调用飞控能力的伴机 API
- [Project Quiver](./project-quiver.md) — 使用 ArduPilot 的开源多旋翼机架
- [多旋翼仿真—规划—飞控栈总览](../overview/multirotor-simulation-planning-control-stack.md)

## 推荐继续阅读

- [ArduPilot 官方文档](https://ardupilot.org/)
- [ArduPilot SITL 仿真指南](https://ardupilot.org/dev/docs/sitl-simulator-software-in-the-loop.html)
