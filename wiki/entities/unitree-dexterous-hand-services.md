---
type: entity
tags: [repo, unitree, unitreerobotics, dexterous-hand, dds, teleoperation, manipulation]
status: complete
updated: 2026-12-28
related:
  - ./unitree.md
  - ./unitree-g1.md
  - ./unitree-ros2.md
  - ./xr-teleoperate.md
  - ./unitree-lerobot.md
  - ./unitree-sim-isaaclab.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/repos/dex1_1_service.md
  - ../../sources/repos/dfx_inspire_service.md
  - ../../sources/repos/brainco_hand_service.md
  - ../../sources/repos/linker_hand_service.md
  - ../../sources/repos/unitree_ros2.md
  - ../../sources/repos/unitree.md
summary: "Unitree 人形灵巧手/夹爪 Serial↔DDS 服务总页，合并 Dex1-1、Inspire RH56DFX、Brainco Revo2、Linker Hand 等桥接仓；统一说明主题命名、部署位置与和 lerobot/遥操作的衔接，避免四个重复 stub。"
original:
  - ../../sources/repos/dex1_1_service.md
  - ../../sources/repos/dfx_inspire_service.md
  - ../../sources/repos/brainco_hand_service.md
  - ../../sources/repos/linker_hand_service.md
---

# Unitree 灵巧手 Serial↔DDS 服务

人形双臂操作常需把厂家手部串口协议桥到 Unitree **DDS** 主题。组织下按手型拆仓；本页合并为**一个节点**，按手型索引。

## 一句话定义

在计算单元（常为 G1 的 PC2 / Jetson）上运行的 Serial→DDS 守护进程，让遥操作与策略节点用 DDS 指令与反馈控制灵巧手或夹爪；不同手型保留各自的主题和字段约定。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DDS | Data Distribution Service | 机载通信总线 |
| Serial | UART/Serial port | 手部厂家常用链路 |
| IL | Imitation Learning | 下游 lerobot 训练 |
| XR | Extended Reality | 遥操作前端 |
| G1 | Unitree G1 Humanoid | 常见承载平台 |
| API | Application Programming Interface | cmd/state 主题约定 |

## 为什么重要

- [`unitree_lerobot`](./unitree-lerobot.md) / [`xr_teleoperate`](./xr-teleoperate.md) 的数据与部署都假设手部主题可用。
- 多手型并存时，先对照手型所用的服务、物理端口与左右侧识别。
- 采数和回放应分别检查指令的尺度、关节顺序和反馈含义。

## 核心原理

| 仓库 | 手型 | 备注 |
|------|------|------|
| [`dex1_1_service`](https://github.com/unitreerobotics/dex1_1_service) | Unitree Dex1-1 平行夹爪（单 M4010） | 主题示例：`rt/dex1/left|right/cmd|state` |
| [`dfx_inspire_service`](https://github.com/unitreerobotics/dfx_inspire_service) | Inspire RH56DFX | 默认 `rt/inspire/cmd`、`rt/inspire/state`，双手共 12 关节，右手在前 |
| [`brainco_hand_service`](https://github.com/unitreerobotics/brainco_hand_service) | Brainco Revo2 | `rt/brainco/{side}/{cmd,state}`，每侧 6 项，`tau_est` 来自电流字段 |
| [`linker_hand_service`](https://github.com/unitreerobotics/linker_hand_service) | Linker O6 | `rt/linker/{side}/{cmd,state}`，每侧 6 项，命令回调和反馈线程分开 |

**Dex3 不在本表**：Unitree Dex3 是 **原生 DDS** 灵巧手（7 电机 + 压感），走 `unitree_hg` 的 `HandCmd` / `HandState`，主题形如 `/dex3/{left|right}/cmd` 与 `/lf/dex3/{left|right}/state`。官方 ROS 2 入口是 [`unitree_ros2` v0.3.0](./unitree-ros2.md) 的 `g1_dex3_example`，**不要**再套一层 Serial 服务。v0.3.0 手部 msg 已对齐 SDK2（字段重排，旧节点会静默错位）。

**Dex1-1 典型数据流**：用户节点发布 `rt/dex1/right/cmd` → service（motor_id=0）→ 电机；状态经 `rt/dex1/right/state` 回传（左手 motor_id=1）。

## 项目流程图

```mermaid
flowchart LR
  u["策略或 XR 用户节点"] --> c["手型对应的 DDS 命令主题"]
  c --> b["对应服务：检查侧别、字段与尺度"]
  b --> s["串口、厂商 SDK 或 Modbus RTU"]
  s <--> h["夹爪或灵巧手"]
  s --> b
  b --> f["DDS 状态主题"]
  f --> u
```

## 工程实践

以 Dex1-1 为例（在 PC2 / Orin 上）：

```bash
sudo apt install libserialport-dev libspdlog-dev libboost-all-dev libyaml-cpp-dev libfmt-dev
git clone https://github.com/unitreerobotics/dex1_1_service && cd dex1_1_service
mkdir build && cd build && cmake .. && make -j6
sudo ./dex1_1_gripper_server --network eth0
# 可选 --calibration 做夹爪标定
```

Inspire H1 共用串口并用不同 ID 区分左右；G1 源码各开一根串口。BrainCo 由厂商 SDK 按 SKU 确认侧别，Linker 扫描串口后通过 Modbus 寄存器读写。采数前按手型逐侧确认方向与反馈。

## 局限与风险

- **串口权限与接线**错误时 service 可能静默无状态。
- 手型固件与 `unitree_lerobot` 转换脚本版本必须匹配。
- 同机多 service 时注意 motor_id / 主题命名空间冲突。

## 关联页面

- [Dex5-S Pen Spin](./unitree-dex5s-pen-spin.md) — 世界模型转笔，仿真 checkpoint 与评测。
- [Dex5-S Vision Teleop](./unitree-dex5s-vision-teleop.md) — 单目手部关键点到关节目标，DDS 真机桥边界。

- [遥操作](../tasks/teleoperation.md) — 从遥操作指令到手部关节反馈理解串口与 DDS 服务的分工。
- [xr_teleoperate](./xr-teleoperate.md)
- [unitree_ros2](./unitree-ros2.md) — Dex3 原生 DDS 示例（v0.3.0）
- [unitree_lerobot](./unitree-lerobot.md)
- [unitree_sim_isaaclab](./unitree-sim-isaaclab.md)
- [Unitree G1](./unitree-g1.md)
- [Manipulation](../tasks/manipulation.md)
- [Unitree](./unitree.md)

## 源码运行时序图

本图只针对 `dex1_1_service`（Dex1-1 平行夹爪的 Serial↔DDS 服务），不代表页面中其它手型仓库。入口：`sudo ./dex1_1_gripper_server --network eth0`（源码 `main.cpp` 的 `main()`；校准入口为 `sudo ./dex1_1_gripper_server -c`）。下图为源码中的实际调用顺序。

```mermaid
sequenceDiagram
    participant M as main（main.cpp）
    participant P as param::helper（param.h）
    participant DDS as ChannelFactory（DDS 通道）
    participant GS as Dex1GripperServer
    participant SP as SerialPort（serialPort/SerialPort.h）
    participant MU as MotorUnit（每个电机一个）
    participant U as 上层节点（遥操作或策略）
    participant MOT as Dex1-1 夹爪电机（M4010）

    M->>P: param::helper(argc, argv) 解析 --network、-c
    M->>DDS: ChannelFactory::Instance()->Init(0, network)
    M->>M: getAvailableSerialPorts 扫描 /dev 下 ttyUSB、ttyCH343USB、ttyACM
    alt 没有候选串口
        M-->>M: 警告 No ttyUSB serial ports found，返回
    end
    M->>GS: Dex1GripperServer(ports)
    loop 最多 3 次，每次间隔 50 ms
        GS->>GS: detectMotors_ 对每个串口的 id 0 与 1 发送 FOC 查询
        GS->>SP: sendRecv 探测；重复 ID 则跳过
    end
    alt 命令行带 -c 校准
        M->>GS: calibrate()
        GS->>SP: calibration(M4010, id, 0, 322 度)
        GS-->>M: exit(0)
    else 正常运行
        M->>GS: runDDS()
        loop 每个检测到的电机
            GS->>MU: 构造 MotorUnit(id, serial, cmdTopic, stateTopic)
            MU->>DDS: 订阅 rt/dex1/right 或 left/cmd，发布 rt/dex1/right 或 left/state
            MU->>MU: 启动周期线程 RecurrentThread(2000, loop_)
        end
        M->>M: while true，sleep 1
    end
    U->>DDS: 发布 MotorCmds_ 到 cmd 主题
    loop 每个 MotorUnit 的周期 loop_()
        alt 指令超时（sub isTimeout）
            MU->>MU: 模式置为 BRAKE，kp、kd、q、dq、tau 清零，timeout=1
        else 收到指令
            MU->>MU: 模式置为 FOC，按减速比换算 kp、kd、q、dq、tau
        end
        MU->>SP: sendRecv(cmd_, state_)
        SP->>MOT: 串口帧收发
        MOT-->>SP: 电机状态
        SP-->>MU: state_
        opt pub trylock 成功
            MU->>DDS: 换算减速比后 unlockAndPublish 到 state 主题
        end
    end
    DDS-->>U: state 主题上的 MotorStates_
```

图依据：dex1_1_service@ced3216，`main.cpp`（`main`、`Dex1GripperServer`、`MotorUnit::loop_`、`detectMotors_`、`runDDS`、`calibrate`）、`README.md`。未运行。`SerialPort`（`include/serialPort/SerialPort.h`）与 `unitreeMotor`（`include/unitreeMotor/unitreeMotor.h`）未打开阅读，图中仅依据 `main.cpp` 的调用关系表示；`RecurrentThread` 的周期单位未核对。

### Inspire、BrainCo、Linker O6 入口

| 服务 | 入口与调用路径 | 错误和接口边界 |
|---|---|---|
| Inspire | `inspire_h1 -s /dev/ttyUSB0` 或 `inspire_g1` → `InspireRunner::run` → `SetPosition` / `GetPosition` | 指令超时跳过写入，读失败累计 `lost`；命令仅消费 `q` |
| BrainCo | `brainco_hand_server` → `find_hand` → `hand_worker` → `update_finger` | SDK 状态为空时本周期不发布。反馈电流字段不能直接当作测得的关节力矩 |
| Linker | `linker_hand_server` → `HandDDSService::start` → `cmdCallback` / `stateLoop` | 要求至少六个指令项。命令和状态两侧访问同一串口，底层 `ModbusRTUChannel` 管理收发 |

```mermaid
sequenceDiagram
  participant M as linker_hand_server / main
  participant U as DDS 用户
  participant D as HandDDSService
  participant H as HandO6
  participant C as ModbusRTUChannel
  M->>H: 探测串口并读状态确认设备
  M->>D: 按侧创建服务并 start
  par DDS 订阅回调
    U->>D: MotorCmds_
    D->>H: setControlState
    H->>C: writeRegisters
  and 周期状态线程
    D->>H: getAllState
    H->>C: readRegisters
    H-->>D: 手部状态
    D-->>U: MotorStates_
  end
```

以上为固定版本的静态源码核对。四套服务的提交和文件清单见下方来源归档。

## 参考来源

- [sources/repos/dex1_1_service.md](../../sources/repos/dex1_1_service.md)
- [sources/repos/dfx_inspire_service.md](../../sources/repos/dfx_inspire_service.md)
- [sources/repos/brainco_hand_service.md](../../sources/repos/brainco_hand_service.md)
- [sources/repos/linker_hand_service.md](../../sources/repos/linker_hand_service.md)
- [sources/repos/unitree_ros2.md](../../sources/repos/unitree_ros2.md) — v0.3.0 Dex3 原生 DDS 与手部 msg 对齐
- 源码核对（2026-11-02）：unitreerobotics/dex1_1_service@ced3216，读过 main.cpp、README.md；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- Dex1-1 产品页：<https://www.unitree.com/Dex1-1>

