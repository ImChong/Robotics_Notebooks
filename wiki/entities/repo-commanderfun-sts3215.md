---
type: entity
status: complete
project_id: repo-commanderfun-sts3215
updated: '2026-12-10'
tags:
- repo
- github
summary: commanderfun/STS3215 的独立仓库级详情；面向 Feetech STS3215 串行总线舵机与 Waveshare 驱动板的四阶段 Python 教学仓库、高层 Servo 封装、寄存器表与自测脚本库。
code: https://github.com/commanderfun/STS3215
repository_owner: commanderfun
original:
- ../../sources/repos/repo-commanderfun-sts3215.md
sources:
- ../../sources/repos/repo-commanderfun-sts3215.md
related:
- ../methods/robotic-manipulation-systems.md
- ../methods/robot-simulation-integration.md
---

# STS3215 仓库详情 | commanderfun/STS3215

## 一句话定义

`commanderfun/STS3215` 是面向 Feetech STS3215 串行总线舵机与 Waveshare 驱动板的四阶段 Python 控制教程与工程脚手架，涵盖底层 `scservo_sdk` 读写、高层 `Servo` 封装类、双板主从遥操作与单总线菊花链控制。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| EEPROM | Electrically Erasable Programmable Read-Only Memory | 舵机非易失寄存器区（如 ID、波特率、角度限位），需解锁后持久化 |
| RAM | Random-Access Memory | 舵机易失运行寄存器区（如力矩开关、目标位置、实时位置/电流） |
| SDK | Software Development Kit | 本项目依赖 `ftservo-python-sdk`（导入名 `scservo_sdk`） |
| TTL / Bus | Transistor-Transistor Logic Serial Bus | 1 Mbps 半双工串行舵机总线，支持多舵机串联菊花链通信 |

## 为什么重要

STS3215 舵机广泛用于 SO-ARM100/101 等低成本开源机械臂平台，但初学者在串口发现、EEPROM 锁机制、12V/7.4V 供电匹配、位置模式与连续轮式模式切换以及菊花链 ID 分配时极易出错。该仓库不仅给出了经实测（固件 3.10）核验的完整寄存器映射表，还在 `servo.py` 与 `tests/` 中提供了可直接复用的同端口连接共享封装和分层自测脚本。

## 核心机制与资料入口

- **四阶段递进教程**：
  - Part 1（`README.md`）：硬件接线、串口识别（macOS `/dev/cu.usbmodem*`）及底层 `sms_sts` / `PortHandler` 寄存器操作（含 `WritePosEx`、速度/加速度与轮式模式切换）。
  - Part 2（`TUTORIAL_SERVO_CLASS.md` + `servo.py`）：`Servo` 类封装了自动寻口、同串口实例共享底层 `_connections` 句柄、同步/异步移动（`move_to` / `move_sync`）、角度换算及状态汇总 `status()`。
  - Part 3（`TUTORIAL_TELEOPERATION.md`）：使用两块 Waveshare 驱动板分别连接 Leader 与 Follower 舵机，实现低延迟位置镜像与双向遥操作。
  - Part 4（`TUTORIAL_DAISY_CHAIN.md`）：利用舵机双 4-pin 并联接口串联多台舵机，先逐台改写唯一 EEPROM ID（默认出厂均为 `1`），再在同一串口总线上协同控制。
- **寄存器与硬件配套**：`REGISTER_REFERENCE.md` 与 `STS3215_Reference.pdf` 列出 EEPROM（地址 0–36）与 RAM（地址 40–69+）寄存器，附带 3D 打印单/双舵机测试台 STL 模型（`Servo-Stand.stl`、`Servo-Stand-Dual.stl`、`Servo-Paddle.stl`）及 `tests/` 自测脚本（含无硬件 `test_unit.py` 与 Part 1–4 硬件测试）。

### 项目流程

```mermaid
flowchart LR
    App["教程 / 自测入口 (tests/test_part*.py)"] -->|"选择抽象层级"| Layer{"低层 SDK 或 Servo 类"}
    Layer -->|"Part 1 (test_part1_lowlevel.py)"| Raw["scservo_sdk.sms_sts + PortHandler"]
    Layer -->|"Part 2-4 (servo.py)"| Wrap["Servo 类 (同串口共享 _connections)"]
    Raw -->|"1 Mbps TTL 串口"| Bus["Waveshare 驱动板 -> STS3215 总线 (ID 1..N)"]
    Wrap -->|"1 Mbps TTL 串口"| Bus
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Test as "测试/用户脚本 (test_part2_servo_class.py)"
    participant ServoCls as "Servo (servo.py)"
    participant Port as "PortHandler (scservo_sdk)"
    participant SDK as "sms_sts (scservo_sdk)"

    Test->>ServoCls: Servo(servo_id=1, port=...)
    ServoCls->>ServoCls: 若未传 port 则调用 find_port() 检索 usbmodem 串口
    ServoCls->>Port: openPort() 与 setBaudRate(1000000) 并缓存到 _connections
    ServoCls->>SDK: sms_sts(handler) 绑定协议驱动
    Test->>ServoCls: ping()
    ServoCls->>SDK: ping(servo_id)
    SDK-->>Test: 返回型号编号 777
    Test->>ServoCls: move_to(2048, speed=500, acc=100)
    ServoCls->>SDK: 启用扭矩 (ADDR_TORQUE_ENABLE=40) 并写目标位置 (ADDR_GOAL_POSITION=42)
    Test->>ServoCls: position() / status()
    ServoCls->>SDK: 读取 ADDR_PRESENT_POSITION(56) 等状态寄存器
    SDK-->>Test: 返回当前位置、温度、电压与错误掩码
```

*图依据：`servo.py`、`tests/common.py`、`tests/test_part1_lowlevel.py` 与 `tests/test_part2_servo_class.py`。*

## 工程实践

- **电源电压匹配**：Waveshare 驱动板直接将 DC 口电压直通给舵机而不降压，12V 30kg 型号必须用 12V 电源，7.4V 19kg 型号切忌接入 12V 电源。
- **SDK 包名陷阱**：`CLAUDE.md` 明确提示需安装 `ftservo-python-sdk`（`import scservo_sdk`），切勿安装 `feetech-servo-sdk` 或 `scservo-sdk` 以免冲突。
- **菊花链改 ID 纪律**：出厂舵机默认 ID 均为 `1`，修改 EEPROM `ADDR_ID(5)` 时总线上只能接一台舵机，避免同 ID 冲突损坏应答帧；测试结束后应确保释放力矩并关闭串口。

## 局限

- 本页基于固定提交 `fc359b0f0c70` 的代码与文档静态核对，未连接真实 STS3215 舵机或 Waveshare 驱动板运行 `tests/` 下的单元与硬件测试脚本。
- 自动串口发现逻辑（`find_servo_ports` / `find_port`）默认匹配 macOS `usbmodem` 与 `serial` 描述，在 Linux（通常为 `/dev/ttyACM*` 或 `/dev/ttyUSB*`）下使用时需显式传入 `port=` 参数。

## 关联页面

- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/commanderfun/STS3215)
- [核对的 README](https://github.com/commanderfun/STS3215/blob/fc359b0f0c70732fb957563b40650b6b3543cf2d/README.md)
- [servo.py](https://github.com/commanderfun/STS3215/blob/fc359b0f0c70732fb957563b40650b6b3543cf2d/servo.py)
- [REGISTER_REFERENCE.md](https://github.com/commanderfun/STS3215/blob/fc359b0f0c70732fb957563b40650b6b3543cf2d/REGISTER_REFERENCE.md)
- [tests/test_part2_servo_class.py](https://github.com/commanderfun/STS3215/blob/fc359b0f0c70732fb957563b40650b6b3543cf2d/tests/test_part2_servo_class.py)
- [档案与版本信息](../../sources/repos/repo-commanderfun-sts3215.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
