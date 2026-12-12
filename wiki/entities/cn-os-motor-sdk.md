---
type: entity
tags: [repo, china-embodied-opensource, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/motor-sdk.md
summary: "给达妙驱动器提供 CAN 转接与主机控制例程，文档区分电机 ID、反馈 ID 与命令模式。"
institutions:
  - dmbots
original:
  - ../../sources/repos/motor-sdk.md
---

# Damiao Motor SDK｜达妙驱动器通信示例

## 一句话定义

给达妙驱动器提供 CAN 转接与主机控制例程，文档区分电机 ID、反馈 ID 与命令模式。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 主机端接口和例程 |
| CAN | Controller Area Network | 电机通信总线 |
| USB | Universal Serial Bus | 上位机到转接器的接口 |

## 为什么重要

同一物理 CAN 总线不意味着所有驱动器使用相同的模式、位宽或单位。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。

## 核心原理

u2can Python 示例把发送、帧编码和状态解析分在工具类与测试脚本中。

| 字段 | 内容 |
|------|------|
| 机构 | 达妙科技 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/dmBots |

## 工程实践

调试时选择匹配的硬件和型号范围；命令与反馈分别验收，避免由收包直接推断闭环质量。

固定 [源码快照](https://github.com/dmBots/motor-sdk/tree/0b2ede457bdbf0882e29ab9958ab8fda047b7f4a) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

示例不能保证其他转接器、固件或总线负载下的时延。

许可：只核到 u2can 子目录 MIT，未发现根目录许可，不能推及所有子项目。 本次仅静态核对。

## 源码运行时序图

入口：`python DM_Motor_Test.py`（在 `Python例程/u2can/` 目录下运行，串口示例为 `/dev/ttyACM0`，波特率 921600）

仓库还含 C#、C++（u2can / u2canfd）、Matlab 等多套例程，本图只取 Python u2can 路线，其余路线未画。

```mermaid
sequenceDiagram
    participant U as 用户终端
    participant T as DM_Motor_Test.py 主程序
    participant O as Motor 对象
    participant S as 串口 serial
    participant C as MotorControl（DM_CAN.py）
    U->>T: python DM_Motor_Test.py
    T->>O: Motor(DM_Motor_Type.DM4310, SlaveID 0x01, MasterID 0x11)
    T->>S: serial.Serial('/dev/ttyACM0', 921600)
    T->>C: MotorControl(serial_device)，构造时打开串口
    T->>C: addMotor(Motor1)，按 SlaveID 与 MasterID 登记
    T->>C: switchControlMode(Motor1, POS_VEL)
    C->>S: __write_motor_param 写 RID 10，帧 ID 0x7FF
    loop 轮询最多 10 次
        C->>S: recv_set_param_data() 读回包
        C->>O: 写入 temp_param_dict[RID 10]
    end
    T->>C: read_motor_param 读取 sub_ver Gr PMAX MST_ID VMAX TMAX
    C->>S: __read_RID_param 发读取帧，轮询 temp_param_dict
    T->>C: save_motor_param(Motor1)
    C->>C: disable(Motor1) 先失能
    C->>S: 发保存帧 0xAA，帧 ID 0x7FF
    T->>C: enable(Motor1)
    C->>S: __control_cmd 发使能 0xFC
    loop 10000 次，每次 sleep 1 ms
        T->>C: control_Pos_Vel(Motor1, sin(t) * 8, 30)
        C->>S: __send_data，帧 ID 为 0x100 加 SlaveID
        C->>S: recv() 读串口
        C->>O: __process_packet（CMD 0x11）调用 recv_data(q, dq, tau, err)
        T->>O: getPosition / getVelocity / getTorque / getError 打印状态
    end
    T->>S: serial_device.close()
```

图依据：dmBots/motor-sdk@0b2ede4，读过 README.md、Python例程/README.md、Python例程/u2can/README.md、Python例程/u2can/USAGE.md、Python例程/u2can/DM_Motor_Test.py、Python例程/u2can/DM_CAN.py（MotorControl 的 __init__、control_Pos_Vel、enable、recv、__process_packet、addMotor、__send_data、switchControlMode、read_motor_param、save_motor_param 等方法）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [motor-sdk 源码归档](../../sources/repos/motor-sdk.md)（<https://github.com/dmBots/motor-sdk>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [达妙科技 官方组织](https://github.com/dmBots)
