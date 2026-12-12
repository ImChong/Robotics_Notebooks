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
  - ../../sources/repos/pika_sdk.md
summary: "用于分别连接 Pika Sense 和 Gripper，并取得采集信号或下发夹爪命令。"
institutions:
  - agilex
original:
  - ../../sources/repos/pika_sdk.md
---

# Pika SDK｜松灵采集设备 Python 接口

## 一句话定义

用于分别连接 Pika Sense 和 Gripper，并取得采集信号或下发夹爪命令。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDK | Software Development Kit | 软件接口和开发示例 |
| API | Application Programming Interface | 主机程序调用接口 |
| USB | Universal Serial Bus | 相机和串口适配器的接入方式 |

## 为什么重要

示范采集端测得的运动或开合不等同于目标机器人执行状态。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

示例分别建立两条串口；采集端解码测量，应用逻辑根据开合数据算出输入后再交给 Gripper。Sense 另有鱼眼、深度相机和追踪器入口。

| 字段 | 内容 |
|------|------|
| 机构 | 松灵机器人 |
| 类别 | SDK/驱动 |
| 官方组织 | https://github.com/agilexrobotics |

## 工程实践

串口、标定、相机同步和追踪器配置分开检查，采集回调及夹爪输出须分别检查。

固定 [源码快照](https://github.com/agilexrobotics/pika_sdk/tree/902b476df86c7f140b98dde6254c5d491e002c6a) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

仅核对样例端的数据链路；不是共享时钟证明，不报告重定向生成数据的质量。

许可：根目录为 LGPL v3 文本，依赖条款独立核对。 本次仅静态核对。

## 源码运行时序图

入口：`python examples/sense_control_gripper.py`（Sense 编码器遥操作 Gripper；需 `/dev/ttyUSB0`、`/dev/ttyUSB1` 两个串口设备）

```mermaid
sequenceDiagram
    participant Ex as examples/sense_control_gripper.py main()
    participant Se as pika/sense.py Sense
    participant GrSC as pika/serial_comm.py SerialComm（Sense 串口）
    participant Gr as pika/gripper.py Gripper
    participant GrSC2 as SerialComm（Gripper 串口）
    Ex->>Se: sense('/dev/ttyUSB0').connect()
    Se->>GrSC: connect() 打开串口 460800 8N1
    Se->>GrSC: start_reading_thread(callback=_data_callback)
    Note over GrSC: 后台线程 _reading_thread_func：read_data → _find_json 括号配对解析
    GrSC-->>Se: _data_callback(json)，写入 encoder_data（AS5047 的 angle、rad）
    Ex->>Gr: Gripper('/dev/ttyUSB1').connect()
    Gr->>GrSC2: connect() 并启动读线程（电机状态回调）
    Ex->>Gr: enable()
    Gr->>GrSC2: send_command(CommandType.ENABLE)
    loop while True，每 0.03 s
        Ex->>Se: get_encoder_data() / get_gripper_distance()
        Se-->>Ex: encoder_data['rad']、开口距离 mm
        Ex->>Gr: get_motor_data()
        Gr-->>Ex: 电机状态（含 Current）
        Ex->>Gr: set_motor_angle(encoder_data['rad'])
        Gr->>GrSC2: send_command(POSITION_CTRL, rad)，rad 小于 0 时截为 0
    end
```

图依据：agilexrobotics/pika_sdk@902b476，读过 README.md、examples/sense_control_gripper.py、pika/__init__.py、pika/sense.py、pika/serial_comm.py、pika/gripper.py（enable、set_motor_angle 部分）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照 SDK、通信与驱动接入。

## 参考来源

- [pika_sdk 源码归档](../../sources/repos/pika_sdk.md)（<https://github.com/agilexrobotics/pika_sdk>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 本轮固定源码、核对范围与边界见上方原始归档。

## 推荐继续阅读

- [松灵机器人 官方组织](https://github.com/agilexrobotics)
