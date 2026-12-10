---
type: entity
project_id: infrabot-h7c
project: https://yaolindong.github.io/infrabot/
code: https://github.com/YaolinDong/infrabot
tags: [yaolin-dong, open-hardware, manipulator, canfd, ros2, impedance-control]
status: complete
updated: 2026-11-30
summary: "InfraBot H7C 是七轴研究机械臂，STM32H743 负责 1 kHz 本体控制，经 CAN FD 驱动达妙关节，并通过以太网 UDP 接入主机。"
original:
  - ../../sources/sites/infrabot-project.md
  - ../../sources/repos/infrabot-h7c.md
sources:
  - ../../sources/sites/infrabot-project.md
  - ../../sources/repos/infrabot-h7c.md
related:
  - ../methods/robot-control-architecture.md
  - ../methods/admittance-control.md
  - ../comparisons/can-vs-ethercat-joint-bus.md
---
# InfraBot H7C · 七轴开源机械臂与板端实时控制

## 一句话定义

**InfraBot H7C** 是可研究机械、固件与上位机协同的七轴机械臂，STM32H743 在臂侧执行 1 kHz 关节循环，主机与电机分别使用 UDP 与 CAN FD 链路。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCU | Microcontroller Unit | 板侧控制器，不依赖 PC 调度运行关节循环 |
| CAN FD | Controller Area Network Flexible Data-rate | 控制器与达妙电机的关节总线 |
| UDP | User Datagram Protocol | 主机目标与状态遥测的以太网传输 |
| SDK | Software Development Kit | C++ / Python 主机调用接口 |
| URDF | Unified Robot Description Format | 用于描述与可视化 H7C 的运动学、模型参数 |

## 为什么重要

同一套开源项目把加工件、板级固件、协议和 ROS 2 接到一起，可以逐层定位时序问题。MCU 调度频率、上位机控制器频率、CAN FD 关节流量与端到端延迟不能从一个 1 kHz 数字互相推出。

## 核心信息

| 条目 | 说明 |
|---|---|
| 机构 | 独立开源维护者（Yaolin Dong） |
| 本体 | 7 轴加可选夹爪，公示臂重 4.63 kg；臂展、负载和重复定位精度未测 |
| 关节 | J1–J2 DM8009P、J3–J4 DM4340P、J5–J7 DM4310；CAN FD 仲裁/数据 1/5 Mbit/s |
| 板侧 | STM32H743；控制周期配置为 1 kHz，支持重力补偿、关节/笛卡尔阻抗和导纳 |
| 软件入口 | C++/Python SDK 与 ROS 2 Jazzy；LeRobot 插件在规划中 |

## 核心原理

主机既可流式给关节或末端目标，也可给控制器内部插值的运动目标。电机由控制器统一拥有；重力、阻抗、导纳等本地模式进入后不需要主机持续发目标。阻抗根据偏差产生响应，[导纳控制](../methods/admittance-control.md) 根据外力矩估计调整运动；电机反馈力矩仍含重力、加速度与摩擦，不是接触力传感器实测。见 [机器人控制系统架构](../methods/robot-control-architecture.md) 对命令、关节反馈和驱动层的划分。

```mermaid
flowchart LR
    U["ROS 2 Jazzy 或 C++ / Python SDK"] <-->|以太网 UDP| M["STM32H743：控制与监督"]
    L["本地重力、阻抗、导纳"] --> M
    M <-->|CAN FD| J["J1–J7 达妙关节"]
    P["独立硬件急停"] --> D["切断驱动器电源"]
```

## 工程实践

初次验证建议先接入官方 mock hardware 确认 ROS 2 topic/service 与 SDK 握手正常，再连接实机总线并配独立急停与机械隔离。

## 源码运行时序图

下图对应公开 ROS 2 驱动的 RT joint 路径。SDK 握手检查协议主版本，固件 `AppTasks_ControlTask` 周期执行 `AppTasks_ControlTick`，读取反馈并监督命令和故障。ROS 2 `read` 检查遥测时效，活动时退出目标模式会回报错误。实机 launch 会使能电机；初次验证先用官方 mock hardware，接实物前按安全文档隔离工作区并配独立急停。

```mermaid
sequenceDiagram
    participant R as ros2_control
    participant S as InfraBot SDK
    participant M as STM32H743
    participant J as CAN FD 关节
    S->>M: 查询协议版本和能力
    M-->>S: 返回版本
    loop 独立的控制器和主机周期
        R->>S: write 发送关节位置目标
        S->>M: UDP 目标
        J-->>M: 电机反馈
        M->>M: 执行控制循环与监督
        M->>J: 发送驱动指令
        M-->>S: 回传遥测
        S-->>R: read 返回状态与数据时效
    end
```

查看 [版本兼容表](https://github.com/YaolinDong/infrabot/blob/main/VERSIONS.md) 时区分“已发布”和“联合实测”。项目总仓、固件、SDK、ROS 2 驱动标注 Apache-2.0；机械 CAD、控制板、外壳等另有 CERN OHL 等分项条款。LeRobot 入口仍在路线图，不能当作可用部署插件。

## 局限与风险

- 文档未报告臂展、载荷或重复定位精度；1 kHz 是设计频率，未据此验证负载下的周期抖动、尾延迟、刚度或定位能力。
- 软件 STOP 是制动并保持使能，不等于切断动力；依赖主机串流的模式丢流会停至保持，板侧本地柔顺模式不因 PC 断开而自动停止。研究臂未获工业或协作认证。
- 部件源码、CAD 和协议已核对；不把主机侧测试当作板端或整机测试。

## 关联页面

- [机器人控制系统架构](../methods/robot-control-architecture.md)
- [导纳控制](../methods/admittance-control.md)
- [CAN 与 EtherCAT 关节总线对比](../comparisons/can-vs-ethercat-joint-bus.md)
- [电机与执行器设计 Stage 6](../../roadmap/depth-torque-motor-design.md#stage-6-台架验收与关节模组交付)

## 参考来源

- [官方文档与版本说明](../../sources/sites/infrabot-project.md)
- [组件源码、许可证与兼容表核对](../../sources/repos/infrabot-h7c.md)

## 推荐继续阅读

- [官方组件入口](https://github.com/YaolinDong/infrabot)
- [官方安全文档](https://github.com/YaolinDong/infrabot/blob/main/SAFETY.md)
