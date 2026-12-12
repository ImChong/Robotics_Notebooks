---
type: entity
project_id: opensml
code: "https://github.com/feecat/OpenSML"
tags: [ethercat, fieldbus, open-source, servo, embedded, realtime]
status: complete
updated: 2026-12-12
related:
  - ./ecat-servo.md
  - ./soem.md
  - ../concepts/ethercat-protocol.md
  - ../overview/ethercat-opensource-libs-wechat.md
original:
  - ../../sources/repos/next500-inbound-health-20261212-161.md
sources:
  - ../../sources/repos/next500-inbound-health-20261212-161.md
  - ../../sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md
  - ../../sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md
summary: "OpenSML：适配 CiA402 的轻量 SoftMotion 运动控制库，提供点位与插补。"
---

# OpenSML

## 一句话定义

适配 CiA402 的轻量 SoftMotion 运动控制库，提供点位与插补。（分类：EtherCAT 伺服 CiA402 配套；语言/形态：SoftMotion 轻量运动控制库）

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CiA402 | CAN in Automation 402 drive profile | 伺服驱动器状态机与运动模式标准 |
| CoE | CANopen over EtherCAT | 最常用的 EtherCAT 应用层协议 |
| EtherCAT | Ethernet for Control Automation Technology | 工业以太网现场总线 |

## 为什么重要

- 在 [EtherCAT 开源库清单](../overview/ethercat-opensource-libs-wechat.md) 中属于「伺服 CiA402 配套」一栏，是机器人关节总线工具链的一环。
- 想在 CNC/多轴场景自带轨迹插补而非依赖商用运动控制器时的参考。

## 核心原理

文章对该项目的描述（以下均为文章声明，未独立核查）：

- 文章称为 SoftMotion 轻量运动控制库，适配 CiA402，支持点位、插补。
- 仓库地址由文章给出。

### 架构流程图

```mermaid
flowchart TD
  PLC["PLC 控制程序（ST 语言）\nCODESYS / TwinCAT 3"] --> FB["OpenSML 功能块与 OpenSML_Axis\nPower · Home · Stop · ProfilePosition/Velocity · SyncPosition/Velocity"]
  FB --> RAMP["轨迹与速度规划（V3.x）\nS7RTT 规划器（支持连续中断无速度抖动）"]
  RAMP --> PDO["EtherCAT PDO 映射\nTargetPosition（DINT）等过程数据"]
  PDO --> DRV["CiA402 伺服驱动器\n状态机执行与编码器位置反馈"]
```

## 工程实践

- 适用场景：想在 CNC/多轴场景自带轨迹插补而非依赖商用运动控制器时的参考。
- 官方地址：<https://github.com/feecat/OpenSML>（文章给出，本次未独立打开核查）
- 协议背景见 [EtherCAT 协议基础](../concepts/ethercat-protocol.md)；主站实时调优见 [主站优化指南](../queries/ethercat-master-optimization.md)。

## 源码运行时序图

以下时序图基于仓库 `src/OpenSML_Control.txt`、`src/OpenSML_Axis.txt`、`src/OpenSML_Power.txt` 与 `src/OpenSML_ProfilePosition.txt` 的 ST 功能块源码整理，展示 PLC 周期内使能状态机与轮廓位置模式 (Mode 1) 的 PDO 交互流程。

```mermaid
sequenceDiagram
  participant Ctrl as OpenSML_Control (PLC 周期 1ms)
  participant Pwr as OpenSML_Power 功能块
  participant PP as OpenSML_ProfilePosition 功能块
  participant Axis as OpenSML_Axis (CiA402 PDO 结构体)

  Ctrl->>Pwr: 调用 OpenSML_Power(Axis, xEnable, xEmergencyStop)
  Pwr->>Axis: ControlWord.2 := xEmergencyStop (QuickStop)
  opt iState = 0 且 Axis.StatusWord.3 为真 (存在故障)
    Pwr->>Axis: iState = 10 -> ControlWord.7 := TRUE (FaultReset) 直到 StatusWord.3 清零
  end
  Pwr->>Axis: iState = 20 -> ControlWord.1 := TRUE 等待 StatusWord.0 (ReadyToSwitchOn)
  Pwr->>Axis: iState = 30 -> ControlWord.0 := TRUE 等待 StatusWord.1
  Pwr->>Axis: iState = 40 -> Target_Position := Position_Actual_Value, ControlWord.3 := TRUE 等待 StatusWord.2
  Pwr-->>Ctrl: iState = 50 -> xDone := TRUE

  Ctrl->>PP: 调用 OpenSML_ProfilePosition(Axis, xEnable, xExecute, diTargetPosition, udiProfileVelocity)
  PP->>Axis: ControlWord.5 := xContinueMove, ControlWord.6 := xRelativeMode, ControlWord.4 := xExecute & (iState = 20)
  PP->>Axis: iState = 10 -> Modes_of_operation := 1 等待 Modes_of_operation_display = 1 与 StatusWord.2
  PP->>Axis: iState = 20 -> 写入 Profile_Velocity 与 Target_Position
  Axis-->>PP: 通过 StatusWord.10/12/13/14 反馈 xBusy, xDone, xMoving 或故障跳转 iState = 999
```

## 局限与风险

- **开源状态：** 文章声明为公开仓库；**本次会话无法访问该仓库，开源程度/许可证未独立核查**，待后续按 ingest 步骤 2.5 补查。
- **推测/待核查：** 未核查其语言、许可证与依赖的主站（是否基于 SOEM/IgH）。
- EtherCAT 协议本身不开源，协议栈代码开源，ESC 硬件芯片需单独购买（文章避坑提醒）。

### 原文核对：证据与适用边界

项目面向 CODESYS 或 TwinCAT3 的简单 CiA402 轴运动；README 区分这一范围与复杂多轴插补。

不能等同于 PLC 安全标准认证或完整 SoftMotion 替代。

## 关联页面

- [Time-Optimal Path Parameterization（TOPP）](../methods/time-optimal-path-parameterization.md) — 点位和插补可与路径时间参数化分层对照，支持插补不代表提供时间最优求解。
- [PID Control（比例-积分-微分控制）](../methods/pid-control.md) — SoftMotion 生成参考轨迹，伺服驱动器负责反馈跟随，轨迹平滑与闭环稳定需分别验证。

- [ecat-servo](./ecat-servo.md)
- [soem](./soem.md)
- [ethercat-protocol](../concepts/ethercat-protocol.md)
- [ethercat-opensource-libs-wechat](../overview/ethercat-opensource-libs-wechat.md)

## 参考来源

- [固定版原文核对](../../sources/repos/next500-inbound-health-20261212-161.md)

- [sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md](../../sources/blogs/wechat_ethercat_opensource_libs_qt_adventure.md)
- [sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md](../../sources/raw/wechat_ethercat_opensource_libs_qt_adventure_2026-10-14.md)

## 推荐继续阅读

- EtherCAT Technology Group：<https://www.ethercat.org/>
- 文章原文：<https://mp.weixin.qq.com/s/C34QLsVb7Sd-GlvPvQlGKQ>
