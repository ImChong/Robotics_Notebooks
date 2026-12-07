---

type: entity
tags: [repo, framework, motor-control, foc, bldc, embedded, open-source, simplefoc]
status: complete
updated: 2026-12-07
related:
  - ../queries/actuator-drive-chain-selection-loop.md
  - ../comparisons/open-source-qdd-actuator-projects.md
  - ../concepts/field-oriented-control.md
  - ../overview/motor-drive-firmware-bus-protocols.md
  - ./moteus.md
  - ./tinymovr.md
  - ./atom01-firmware.md
  - ./wokwi.md
  - ./tinkercad.md
  - ./kicad.md
  - ../concepts/can-bus-protocol.md
  - ../../roadmap/depth-torque-motor-design.md
  - ../overview/cpp-motion-control-open-source-libraries-map.md
original:
  - ../../sources/repos/pcb-design-readme-review-2026-11-16.md
sources:
  - ../../sources/repos/simplefoc_arduino_foc.md
  - ../../sources/sites/simplefoc_documentation.md
  - ../../sources/personal/open_source_qdd_actuator_learning_curator.md
  - ../../sources/blogs/wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md
summary: "SimpleFOC 是社区驱动的开源 FOC 生态：Arduino-FOC 库、官方 Shield/Mini 参考硬件与 docs.simplefoc.com 文档，面向 BLDC/步进电机的跨平台低功率闭环控制与学习；力矩关节路线中作为 Stage 1 入门，之后衔接到 moteus/Tinymovr。"
---

# SimpleFOC（Arduino-FOC 生态）

## 一句话定义

**SimpleFOC** 指围绕 [Arduino-FOC](https://github.com/simplefoc/Arduino-FOC) 库形成的开源项目：跨 MCU 的 **磁场定向控制** 实现、模块化硬件对象（电机 / 驱动 / 传感器 / 电流采样）、官方低成本驱动板，以及活跃的文档与社区（[simplefoc.com](https://simplefoc.com/) · [docs.simplefoc.com](https://docs.simplefoc.com/) · [community.simplefoc.com](https://community.simplefoc.com/)）。

## 一句话定义

SimpleFOC 是以 C++ 库、参考驱动板和官方文档组成的跨平台 FOC 生态，用于组合电机、传感器、驱动器与微控制器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FOC | Field-Oriented Control | 无刷电机的磁场定向控制 |
| BLDC | Brushless DC Motor | 无刷直流电机 |
| PWM | Pulse-Width Modulation | 脉宽调制，驱动电机与功率器件 |
| BOM | Bill of Materials | 物料清单，硬件零部件列表 |
| CAN | Controller Area Network | 电机/关节常用的现场总线通信协议 |
| EtherCAT | Ethernet for Control Automation Technology | 高实时性工业以太网总线 |
| API | Application Programming Interface | 应用程序编程接口 |

## 为什么重要

- 在机器人栈中，它位于 **「驱动器底软之下的 MCU 电流环原型层」**：适合理解 FOC 如何产生力矩，而不必先购买 Odrive/VESC 级成品。
- 与仓库已有的 [电机底软通信总览](../overview/motor-drive-firmware-bus-protocols.md) 互补：后者讲 CANopen/私有帧 **协议**；SimpleFOC 讲 **算法与嵌入式实现**。
- 学生项目、云台、小型执行器、开源人形/四足的 **自研关节板** 常见引用；v2.4 起支持 `estimated_current`、多电机电流采样与 ESP32/STM32 优化，工程可用性提升。

## 核心机制

### 软件：Arduino SimpleFOClibrary

| 组件 | 职责 |
|------|------|
| `BLDCMotor` / `StepperMotor` | 极对数、限流、控制模式 |
| `Sensor` | 编码器、磁编、霍尔 |
| `BLDCDriver` | 三相 PWM 与驱动芯片抽象 |
| `CurrentSense` | inline / low-side 电流反馈（可选） |
| `motor.loopFOC()` | 扭矩环：FOC 与调制 |
| `motor.move()` | 运动环：位置/速度/力矩目标 |

**控制模式正交**：任意运动模式（如 `velocity`、`angle_openloop`）可与电压、`foc_current`、`estimated_current` 等扭矩模式组合。

### 硬件：SimpleFOCBoards（参考设计）

- **SimpleFOCShield v3.2** — Arduino 叠层，DRV8313，可选 inline 电流采样，可堆叠双电机。
- **SimpleFOCMini v1.1** — 小型模块，适合空间受限原型。

原理图与制板指南在文档开源（官方参考板历史多用 EasyEDA；自研改版亦可用 [KiCad](./kicad.md) 重绘并导出 Gerber）；与商业 **CiA402 伺服** 相比功率与互操作性有限，但 BOM 与可读性友好。

### 生态对照（文档自述）

SimpleFOC 强调 **简单与组合广度**；高功率、高集成产品常选 Odrive、VESC、mjbots 等。部分第三方板卡固件可替换为 Arduino-FOC 实现。

```mermaid
flowchart TB
  subgraph host["上层（可选）"]
    ROS["ROS / 主控\n目标速度/力矩"]
    CAN["CAN 私有帧\n(自研协议)"]
  end
  subgraph sfoc["SimpleFOC 栈"]
    LIB["Arduino-FOC\nmove + loopFOC"]
    MCU["STM32 / ESP32 / Teensy / Pico …"]
    DRV["Shield / Mini / 第三方驱动"]
  end
  MOT["BLDC / Stepper"]

  ROS --> CAN
  CAN --> LIB
  LIB --> MCU --> DRV --> MOT
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as angle_control.ino
  participant M as FOCMotor
  participant E as Encoder
  participant B as BLDCMotor
  participant D as 驱动器
  U->>M: setup 绑定传感器和驱动器，执行 initFOC
  loop Arduino loop
    U->>M: loopFOC 推进低层闭环
    M->>E: 更新角度与电角度
    M->>B: setPhaseVoltage 写入相电压
    B->>D: setPwm 更新三相 PWM
    U->>M: move 用角度目标更新外环控制
  end
```

以编码器位置控制 Arduino 示例说明调用顺序。loopFOC 和 move 在当前版本由 FOCMotor 基类提供，BLDCMotor 实现电压施加。

> 核对依据（2026-12-07，静态阅读）：[`simplefoc/Arduino-FOC@b3d8f393`](https://github.com/simplefoc/Arduino-FOC/tree/b3d8f3931342ae68a980d0140e24b9048eba098b) 的 [`examples/motion_control/position_motion_control/encoder/angle_control/angle_control.ino`](https://github.com/simplefoc/Arduino-FOC/blob/b3d8f3931342ae68a980d0140e24b9048eba098b/examples/motion_control/position_motion_control/encoder/angle_control/angle_control.ino)、[`src/common/base_classes/FOCMotor.cpp`](https://github.com/simplefoc/Arduino-FOC/blob/b3d8f3931342ae68a980d0140e24b9048eba098b/src/common/base_classes/FOCMotor.cpp)、[`src/BLDCMotor.cpp`](https://github.com/simplefoc/Arduino-FOC/blob/b3d8f3931342ae68a980d0140e24b9048eba098b/src/BLDCMotor.cpp)。

## 常见误区或局限

- **误区：SimpleFOC 等于机器人关节商用方案** — 数安培级、MCU 调度与散热需自行验证；人形量产关节多用厂商驱动器 + CAN/EtherCAT。
- **误区：只装库不标定** — 极对数、方向、传感器 offset、电流相序需对齐例程完成，否则易振鸣或过流。
- **局限：实时与确定性** — 无 EtherCAT DC 级多轴同步；硬实时需自选 MCU、定时器与裸机/RTOS 策略。
- **局限：文档与版本** — 应锁定库版本并对照 [release notes](https://github.com/simplefoc/Arduino-FOC/releases)；社区视频可能落后于 v2.4 API。

## 一手资料核对（2026-11-03）

> 来自 [C/C++ 运动控制开源库清单](https://mp.weixin.qq.com/s/RIXXIltQ0ABoBO_OVLZTZw) 的交叉核对；以一手资料为准。

| 项 | 内容 |
|----|------|
| **仓库** | [https://github.com/simplefoc/Arduino-FOC](https://github.com/simplefoc/Arduino-FOC) |
| **许可（核查）** | MIT（LICENSE：MIT，Antun Skuric 2020） |
| **最近提交** | 2026-10-04 |
| **论文 / 文档** | 本次未核对论文 |

- **文章说法：** C++；MIT；BLDC/PMSM 的 FOC，电流/速度/位置环；STM32、ESP32、RP2040、Arduino
- **核对结论：** 许可一致；平台列表未逐项核对。

## 关联页面

- [执行器驱动链选型闭环知识链](../queries/actuator-drive-chain-selection-loop.md) — 本页处于驱动链 **②层 电机驱动固件 FOC**（电流环带宽 vs 编码器分辨率/标定）
- [开源 QDD 执行器项目对比](../comparisons/open-source-qdd-actuator-projects.md) — 学习阶梯 Stage 1；之后接 [moteus](./moteus.md) / [Tinymovr](./tinymovr.md)
- [磁场定向控制（FOC）](../concepts/field-oriented-control.md)
- [电机驱动器底软通信协议总览](../overview/motor-drive-firmware-bus-protocols.md)
- [Atom01 Firmware](./atom01-firmware.md)（开源人形底层固件对照）
- [Wokwi](./wokwi.md) — 无硬件时在浏览器验证 Arduino/ESP32/STM32 外设与 FOC 原型
- [Tinkercad](./tinkercad.md) — Arduino/micro:bit 课堂级电路与积木入门（再迁移真板）
- [KiCad](./kicad.md) — 自研驱动板原理图与 PCB layout
- [力矩电机设计纵深](../../roadmap/depth-torque-motor-design.md)
- [PID Control（比例-积分-微分控制）](../methods/pid-control.md) — 位置/速度运动环需与 loopFOC 的电流或电压扭矩模式分开理解与整定。
- [Joint Actuator Parameter Identification（关节执行器参数辨识）](../methods/joint-actuator-parameter-identification.md) — 从低功率电机实验过渡到关节模型时，需辨识摩擦与反射惯量，而非只调整反馈增益。

## 参考来源

- [官方 README 通读复核（2026-11-16）](../../sources/repos/pcb-design-readme-review-2026-11-16.md) — 完整正文、版本校验与复现边界。

- [sources/repos/simplefoc_arduino_foc.md](../../sources/repos/simplefoc_arduino_foc.md)
- [sources/sites/simplefoc_documentation.md](../../sources/sites/simplefoc_documentation.md)
- [simplefoc/Arduino-FOC](https://github.com/simplefoc/Arduino-FOC)
- [开源 QDD 执行器学习策展](../../sources/personal/open_source_qdd_actuator_learning_curator.md)

## 推荐继续阅读

- [Theory corner](https://docs.simplefoc.com/theory_corner) — PID、对齐与滤波
- [Motor parameter measurement](https://docs.simplefoc.com/) — 文档内电机参数测量指南（docs 导航）

## 工程实践

先选驱动器与位置传感器并限制电源电压、电流，完成 sensor、driver、motor 初始化及 initFOC 校准。主循环持续调用 loopFOC 与 move；有电流采样时还须检查相序、极性与采样同步。
