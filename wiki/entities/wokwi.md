---
type: entity
tags: [software, simulation, embedded, firmware, iot, arduino, esp32, education, wokwi]
status: complete
updated: 2026-11-12
related:
  - ../overview/motor-drive-firmware-bus-protocols.md
  - ./simplefoc.md
  - ./platformio-core.md
  - ./betaflight.md
  - ./inmoov-humanoid.md
  - ./tinkercad.md
  - ./robotics-lab-movez.md
  - ../concepts/uart-serial-communication.md
  - ../concepts/processor-in-the-loop-sim2real.md
  - ../concepts/mqtt-protocol.md
  - ./mosquitto.md
sources:
  - ../../sources/sites/wokwi-com.md
original:
  - ../../sources/sites/wokwi-com.md
summary: "Wokwi：浏览器端嵌入式电路仿真器，覆盖 Arduino/ESP32/STM32/Pico 与传感器外设；支持 Wi-Fi/MQTT、逻辑分析仪、GDB、VS Code/CLion 与 wokwi-cli CI——用于机器人固件 bring-up 与教学，而非刚体物理 RL 训练。"
---

# Wokwi

**Wokwi**（[wokwi.com](https://wokwi.com/)）是面向 **MCU + 外围电路** 的 **在线电子仿真平台**：在浏览器里组装 Arduino、ESP32、STM32、Raspberry Pi Pico 与传感器/显示器/总线外设，运行真实工具链编译出的固件，并可选接入 Wi-Fi、GDB 与自动化测试。**它不是** MuJoCo / Isaac 类的机器人物理仿真器，而是机器人栈中 **嵌入式 bring-up、IoT 遥测原型与教学** 的轻量工具。

## 一句话定义

Wokwi 用模拟 MCU 与外设执行编译后的固件，以低成本复现串口、I2C、SPI 等接口逻辑和自动化测试；它不模拟机器人刚体动力学或接触。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MCU | Microcontroller Unit | 微控制器，执行固件闭环的片上处理器 |
| GDB | GNU Debugger | GNU 调试器，断点与变量检查 |
| I2C | Inter-Integrated Circuit | 两线串行总线，IMU/磁编等外设常用 |
| SPI | Serial Peripheral Interface | 四线串行外设总线 |
| UART | Universal Asynchronous Receiver-Transmitter | 异步串口，日志与 Bootloader 常用 |
| MQTT | Message Queuing Telemetry Transport | 轻量发布/订阅消息协议，IoT 遥测常用 |
| CI | Continuous Integration | 持续集成，自动化构建与测试流水线 |
| ESP-IDF | Espressif IoT Development Framework | 乐鑫官方 ESP32 开发框架 |

## 为什么重要

- **焊板前的协议冒烟**：I2C 地址冲突、UART 波特率、SPI 片选时序等问题可在仿真里先暴露，降低机器人底软集成返工。
- **与开源电机/人形生态对齐**：[SimpleFOC](./simplefoc.md) 支持的 Arduino / ESP32 / STM32 栈、[InMoov](./inmoov-humanoid.md) 的 Arduino 控制链、创客级舵机/传感器课程，都可在无硬件时复现核心外设交互。
- **ESP32 IoT 路径官方背书**：[ESP-IDF 文档](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/third-party-tools/wokwi.html) 将 Wokwi 列为第三方仿真工具，并说明 VS Code、CLion、`wokwi-cli` 与 `pytest-embedded-wokwi` 工作流。
- **补「物理仿真管不了」的一层**：腿足 RL 的 [仿真器选型](../queries/simulator-selection-guide.md) 讨论的是刚体与接触；Wokwi 覆盖 **固件线程、外设寄存器语义与网络栈**——与 [处理器在环 Sim2Real](../concepts/processor-in-the-loop-sim2real.md) 目标相邻，但 fidelity 与搭建成本远低于全栈 PiL。

## 核心原理：固件与外设协同仿真

### 仿真对象分层

| 层 | Wokwi 覆盖 | 机器人语境 |
|----|------------|------------|
| **MCU 核** | AVR、Xtensa/RISC-V ESP32、ARM STM32、RP2040 | 关节板、遥测节点、接收机协处理器 |
| **片上外设 + 总线** | GPIO、PWM、ADC、I2C/SPI/UART 仿真 | IMU、磁编、舵机驱动、MSP/CRSF 等串口生态 |
| **板级元件库** | 传感器、OLED、LED 矩阵、SD 卡、逻辑分析仪探针 | 原型验证与教学演示 |
| **网络** | Wi-Fi 仿真（MQTT/HTTP/NTP） | 状态上报、远程调参、云端日志 |
| **刚体/接触** | **不覆盖** | 需 MuJoCo / Isaac / PyBullet 等物理引擎 |

### 开发与自动化链路

```mermaid
flowchart LR
  IDE["VS Code / CLion / 浏览器 IDE"]
  BUILD["平台工具链\nArduino / ESP-IDF / Pico SDK"]
  SIM["Wokwi 仿真内核\nMCU + 外设 + Wi-Fi"]
  DBG["Web GDB / 逻辑分析仪"]
  CI["wokwi-cli + YAML 场景\nGitHub Actions / pytest"]

  IDE --> BUILD --> SIM
  SIM --> DBG
  BUILD --> CI --> SIM
```

- **浏览器即用**：分享链接即可复现电路与固件，适合课程与 issue 复现。
- **本地 IDE**：VS Code 插件与 CLion 集成，保持与生产仓库相同的目录结构。
- **CI 回归**：`wokwi-cli` 跑场景、截图对比；ESP-IDF 侧可用 `pytest-embedded-wokwi` 接入官方测试框架。

### 与 Betaflight / PX4 的边界

[Betaflight](./betaflight.md) 等飞控固件面向 **STM32 飞控板真机烧录**；Wokwi 可仿真部分 STM32 与外设教学场景，但 **不能** 作为 FPV 飞控 SITL 或 PX4 动力学替代品。空中栈仿真仍见 [多旋翼栈总览](../overview/multirotor-simulation-planning-control-stack.md)。

## 工程实践

以机器人传感器节点为例，先在 Wokwi 配置目标 MCU、I2C 设备和 UART 调试串口，加载与实机一致的固件构建产物；启动仿真并核对地址扫描、寄存器读写与串口日志，再使用 `wokwi-cli` 将关键用例纳入回归。仿真通过后仍需在真机测量电气时序、噪声与实时性，此步骤不可省略。

### 源码运行时序图

**不适用**：Wokwi 为在线商业嵌入式硬件仿真服务，核心网页仿真器引擎不开源。

## 局限与风险

- **误区：Wokwi = 机器人仿真器** — 无浮基动力学、接触力或关节 RL 环境；locomotion 训练应选 [MuJoCo](./mujoco.md) / [Isaac Lab](./isaac-lab.md) 等。
- **误区：Wi-Fi 仿真等于真机射频环境** — 协议栈可跑通，但延迟、丢包与天线遮挡与实物仍有差距。
- **局限：实时硬约束** — 不适合验证 EtherCAT DC、kHz 级全关节 CAN 同步等 **硬实时总线** 细节；该层见 [电机底软通信总览](../overview/motor-drive-firmware-bus-protocols.md)。
- **局限：商业授权** — 个人免费；团队 CI、高级调试与 Classroom 需付费计划。
- **与 Tinkercad 对照**：[Tinkercad](./tinkercad.md) Circuits 更偏 **Arduino/micro:bit 课堂一体（含 3D）**；需要 ESP32/STM32、GDB 或 `wokwi-cli` CI 时优先 Wokwi。

## 参考来源

- [Wokwi 官网归档](../../sources/sites/wokwi-com.md)
- [Wokwi Docs](https://docs.wokwi.com/)
- [ESP-IDF：Wokwi 第三方工具](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/third-party-tools/wokwi.html)

## 关联页面

- [Velxio](./velxio.md) — 开源核心、真实固件与 ngspice-WASM 数模协同的嵌入式仿真平台；官网商业版与开源自部署能力须区分。

- [电机驱动器底软通信协议总览](../overview/motor-drive-firmware-bus-protocols.md)
- [SimpleFOC](./simplefoc.md)
- [PlatformIO Core](./platformio-core.md) — 配置驱动的嵌入式构建、包管理与 CLI 测试工具
- [Betaflight](./betaflight.md)
- [InMoov](./inmoov-humanoid.md)
- [UART 串行通信](../concepts/uart-serial-communication.md)
- [处理器在环 Sim2Real](../concepts/processor-in-the-loop-sim2real.md)
- [Tinkercad](./tinkercad.md) — Autodesk 浏览器端 3D + Arduino/micro:bit 入门仿真
- [Robotics Lab（Movez）](./robotics-lab-movez.md) — 侧重浏览器 3D 元件装配和交互教学，电气模型精度未获验证；不同于可运行固件的 Wokwi。
- [Robot Sensor Interface and Integration · 机器人传感器接口与集成](../methods/robot-sensor-integration.md)：支持在虚拟 MCU 上仿真 I2C、SPI、UART 与 IMU/传感器外设交互，用于硬件焊板前的接口驱动联调。
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：集成 VS Code/CLion 工具链、GDB 调试与 wokwi-cli 自动化测试，支撑嵌入式控制与遥测固件的软件系统集成与 CI 回归。

## 推荐继续阅读

- [Wokwi — Supported Hardware](https://docs.wokwi.com/getting-started/supported-hardware)
- [GDB Debugging on Wokwi](https://docs.wokwi.com/gdb-debugging)
- [Wokwi for VS Code](https://docs.wokwi.com/vscode)
