---
type: entity
project_id: phobia-motor-controller
project: https://github.com/rombrew/phobia
code: https://github.com/rombrew/phobia
tags: [hardware, motor-control, foc, pmsm, stm32, pcb, open-source]
status: complete
updated: 2026-11-29
summary: "Phobia Motor Controller 将 STM32F4/F7 电机控制固件、PMSM 数值台架和 REV5A/REV5B KiCad 功率板设计公开，可对照学习同步采样、FOC 和板级工程边界。"
related:
  - ../concepts/field-oriented-control.md
  - ./vesc.md
  - ./moteus.md
  - ../methods/pid-control.md
  - ../methods/joint-actuator-parameter-identification.md
  - ../queries/actuator-drive-chain-selection-loop.md
  - ../../roadmap/depth-torque-motor-design.md
sources:
  - ../../sources/repos/phobia-motor-controller.md
  - ../../sources/repos/phobia-pcb.md
original:
  - ../../sources/repos/phobia-motor-controller.md
  - ../../sources/repos/phobia-pcb.md
---

# Phobia 电机控制器 / Phobia Motor Controller

## 一句话定义

**Phobia Motor Controller（PMC）** 是面向永磁同步电机的开源控制器，提供 STM32F4/F7 固件、数值台架和独立的 KiCad 功率板设计仓，原版硬件与部分第三方板型可用同一控制核心。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PMSM | Permanent Magnet Synchronous Motor | 永磁同步电机 |
| FOC | Field-Oriented Control | 将电流投影到转子坐标系，调节磁链与转矩分量 |
| SVPWM | Space Vector Pulse Width Modulation | 将电压指令变为各相桥臂占空比 |
| HFI | High-Frequency Injection | 利用磁阻凸极性帮助低速估计位置 |
| VSI | Voltage Source Inverter | 由直流母线驱动的电压源逆变器 |
| MTPA | Maximum Torque Per Ampere | 给定电流幅值下提升转矩利用率 |

## 为什么重要

这个案例把 `ADC → FOC → PWM` 的快路径和真正的分流、栅极驱动、功率级 PCB 放在一起。适合对照 [FOC 推导](../formalizations/field-oriented-control-derivation.md) 学采样窗口与控制环，也能区分替换电调固件和替换功率板设计两类工作。

## 核心原理与硬件

- **采样与电压合成**：REV5 STM32F405 配置使用两路相电流、直流母线和三路端电压。控制核心根据占空比和开关窗口筛选电流采样；PI 电流环计算目标电压，由 SVPWM 写回占空比。源码默认 PWM 为 25 kHz，这个配置不是实测控制带宽。
- **反馈可选**：ORTEGA、KALMAN 无感估计，或使用霍尔和编码器反馈。低速 HFI 需要可辨识的电感各向异性；它可估磁轴但不单独判定极性，初始化仍依赖强制对齐或已有磁链估计。弱磁、MTPA 和速度/位置外环按配置启用。
- **原版硬件**：REV5B 归档可对照八层 Gerber、分流采样、MCU 和驱动器；BOM 的 MOSFET 是 IPT010N08NM5，与 README 泛称 REV5 的 IPT007N06N 不同。应把板号、BOM、固件 `HWREV` 和散热配置绑定到相同验收记录。
- **控制接口**：CLI/PGUI、板型相关的模拟量、脉宽指令及 EPCAN；文档明确 EPCAN 使用 11 位标识符的基础帧，不据此推断 CAN FD、CANopen 或机器人关节整网同步性能。

## 流程总览

```mermaid
flowchart LR
    Input["指令：电流或速度、位置目标"] --> Ref["按模式生成 dq 电流参考"]
    Sensed["相电流、母线和端电压"] --> ADC["PWM 同步采样与校验"]
    ADC --> Pos["观察器或位置传感器"]
    ADC --> Cur["dq 电流 PI 与限制"]
    Pos --> Cur
    Ref --> Cur
    Cur --> SV["SVPWM：占空比与采样窗口"]
    SV --> Board["TIM1、栅极驱动和三相功率级"]
    Board --> Motor["PMSM"]
    Motor --> Sensed
```

## 源码运行时序图

下图对照固件 master `fc4c9a5` 的 REV5 快路径；非实时服务由 FreeRTOS 管理，不能把这些任务的频率当作电流环频率。

```mermaid
sequenceDiagram
    autonumber
    participant TIM as TIM1 与三相桥
    participant ADC as hal/adc.c
    participant IRQ as main.c 的 ADC_IRQ
    participant Core as phobia/pm.c
    participant HAL as hal/pwm.c
    TIM->>ADC: PWM 时序触发注入采样
    ADC->>ADC: ADC3 转换完成中断，读电流与电压，触发 EXTI0
    ADC->>IRQ: irq_EXTI0 调用 ADC_IRQ
    IRQ->>Core: pm_feedback 传采样和传感器反馈
    Core->>Core: 校验采样和故障、更新观察器、按模式运行控制环
    Core->>HAL: pm_voltage 通过 proc_set_DC 提交占空比
    HAL->>TIM: PWM_set_DC 写比较寄存器用于后续 PWM 周期
```

## 工程实践

- 代码与 PCB 分别使用 GPLv3 与 CC BY-SA 4.0；[固件归档](../../sources/repos/phobia-motor-controller.md) 和 [PCB 归档](../../sources/repos/phobia-pcb.md) 提供固定版本入口。GitHub 发布包 `default-511`、测试用 master 和制造档案 REV5A/REV5B 是三个不同的版本维度。
- 本次在主机执行官方 `make -C bench test`，四个数值电机模型场景的测试过程退出码为 0，并检查 REV5A/REV5B 的 Gerber ZIP 完整性。未运行 ARM 构建、实物装配、电流与热测试。
- 对接 [VESC](./vesc.md) 硬件需核对项目列明的具体板型与采样拓扑。低侧、在线分流和不同输入引脚配置不能仅按外壳名兼容；STEP/DIR 与部分模拟角度传感方案在官方资料仍标为实验性。

## 局限与风险

README 中的 5–52 V 和最高 120 A 是作者对特定 REV5 条件的标称值；不是 REV5B 在某一热条件下的持续能力，也不是电池电流或机器人额定力矩。第一台样板需独立核验保护、回馈路径和热设计，不能把数值 bench、自检或 Gerber 压缩包通过当成实物安全认证。运行中的硬件断点会暂停闭环，官方明确提示存在过流风险。

## 关联页面

- [磁场定向控制（FOC）](../concepts/field-oriented-control.md) — 电流调节与转矩的理论关系。
- [VESC](./vesc.md) — 部分板型可承载 PMC，但两套固件和协议并非同一项目。
- [moteus](./moteus.md) — 对照关节驱动的控制接口和用途。
- [PID 控制](../methods/pid-control.md) — 分清内层电流 PI、速度调节与位置外环，分别设定带宽与限制。
- [关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md) — 将电机探测的电阻、电感与惯量同装上减速器后的整关节参数分开验收。
- [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md) — 对照驱动板、采样、固件和总线能力的验收项。
- [扭矩电机与驱动纵深路线](../../roadmap/depth-torque-motor-design.md) — Stage 3/4 的控制路径和 PCB 实例。

## 参考来源

- [官方固件、文档与验证记录](../../sources/repos/phobia-motor-controller.md)
- [官方 PCB 与 REV5A/REV5B 资料](../../sources/repos/phobia-pcb.md)

## 推荐继续阅读

- [官方硬件设计文档](https://github.com/rombrew/phobia/blob/fc4c9a5abd4a4d6210d003a8b4bfb684aad5232c/doc/HardwareDesign.md)
- [官方固件发布页](https://github.com/rombrew/phobia/releases)
