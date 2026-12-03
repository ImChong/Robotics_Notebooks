---
type: entity
title: "KRC Actuator：四足机器人摆线关节执行器 / DIY Cycloidal Actuator for Quadrupeds"
status: complete
updated: 2026-12-03
project_id: krc-actuator
code: https://github.com/KoshiroRobot/KRC-Actuator
tags: [hardware, actuator, quadruped, cycloidal, foc, can]
summary: "Koshiro Robot Creator 的自制四足关节原型：外转子无刷电机、9:1 摆线减速器、STM32G431 自研 FOC 与 Raspberry Pi SocketCAN 工具。公开执行器设计和单台台架结果，不是整机步态验证。"
original:
  - ../../sources/repos/koshiro_krc_actuator.md
sources:
  - ../../sources/repos/koshiro_krc_actuator.md
related:
  - ../concepts/field-oriented-control.md
  - ../concepts/can-bus-protocol.md
  - ../methods/mit-joint-impedance-mode-tuning.md
  - ../methods/joint-actuator-parameter-identification.md
  - ../queries/actuator-drive-chain-selection-loop.md
  - ../comparisons/open-source-qdd-actuator-projects.md
  - ./internal-cycloidal-actuator.md
---

# KRC Actuator：四足机器人摆线关节执行器 / DIY Cycloidal Actuator for Quadrupeds

## 一句话定义

Koshiro Robot Creator 为四足项目制作的关节执行器原型，以 9:1 摆线减速器、自研磁场定向驱动和链式布线，降低重复组装 12 个关节的工作量。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BLDC | Brushless Direct Current Motor | 无刷直流电机 |
| FOC | Field-Oriented Control | 在旋转坐标系中调节电机电流 |
| CAN | Controller Area Network | 主机与驱动节点之间的通信总线 |
| CPL | Component Placement List | PCB 贴片件的位置和朝向表 |

## 为什么重要

重点不是做得最紧凑，而是让机械叠装、供电与布线适合小批量重复构建。不同于把减速器塞进定子内孔的 [Internal Cycloidal Actuator](./internal-cycloidal-actuator.md)，KRC 将 3D 打印减速器和驱动板留在定子之外，便于装配并减少靠近定子的热影响。作者开放执行器结构、电路、固件与主机工具，便于把各层设计与测试读在一起。

## 核心原理

```mermaid
flowchart LR
  host["树莓派主机：运动目标与反馈"] -->|经典 CAN| ctrl["STM32G431：阻抗与电流闭环"]
  pow["链式供电"] --> drv["功率级"]
  ctrl -->|PWM| drv --> motor["无刷电机"] --> red["9:1 摆线减速器"] --> joint["关节输出"]
  motor -->|转子角度| ctrl
  drv -->|相电流采样| ctrl
  ctrl -->|反馈帧| host
```

- 机械侧将铝板、电机、轴承和摆线减速机构叠装。作者展示无电流时的反驱，并保留少量间隙，没有把样机描述为零背隙。
- 主机 CAN 与链式电源是两条不同路径，不是用一根 CAN 信号线给关节供电。源码虽然使用 STM32 的 FDCAN 外设，固件选的是 **Classic CAN**，主机服务配置 1 Mbit/s；这不是对 12 轴端到端延迟的实测。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant H as host/krc.py
    participant C as CAN 接收回调
    participant A as ADC 采样回调
    participant M as 功率级和电机
    H->>C: 发送 p、v、Kp、Kd、前馈力矩
    C->>C: 解包，更新目标并处理状态门控
    C-->>H: 返回驱动反馈
    loop 板端采样与调节
        M-->>A: 取得相电流，采集转子状态
        A->>A: 检查状态，按阻抗目标求力矩与电流参考
        A->>M: foc_step 更新三相 PWM
    end
```

主机单轴路径可从 `mit_cmd()` 和 `run()` 追到 `poll_fb()`；板端追到 `HAL_FDCAN_RxFifo0Callback()`、`mit_send_feedback()` 和 `HAL_ADC_ConvCpltCallback()`。回包由 CAN 处理触发，不是每次 FOC 中断都发送。固件 `PWM_HZ` 为 25 kHz；这是板端配置值，不是主机更新频率。

## 工程实践

| 观察项 | 作者演示或代码口径 |
|---|---|
| 裸电机 | 最高转速约 63 rad/s；台架电源限流 7.1 A 时，报告约 1.96 N·m 峰值 |
| 带减速器 | 最高转速约为裸电机的 1/9；峰值输出约为理想传动估算的六成，按上述近似值折算约 10.6 N·m |
| 性能解释 | 作者将高负载额外损失归因于滑动轴套摩擦和打印件变形的可能影响，未做受控分离；峰值比值不是整张效率图 |
| 交付内容 | STEP、EAGLE 源文件、Gerber、BOM/CPL、STM32CubeIDE 工程和预编译固件、树莓派工具；根许可证 MIT |

## 局限与风险

- 作者视频展示 12 套执行器制作与演示，未报告 12 轴承载下的同步步态、全总线最坏延迟或耐久结果。不要把视频中的执行器数量当作四足整机验收。
- 台架演示未给出连续力矩、热降额曲线、量化背隙、寿命或测量不确定度。选型应区分峰值与持续输出；本页没有独立复现实测。

## 关联页面

- [KRC Leg](krc-leg.md)：视频同款单腿的 STEP、膝连杆运动映射与单腿集成口径；与本页的执行器台架结果分开。

- [磁场定向控制](../concepts/field-oriented-control.md)；[CAN 总线协议](../concepts/can-bus-protocol.md)
- [MIT 关节阻抗模式参数整定](../methods/mit-joint-impedance-mode-tuning.md)：理解位置、速度误差和前馈力矩如何共同形成关节力矩目标；不直接照搬其他电机的参数。
- [关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md)：从单点峰值演示进一步区分摩擦、反射惯量与传动影响；KRC 本次未做这些辨识。
- [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md)：按负载、温升和可靠性约束比较驱动链方案。
- [开源 QDD 执行器对比](../comparisons/open-source-qdd-actuator-projects.md)
- [力矩电机设计纵深路线 Stage 6](../../roadmap/depth-torque-motor-design.md)：从裸电机试验进入整关节台架验收。

## 参考来源

- [KRC Actuator 原始资料归档](../../sources/repos/koshiro_krc_actuator.md)
- [Koshiro Robot Creator 的原始演示](https://www.youtube.com/watch?v=Y_6SMIFWOcY)

## 推荐继续阅读

- [电机测功机](../concepts/motor-dynamometer.md)：把峰值演示与负载下的转速、力矩、温升曲线分开。
