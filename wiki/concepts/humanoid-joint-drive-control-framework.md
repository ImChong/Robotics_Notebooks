---
type: concept
tags: [actuator, humanoid, motor-control, torque-control, impedance-control, joint-module]
status: complete
updated: 2026-12-22
related:
  - ./electric-motor-fundamentals.md
  - ./impedance-control.md
  - ./joint-friction-models.md
  - ./friction-compensation.md
  - ./joint-encoder-selection.md
  - ./joint-torque-sensor-selection.md
  - ./joint-motor-rated-current-overload.md
  - ./joint-module-no-load-velocity-vs-torque-loop.md
  - ./robot-joint-scheme-selection.md
  - ./humanoid-knee-harmonic-drive-limits.md
  - ./torque-source-abstraction-gap.md
  - ./whole-body-control.md
  - ../entities/mit-mini-cheetah.md
  - ../entities/paper-notebook-proprioceptive-actuator-design-in-the-mit-cheeta.md
  - ../entities/paper-notebook-berkeley-humanoid-a-research-platform-for-learni.md
  - ../entities/tesla-optimus.md
  - ../queries/actuator-drive-chain-selection-loop.md
  - ../overview/motor-drive-firmware-bus-protocols.md
  - ../queries/contact-wrench-closed-loop.md
original:
  - ../../sources/papers/modern_robotics_ch8_actuators.md
  - ../../sources/sites/simplefoc_documentation.md
  - ../../sources/papers/berkeley_humanoid_reading_arxiv_2407_21781_ohw1.md
  - ../../sources/papers/bam_extended_friction_reading_arxiv_2410_08650_reading_actuator_loop.md
sources:
  - ../../sources/papers/modern_robotics_ch8_actuators.md
  - ../../sources/sites/simplefoc_documentation.md
  - ../../sources/papers/berkeley_humanoid_reading_arxiv_2407_21781_ohw1.md
  - ../../sources/papers/bam_extended_friction_reading_arxiv_2410_08650_reading_actuator_loop.md
  - ../../sources/blogs/wechat_zane_hub_humanoid_joint_drive_control_framework_2026-11-05.md
  - ../../sources/papers/humanoid_pnb_proprioceptive-actuator-design-in-the-mit-cheeta.md
summary: "沿电流、输出力矩和阻抗三层说明什么能直接测量，什么依赖传动模型，以及怎样区分更新频率和闭环带宽。"
---

# 人形关节驱控三层框架（FOC → 力矩环 → 阻抗层）

## 一句话定义

关节阻抗控制把位置和速度误差换成期望力矩，再由传动模型和电流控制器把它落实到电机，输出端是否实现了这个力矩还要单独验证。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FOC | Field-Oriented Control | 磁场定向控制：Clarke / Park 变换到 dq 系，解耦转矩与磁场电流 |
| PMSM | Permanent Magnet Synchronous Motor | 永磁同步电机 |
| MTPA | Maximum Torque Per Ampere | 最大转矩电流比（内置式电机） |
| QDD | Quasi-Direct Drive | 准直驱：低减速比、可反驱 |
| SEA | Series Elastic Actuator | 串联弹性执行器 |
| TSA | Torque-Sensor-based Actuator | 带力矩传感器的刚性执行器（文章用语） |
| WBC | Whole-Body Control | 全身控制 |
| DC | Distributed Clocks | EtherCAT 分布式时钟 |

## 为什么重要

电流能跟上指令，关节仍可能因齿隙、摩擦和柔性而偏离目标。要定位误差，需要分开看相电流、输出力矩与关节运动，并记录各自的测量位置。

## 核心原理

### 三层结构

```mermaid
flowchart TB
  POL["上层给定位置、速度与前馈力矩"] --> IMP["阻抗律计算目标力矩"]
  IMP --> TRQ["按减速比与力矩常数换算电流指令"]
  TRQ --> CUR["FOC 电流调节与调制"]
  CUR --> PLANT["电机与传动机构"]
  PLANT -->|相电流与电角度| CUR
  PLANT -->|关节位置与速度| IMP
  PLANT -. 有输出力矩反馈时校正 .-> TRQ
```

### FOC 与力矩环

- 表贴式永磁电机在 $i_d=0$、未饱和的近似下，电磁转矩 $\tau_e\approx K_t i_q$。需先核对驱动器与数据手册采用的峰值、有效值和坐标变换约定。
- 令 $G$ 为电机转速与关节转速之比。忽略加速度时，关节侧可用 $\hat\tau_{out}=G K_t i_q-\tau_{loss}$ 估算，损耗力矩按运动方向取符号。只闭合电流环时，输出端力矩仍然依赖模型。
- BAM 台架实验区分电机驱动负载与负载反拖电机，低速换向时尤其要检查摩擦模型。见[力矩源抽象缺口](./torque-source-abstraction-gap.md)与[关节摩擦模型](./joint-friction-models.md)。

### 阻抗层

给定期望角度、角速度与前馈力矩，常用关节控制律为 $\tau_{cmd}=K_p(\theta_d-\theta)+K_d(\dot\theta_d-\dot\theta)+\tau_{ff}$。输出饱和或传动变形时，实际刚度会偏离设定值。参见[阻抗控制](./impedance-control.md)与[全身控制](./whole-body-control.md)。

### 三种输出力矩信息

| 路径 | 直接读数 | 主要误差 |
|---|---|---|
| 电流估计 | 交轴电流 | 力矩常数、摩擦、加速时的转子惯性 |
| 双编码器 | 将电机角折算到关节侧后与输出角作差 | 需辨识扭转刚度、零点与齿隙，见[编码器选型](./joint-encoder-selection.md) |
| 输出端传感器 | 标定后的应变信号 | 零漂、温漂和安装预紧，见[力矩传感器选型](./joint-torque-sensor-selection.md) |

## 工程实践

1. 先核对参考轴。Berkeley Humanoid 的四类执行器都用 9∶1 行星减速器，峰值转矩却从 9.7 到 81.1 N·m。减速比本身无法确定可用转矩。
2. 再核对时钟。该平台报告策略 50 Hz、状态估计 1 kHz、PD 控制 25 kHz。这些是不同任务的执行频率。测量闭环带宽需要给出输入、输出、负载与频率响应，仅看 PWM 频率或总线周期无法推出。
3. 对比同一目标下正反向、不同负载时的电流和关节输出。换向残差优先检查[摩擦补偿](./friction-compensation.md)，随频率放大的偏差再查传动柔性和延迟，长时输出另查[额定电流与过载](./joint-motor-rated-current-overload.md)。

## 局限

Berkeley 平台的结果只覆盖该配置。文章转述的 MIT Cheetah 电流环 400 Hz 带宽，现有书目记录无法证明，故不作为选型指标。

## 关联页面

- [电机基础](./electric-motor-fundamentals.md)
- [阻抗控制](./impedance-control.md)
- [关节摩擦模型](./joint-friction-models.md)
- [摩擦补偿](./friction-compensation.md)
- [编码器选型](./joint-encoder-selection.md)
- [力矩传感器选型](./joint-torque-sensor-selection.md)
- [额定电流与过载](./joint-motor-rated-current-overload.md)
- [空载速度环 vs 力矩环](./joint-module-no-load-velocity-vs-torque-loop.md)
- [关节方案选型](./robot-joint-scheme-selection.md)
- [力矩源抽象缺口](./torque-source-abstraction-gap.md)
- [Whole-Body Control](./whole-body-control.md)
- [Query：执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md)
- [电机驱动固件与总线协议](../overview/motor-drive-firmware-bus-protocols.md)
- [Query：接触力旋量闭环知识链](../queries/contact-wrench-closed-loop.md)

## 推荐继续阅读

从[电机基础](./electric-motor-fundamentals.md)核对参考轴，再用[执行器驱动链选型](../queries/actuator-drive-chain-selection-loop.md)检查估算误差。

## 参考来源

物理模型、信号与平台数据依据[《Modern Robotics》§8.9、§11.8](../../sources/papers/modern_robotics_ch8_actuators.md) · [SimpleFOC 磁场定向与电流采样](../../sources/sites/simplefoc_documentation.md) · [Berkeley Humanoid §3–4、附录 D](../../sources/papers/berkeley_humanoid_reading_arxiv_2407_21781_ohw1.md) · [BAM 摩擦建模与台架辨识](../../sources/papers/bam_extended_friction_reading_arxiv_2410_08650_reading_actuator_loop.md)

- [Zane Hub 第 383 篇（微信归档）](../../sources/blogs/wechat_zane_hub_humanoid_joint_drive_control_framework_2026-11-05.md)
- [MIT Cheetah 书目线索，未作为带宽数据依据](../../sources/papers/humanoid_pnb_proprioceptive-actuator-design-in-the-mit-cheeta.md)
