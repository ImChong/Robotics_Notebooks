---
type: concept
tags: [humanoid, open-source, reproduction, sim2real, deployment, engineering-checklist, wechat]
status: complete
updated: 2026-12-22
related:
  - ../entities/open-source-humanoid-hardware.md
  - ../entities/humanoid-robot.md
  - ./sim2real.md
  - ./physics-fidelity-sim2real-gap.md
  - ./domain-randomization.md
  - ./hand-eye-calibration.md
  - ./robot-onboard-communication-architecture.md
  - ./robot-power-distribution-architecture.md
  - ./humanoid-mass-production-engineering.md
  - ../queries/sim2real-gap-reduction.md
  - ../queries/sim2real-checklist.md
  - ../queries/humanoid-hardware-selection.md
  - ../queries/humanoid-battery-thermal-management.md
  - ../overview/motor-drive-firmware-bus-protocols.md
original:
  - ../../sources/papers/berkeley_humanoid_reading_arxiv_2407_21781_ohw1.md
  - ../../sources/sites/docs_ros2_concepts_reading_humble.md
  - ../../sources/repos/unitree_ros2.md
sources:
  - ../../sources/papers/berkeley_humanoid_reading_arxiv_2407_21781_ohw1.md
  - ../../sources/sites/docs_ros2_concepts_reading_humble.md
  - ../../sources/repos/unitree_ros2.md
  - ../../sources/blogs/wechat_zhishengyuxing_open_source_humanoid_reproduction_gate_2026-11-02.md
summary: "用硬件配置、通信记录、标定文件和版本清单判断开源人形平台能复现到哪一步，区分论文实验与本地验证。"
---

# 开源人形机器人复现门槛与门禁清单

## 一句话定义

复现开源人形机器人要分别证明程序能构建、传感器读数可信、控制周期满足目标，以及实际平台与论文实验条件可比。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| EtherCAT | Ethernet for Control Automation Technology | 工业实时以太网总线，需配主站 / 从站 / 同步帧 |
| CAN-FD | Controller Area Network Flexible Data-rate | 传输数据帧的总线协议 |
| RTOS | Real-Time Operating System | 实时操作系统 |
| URDF | Unified Robot Description Format | 机器人描述格式 |
| DDS | Data Distribution Service | ROS 2 使用的通信中间件 |
| IMU | Inertial Measurement Unit | 惯性测量单元 |
| AX=XB | Hand-eye calibration equation | 手眼标定方程（求相机相对末端变换） |

## 为什么重要

Berkeley Humanoid 论文记录了无臂配置下的行走与跳跃。即使复用了相同软件，装上手臂也会改变质量分布和惯量。先列出硬件差异，才能判断哪些结果可以对照。

## 核心机制

| 差异来源 | 需要留存的证据 | 如何发现不一致 |
|---|---|---|
| 刚体模型 | 实机版本、连杆质量、质心、关节范围 | 比对 URDF 与实装零件，检查转子惯量的折算 |
| 执行器 | 减速比、摩擦与限幅配置 | 对照同一轨迹的指令与反馈，分开看换向和饱和区 |
| 传感器 | 零位、符号、单位、IMU 安装方向 | 对照已知姿态和时间戳，检查静态偏差与漂移 |
| 通信 | 消息定义、接收时间、丢帧及周期分布 | 分开记录发布时间、传输延迟和程序调度抖动 |

Berkeley 团队用 CAD 和单执行器摩擦实验限定随机化范围，附录 D 还列出观测噪声。选择[域随机化](./domain-randomization.md)参数时，先核对测量值和误差来源，再决定哪些量值得扰动。

## 工程实践

1. **锁定构建条件。** 记录仓库提交、ROS 发行版、DDS 实现与消息包版本，保留从干净环境构建的日志。
2. **先读状态。** 以 Unitree ROS 2 的 `read_low_state.cpp`、`read_low_state_hg.cpp` 为例，先匹配机型和消息类型。发现发布者却收不到消息时，查发布与订阅的服务质量（QoS）是否兼容。
3. **核对标定。** 检查零位文件、关节顺序、方向与时间戳。涉及末端相机时，保留[手眼标定](./hand-eye-calibration.md)原始姿态和独立验证残差。
4. **复现实验。** 固定任务、地形和命令分布，分开报告仿真与实测跟踪误差。只完成状态读取时，记录到这一步。

## 工时量级（作者经验示意，未核实）

| 卡点 | 典型工时 | 主要投入 |
|------|----------|----------|
| 驱动与实时 | 3–8 人日 | 实时内核、总线配置 |
| 标定文件 | 2–5 人日 | 标定工具、联调人力 |
| 环境依赖 | 1–3 人日 | 容器、版本锁定 |

上表仅保留早期文章归档中的估计。归档的结论示例与表格对调了驱动与标定工时，不能用于推算具体项目的工期。

## 复现门禁清单

```mermaid
flowchart LR
  V["确定平台与代码版本"] --> D["核对驱动与通信周期"]
  D --> C["复核标定文件与残差"]
  C --> R["按锁定依赖重建并回放"]
  R --> B["记录许可范围与尚未验证的条件"]
```

## 局限

通信示例和运动实验来自两个独立平台，各自只支撑相应的检查项。这里没有完成真机联调。仓库能构建也无法证明硬件设计、模型和数据拥有相同的使用许可，需分别核查。

## 推荐继续阅读

先用[人形硬件对比](../entities/open-source-humanoid-hardware.md)确认配置，再按[迁移检查清单](../queries/sim2real-checklist.md)记录对照结果。

## 关联页面

- [开源人形硬件对比](../entities/open-source-humanoid-hardware.md)
- [Sim2Real](./sim2real.md)
- [Sim2Real 缺口缩小](../queries/sim2real-gap-reduction.md)
- [Sim2Real 检查清单](../queries/sim2real-checklist.md)
- [人形硬件选型](../queries/humanoid-hardware-selection.md)
- [电机驱动与总线协议概览](../overview/motor-drive-firmware-bus-protocols.md)
- [人形量产工程能力](./humanoid-mass-production-engineering.md)

## 参考来源

复现检查依据[Berkeley Humanoid §3–4、附录 D](../../sources/papers/berkeley_humanoid_reading_arxiv_2407_21781_ohw1.md) · [ROS 2 Humble 发现及 QoS](../../sources/sites/docs_ros2_concepts_reading_humble.md) · [Unitree ROS 2 状态读取示例](../../sources/repos/unitree_ros2.md)

- [wechat_zhishengyuxing_open_source_humanoid_reproduction_gate_2026-11-02.md](../../sources/blogs/wechat_zhishengyuxing_open_source_humanoid_reproduction_gate_2026-11-02.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/94TLMeN9fgAIt68jQ6dgMA)
