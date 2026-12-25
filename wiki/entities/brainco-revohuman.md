---
type: entity
project_id: brainco-revohuman-capture-system
project: https://braincotech.github.io/brainco-revohuman-sdk/revohuman/
code: https://github.com/BrainCoTech/brainco-revohuman-sdk
tags: [hardware, brainco, tactile-sensing, teleoperation, robot-data]
status: complete
updated: 2026-12-25
summary: "RevoHuman P1/PTV1/PTVE1 可穿戴关节、触觉、腕/头相机采集设备；Python/C SDK 公开接口，核心二进制发布。"
original:
  - ../../sources/sites/brainco-revohuman-product.md
  - ../../sources/repos/brainco-revohuman-sdk.md
sources:
  - ../../sources/sites/brainco-revohuman-product.md
  - ../../sources/repos/brainco-revohuman-sdk.md
  - ../../sources/sites/brainco-comar-techreport.md
related:
  - ./paper-comar.md
  - ../methods/robot-sensor-integration.md
  - ../methods/robotic-manipulation-systems.md
---

# RevoHuman：强脑科技多模态灵巧操作采集系统

[产品页](https://braincotech.github.io/brainco-revohuman-sdk/revohuman/) · [官方 SDK](https://github.com/BrainCoTech/brainco-revohuman-sdk) · [CoMaR 技术报告](https://braincotech.github.io/brainco-revohuman-sdk/techreport/#report)

## 一句话定义

在人手外侧使用带直接角度编码器的外骨骼，把全指触觉感测与腕、头部视觉及 6DoF 跟踪同步记录；按采集需求选不同配置。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| DoF | Degrees of Freedom | 此处为关节测量维度与跟踪位姿 |
| SDK | Software Development Kit | 采集开发接口 |
| FK | Forward Kinematics | 从角度恢复外骨骼连杆 |
| FOV | Field of View | 相机视场角 |
| IPC | Industrial Personal Computer | 腰包采集计算机 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 强脑科技（BrainCo） |
| 产品 | P1 / PTV1 / PTVE1 |
| 开发 | Python 0.1.4，C 0.2.0 |
| 支持 | SDK 公开文档明确 P1/PTV1；PTVE1 可整机记录但未见头部完整开源流水线 |

## 为什么重要

设备按关节、触觉、视觉与头部定位模块组合，能把触觉点固定在名义运动学链上。对机器人学习而言，关键是采样时间、标定与记录语义，而非把传感手套直接当作可驱动机械手的控制器。

## 核心结构与流程总览

| 规格 | P1 | PTV1 | PTVE1 |
|---|---|---|---|
| 角度 | 每手21，200 Hz，±0.5° 额定 | 同 | 同 |
| 腕 | 每手 6DoF | 同 | 同 |
| 触觉 | 无 | 每手 241、约215 Hz、标称 0–20 N、0.01 N 分辨率 | 同 |
| 腕相机 | 无 | 每手 VGA RGB 30 fps，rolling shutter，D/H/V 172/136/108° | 同 |
| 头部 | 无 | 无 | 双目每眼 1920×1200、30 fps、global shutter、H/V 190/120°、6DoF |
| 单手套重量 | 160.85 g | 288.10 g | 288.10 g；另头部350 g、IPC500 g |
| 记录出口 | USB、SDK | USB、SDK | 腰包 IPC 本地记录 MCAP，直接导出或云上传 |

三款外形一致（178.3×145.8×117 mm）。PTVE1 头部标称 5500 mAh，腰包电源可换，双手 5 V 有线。跟踪依赖基站环境及外参标定。不同型号的采样流不混写：报告为三追踪器 125 Hz，P1 SDK 手册腕追踪约 250 Hz。

```mermaid
flowchart LR
    Enc["P1 关节编码器和腕跟踪"] --> Capture["采样时刻和零位管理"]
    Touch["PTV1 增加触觉与腕相机"] --> Capture
    Head["PTVE1 增加头部与采集机"] --> Capture
    Capture --> Export["本地多模态记录"]
    Export --> Offline["离线 MCAP 回读和质检"]
    Capture --> Bridge["SDK 或 ROS2 实时接入"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant E as examples/kit_quickstart.py
    participant K as open_kit
    participant S as Synchronizer
    participant R as Recorder
    E->>K: open_kit product
    K-->>E: kit plus calibrated tracker
    E->>K: geometry check
    E->>S: subscribe then recv
    S-->>E: PairedFrame
    E->>R: kit.recorder then start
    E->>R: handle.stop then close
    R-->>E: frame and channel counts
```

固定源码 [7a96af22 examples](https://github.com/BrainCoTech/brainco-revohuman-sdk/tree/7a96af22f2aac3e4a15ebcb65eb73c93c137eae3/examples)。另一示例 pair_and_record 通过 GloveManager 左右独立接入、BimanualSynchronizer(mode="interpolate")、TopicRecorder 订阅原始及配对流；通过 recording.open 回放。核心模块编译分发；以上是示例真实调用，不声称已运行设备。

## 工程实践

- Python v0.1.4，Ubuntu 22.04 CPython3.10 x86_64/aarch64，ROS2 Humble 可选；C SDK 0.2.0，C99 header、glibc ≥2.34，发布动态/静态库。公开 GitHub Apache-2.0 覆盖仓库内容，不能推断核心二进制、第三方依赖或数据均同许可。
- 唯一程序打开手套和 tracker；依据固件 handedness/SN 识别左右，不硬编码 USB 端口。
- SDK `joints_deg` 21 角度，tracker 位置米、四元数 wxyz；FK 输入弧度并产生 21 个 LinkPose。不把这些当作机器人手关节角或力矩。
- 每帧 `sample_wall_ns` 与 `recv_wall_ns` 分开；对齐使用采样时刻而不是 MCAP log_time；独立触觉时刻可能比同帧编码器晚 3–9 ms 且变化；左右硬同步失效时默认按采样时间 1 ms 容差配对，超窗丢弃。遮挡 tracker pose=None，generation 标记重连。
- 开发验证先采用只读录制回放或 P1 内置 demo，不连接待控机械手。当前未运行硬件或可视化。报告的跨手策略问题另看 CoMaR。

## 局限与风险

单关节静态标定结果不代表全手动态精度。触觉是未逐点标定的名义法向响应，没有剪切、掌部、关节力矩。SDK 文档称失去直视后恢复的原始 tracker 位姿曾跳 2–3.5 cm、约30°；latest/delta 的平滑并不应用于 MCAP/ROS 原始值。基站水平移动/绕竖轴转动未必被检测，移动后需重标定。P1/PTV1 开发接口不证明 PTVE1 头部采集源码或完整 CoMaR 策略已开放。

## 关联页面

- [CoMaR 接触图表征](paper-comar.md)
- [传感器接口与集成](../methods/robot-sensor-integration.md)
- [操作系统与末端执行器](../methods/robotic-manipulation-systems.md)
- [接触操作纵深路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [产品页核读归档](../../sources/sites/brainco-revohuman-product.md)
- [官方 SDK 核读归档](../../sources/repos/brainco-revohuman-sdk.md)
- [技术报告归档](../../sources/sites/brainco-comar-techreport.md)

## 推荐继续阅读

- [Python SDK Reference Manual](https://github.com/BrainCoTech/brainco-revohuman-sdk/blob/7a96af22f2aac3e4a15ebcb65eb73c93c137eae3/docs/reference-manual.md)
- [数据录制](https://github.com/BrainCoTech/brainco-revohuman-sdk/blob/7a96af22f2aac3e4a15ebcb65eb73c93c137eae3/docs/04-recording.md)
