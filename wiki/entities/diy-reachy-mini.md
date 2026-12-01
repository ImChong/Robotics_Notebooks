---
type: entity
project_id: diy-reachy-mini
status: complete
updated: 2026-12-01
tags: [hardware, desktop-robot, open-source, 3d-printing, rp2040]
code: https://github.com/vjg28/diy-reachy-mini
original:
  - ../../sources/repos/diy-reachy-mini.md
sources:
  - ../../sources/repos/diy-reachy-mini.md
related:
  - ../methods/visual-servoing.md
  - ../methods/robot-control-architecture.md
  - ./reachy-mini.md
summary: "DIY Reachy Mini 是 vjg28 基于 Pollen Reachy Mini 外壳重新设计的小型桌面机器人，以常见舵机、RP2040、3D 打印件和 USB 外接电脑替代原版专用电子硬件。"
---

# DIY Reachy Mini：通用零件桌面机器人复刻 / A Generic-Parts Desktop Robot Build

## 一句话定义

DIY Reachy Mini 是 vjg28 基于 Pollen Reachy Mini 外壳重新设计的小型桌面机器人，以常见舵机、RP2040、3D 打印件和 USB 外接电脑替代原版专用电子硬件。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的含义 |
|---|---|---|
| BOM | Bill of Materials | 作者给出的采购清单 |
| FDM | Fused Deposition Modeling | 用于外壳和机械件的熔融沉积打印 |
| PCB | Printed Circuit Board | 该方案不需订制专用板，但仍有接线与焊接 |
| PWM | Pulse-Width Modulation | 固件驱动普通舵机的脉冲信号 |

## 为什么重要

它把机械、接线、标定和交互软件放在一个可查看的制作项目里，适合对照原版方案研究低成本设计取舍，而不是当成官方套件的无差别替代。

## 核心机制

- 六个舵机通过连杆抬转头部，另有一个底座旋转舵机和两个天线舵机。主电脑通过 USB 连接相机、音频设备和 RP2040，舵机另由 5 V 电源供电。
- 主机软件处理人脸跟踪、表情与音频；几何参数可按实际连杆长度和零位重标定。作者同时保留 CAD、打印、接线和装配文档。

```mermaid
flowchart LR
  D["通用零件与 3D 打印"] --> M["连杆、底座、天线"]
  C["摄像头与音频"] --> H["笔记本应用"]
  H --> R["USB 串口到 RP2040"]
  R --> M
  P["独立 5 V 供电"] --> M
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant V as vision.track
  participant C as 相机与人脸检测器
  participant L as LookController
  participant M as Reachy 主机控制
  participant R as RP2040 固件
  loop 摄像头逐帧
    V->>C: 读取并检测人脸
    C-->>V: 候选框或无目标
    V->>L: 最大人脸的位置或失踪状态
    L-->>V: 有限幅的头部和底座目标
    V->>M: 更新运动目标
    M->>R: 后台发送平滑后的舵机脉冲指令
  end
  V->>M: 退出时回到基准位姿
```

入口、平滑和串口见[固定源码归档](../../sources/repos/diy-reachy-mini.md)。这是静态核查，不是实机运行记录。

## 演示与结果

作者演示人脸跟踪、表情动作和休眠唤醒，按其采购环境估算约 **₹8,800**；不是通用采购价格或实测精度报告。部分手工修整尚未同步 STL，AI 模式仍在开发。硬件 CC BY-NC-SA 4.0，软件 Apache-2.0，应分别处理。

## 与相关工作对比

[Pollen Reachy Mini](./reachy-mini.md) 是官方平台；本项目单独维护 BOM、连杆和电控，不承诺官方套件、配件或 API 的兼容性。

## 工程实践

首次调试先量连杆、校准零位并检查干涉，再放开动作范围。可对照[视觉伺服](../methods/visual-servoing.md)理解从图像误差到跟踪目标的反馈，并从[机器人控制架构](../methods/robot-control-architecture.md)区分主机行为与固件执行。

## 局限与风险

未经实测不得把演示或模拟结果当成装配公差和耐久数据。

## 关联页面

- [官方 Reachy Mini](./reachy-mini.md) · [机器人控制架构](../methods/robot-control-architecture.md)

## 推荐继续阅读

- [官方 Reachy Mini](./reachy-mini.md) · [作者制作和源码归档](../../sources/repos/diy-reachy-mini.md)

## 参考来源

- [来源归档 1](../../sources/repos/diy-reachy-mini.md)
