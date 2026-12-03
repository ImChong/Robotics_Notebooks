---
type: entity
status: complete
updated: 2026-12-03
project_id: krc-leg
project: https://github.com/KoshiroRobot/KRC-Leg
tags: [hardware, quadruped, linkage, cad]
summary: "Koshiro 制作视频同款四足单腿：KRC 摆线执行器经连杆驱动膝关节，腿部 STEP 与关节主机工具分仓发布。"
original:
  - ../../sources/repos/koshiro_krc_leg.md
sources:
  - ../../sources/repos/koshiro_krc_leg.md
  - ../../sources/repos/koshiro_krc_actuator.md
related:
  - ./krc-actuator.md
  - ./koshiro-ball-screw-leg-module.md
  - ../methods/parametric-cad-workflow.md
  - ../methods/joint-actuator-parameter-identification.md
  - ../tasks/locomotion.md
---

# KRC Leg：摆线执行器驱动的连杆膝四足单腿 | KRC Leg: Linkage-Driven Quadruped Leg

## 一句话定义

KRC Leg 是作者制作视频中的四足单腿：KRC 旋转执行器驱动膝连杆，膝角并不等于电机角常数倍；几何在腿仓，板端和主机工具在配套执行器仓。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CAD | Computer-Aided Design | 装配设计的几何数据 |
| STEP | Standard for the Exchange of Product Data | 发布的中性 CAD 格式 |
| FOC | Field-Oriented Control | 执行器板端的磁场定向控制 |
| CAN | Controller Area Network | 主机下发关节命令与读取反馈的通信接口 |

## 为什么重要

执行器台架数据只覆盖关节模组。加上连杆后，膝角可达范围、速度映射和输出力矩都随构型变化。把 [参数化 CAD 工作流](../methods/parametric-cad-workflow.md) 与 [关节参数辨识](../methods/joint-actuator-parameter-identification.md) 分开做，才不会借用裸电机或减速器的数值当成腿端规格。

## 核心机制与流程

```mermaid
flowchart LR
    A["膝关节目标角"] --> B["标定坐标与连杆逆解"]
    B --> C["电机坐标的目标"]
    C --> D["KRC 执行器与摆线减速"]
    D --> E["膝连杆与腿部运动"]
    D --> F["电机反馈"]
    F --> G["正解映射到估算膝角"]
```

控制路径的机械映射包括执行器内部减速比和外部连杆，不能只保留前者。作者实现允许对逆解分支按邻近位置作选择，避免将两个不同装配构型视作同一运动轨迹。

## 源码运行时序图

以下是配套 KRC-Actuator 的 Raspberry Pi 主机路径，不是本腿仓自带的步态程序。

```mermaid
sequenceDiagram
    participant G as host/krcgui.py
    participant L as host/krcleg.py
    participant B as host/krcbus.py
    participant D as KRC Actuator
    G->>L: 标定并将膝输出目标换算到电机坐标
    L-->>G: 返回可达的电机目标或无解
    G->>G: 检查状态并形成关节指令
    G->>B: 对有效轴打包发送
    B->>D: 通过 SocketCAN 发送关节目标
    D-->>B: 返回执行器反馈
    B-->>G: 更新轴状态
    G->>L: 根据电机反馈估算膝角
```

## 工程实践

- 固定提交的 STEP 已通过解包校验。用 CAD 先核对安装方向、孔位和连杆干涉，再在离线模型检查可达性和分支连续性。
- 本次对 130 个网格角做了正逆解回环，使用同一数学模型和邻近分支；这只能验算软件，不代表硬件重复定位、承重或安全工作范围。
- 需要做 [足式运动](../tasks/locomotion.md) 时，应另行核对多关节时序、连续负载温升、触地冲击和整机姿态。现有 STEP 和主机工具不能替代整机验收。

## 局限与风险

腿仓只有 STEP 和许可证。配套仓有位置控制、标定、反馈等工具；未核实开放完整四足步态控制、整机装配手册或量化负载与寿命结果。未上电，未刷写硬件。

## 结论

这套一手资料可以对照连杆、执行器与控制映射，适合单腿结构研究；不是整机复刻交付包。

## 关联页面

- [KRC Actuator](krc-actuator.md)
- [另一套滚珠丝杠单腿](koshiro-ball-screw-leg-module.md)
- [参数化 CAD 工作流](../methods/parametric-cad-workflow.md)
- [关节参数辨识](../methods/joint-actuator-parameter-identification.md)

## 参考来源

- [KRC Leg 官方资料归档](../../sources/repos/koshiro_krc_leg.md)
- [执行器官方资料归档](../../sources/repos/koshiro_krc_actuator.md)

## 推荐继续阅读

- [作者制作视频](https://www.youtube.com/watch?v=pmf5TI5mPWA)
