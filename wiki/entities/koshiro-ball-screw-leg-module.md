---
type: entity
status: complete
updated: 2026-12-10
project_id: koshiro-ball-screw-leg-module
project: https://github.com/KoshiroRobot/Leg-module
tags: [hardware, quadruped, ball-screw, cad]
summary: "Koshiro 公开的滚珠丝杠四足单腿装配 STEP，区别于用摆线旋转执行器驱动膝连杆的 KRC Leg。"
original: ../../sources/repos/koshiro_ball_screw_leg_module.md
sources:
  - ../../sources/repos/koshiro_ball_screw_leg_module.md
related:
  - ./krc-leg.md
  - ../methods/parametric-cad-workflow.md
  - ../methods/joint-actuator-parameter-identification.md
  - ../tasks/locomotion.md
---

# Koshiro 滚珠丝杠四足单腿 | Koshiro Ball-Screw Quadruped Leg Module

## 一句话定义

Leg-module 是作者公开的滚珠丝杠四足单腿 CAD；它提供另一条关节传动方案，而不是 KRC Leg 的备用下载。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CAD | Computer-Aided Design | 在软件里查阅装配几何 |
| STEP | Standard for the Exchange of Product Data | 跨 CAD 交换的几何文件格式 |
| BOM | Bill of Materials | 零部件采购与规格清单；该仓未提供 |

## 为什么重要

同一个四足项目的单腿可以采用不同的传动架构。丝杠方案先产生直线行程，再由腿部几何改变构型；不能套用 KRC Leg 的膝角映射、行程限位或驱动软件。

## 核心机制与流程

```mermaid
flowchart LR
    A["旋转输入"] --> B["滚珠丝杠转换为直线行程"]
    B --> C["直线支撑与腿部装配"]
    C --> D["连动后的腿部构型"]
```

官方仓库说明使用滚珠丝杠。发布的 STEP 中可辨识丝杠、直线轴承与直线执行器的装配名称；运动方向和机构约束应在实际装配模型中复核。

## 工程实践

- 用 [参数化 CAD 工作流](../methods/parametric-cad-workflow.md) 标注参考坐标、丝杠行程和端点构型，检查装配干涉；公开 STEP 不承诺带原生约束、参数历史或公差标注。
- 对驱动能力做判断时，用 [关节参数辨识](../methods/joint-actuator-parameter-identification.md) 分开测摩擦与惯性，并测丝杠轴向负载和工作循环；这些数据不能从几何推定。
- **源码运行时序图不适用：** 固定提交只有 CAD 与许可证，没有可运行的公式、驱动、固件或控制程序。ZIP 完整性通过不等于做过负载验证。

## 局限与风险

未公开零件规格清单、整机图纸、软件标定或可重复的负载试验。该设计不能被当作后来视频中 KRC Leg 的驱动配置，也不能直接用 STEP 作为可运行的仿真模型。

## 源码运行时序图

**不适用**：经核查 `KoshiroRobot/Leg-module` 仓库（共 2 个文件），仓内仅包含机械结构 CAD/说明资产，无嵌入式固件、驱动或仿真可执行程序代码。

## 结论

适合作为旋转输入经滚珠丝杠变为直线行程的机械对照，不是带驱动、参数和步态的整机项目。

## 关联页面

- [KRC Leg：连杆膝方案](krc-leg.md)
- [参数化 CAD 工作流](../methods/parametric-cad-workflow.md)
- [关节参数辨识](../methods/joint-actuator-parameter-identification.md)

## 参考来源

- [Leg-module 官方 CAD 归档](../../sources/repos/koshiro_ball_screw_leg_module.md)

## 推荐继续阅读

- [作者仓库原始文件](https://github.com/KoshiroRobot/Leg-module)
