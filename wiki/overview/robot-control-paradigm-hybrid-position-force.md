---
type: overview
tags:
  - control
  - force-control
  - impedance
  - admittance
  - contact-rich
  - manipulation
status: complete
updated: 2026-12-12
summary: "力控体系解决纯位置控制在接触时的冲击问题，涵盖阻抗、导纳、力位混合与直接力反馈。"
related:
  - ../comparisons/robot-control-eight-paradigms-taxonomy.md
  - ../concepts/impedance-control.md
  - ../methods/admittance-control.md
  - ../concepts/hybrid-force-position-control.md
  - ../methods/direct-force-feedback-control.md
  - ../overview/hub-contact-force-control.md
sources:
  - ../../sources/blogs/inbound-next200-067-robot-control-paradigm-hybrid-position-force.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
original: ../../sources/blogs/inbound-next200-067-robot-control-paradigm-hybrid-position-force.md
---


# 位置/力混合控制（体系⑤）

接触作业专用：在任务空间分解位置与力约束，实现打磨、装配、人机协作的柔顺交互。

## 一句话定义

接触作业专用：在任务空间分解位置与力约束，实现打磨、装配、人机协作的柔顺交互。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Wrench | Force/Torque Wrench | 六维力/力矩螺旋 |
| F/T | Force/Torque Sensor | 末端六维力传感 |
| Compliance | Active Compliance | 主动柔顺退让 |

## 为什么重要

插拔、恒力打磨、协作推送等任务必须在 **力维度** 上可控，否则毫米级误差即可产生破坏级接触力。

## 核心原理

阻抗调节末端等效刚度阻尼；导纳以力为输入修正位置；力位混合在约束/自由方向分别闭环位置与力；直接力反馈跟踪目标接触力。

```mermaid
flowchart TD
    Task["接触作业任务 (装配 / 打磨 / 协作)"] --> Sensor["末端六维力传感与滤波 (F/T Wrench)"]
    Task --> Imp["阻抗控制 (调节末端等效刚度阻尼)"]
    Sensor --> Adm["导纳控制 (以力为输入修正位置)"]
    Task --> Hyb["力位混合控制 (约束方向力控 / 自由方向位控)"]
    Sensor --> Hyb
    Sensor --> Direct["直接力反馈 (闭环跟踪目标接触力)"]
    Imp --> Out["柔顺力矩或位置指令输出"]
    Adm --> Out
    Hyb --> Out
    Direct --> Out
```

## 代表性算法

| 算法 | 节点 |
|------|------|
| 阻抗 | [impedance-control.md](../concepts/impedance-control.md) |
| 导纳 | [admittance-control.md](../methods/admittance-control.md) |
| 力位混合 | [hybrid-force-position-control.md](../concepts/hybrid-force-position-control.md) |
| 直接力反馈 | [direct-force-feedback-control.md](../methods/direct-force-feedback-control.md) |

## 工程实践

配置六维力传感器与滤波；按任务选阻抗刚度；装配任务在约束方向力控、自由方向位控。

## 局限与风险

力传感噪声与延迟限制带宽；高刚度环境仍需准确环境模型或柔顺策略。

## 一手资料复核

混合控制示例是环境约束方向做力闭环、可运动方向跟踪位置；导纳另以测得外力映射成运动参考，不能与选择受约束子空间的混合方法视为同一件事。

接触方向可能因姿态或环境切换，固定正交分轴只是示例，不代表任意曲面下稳定或已通过实机验证。

## 关联页面

- [Impedance Control](../concepts/impedance-control.md)
- [Topic: Contact Force Control](../overview/hub-contact-force-control.md)

## 参考来源


- [固定一手资料与原文核对](../../sources/blogs/inbound-next200-067-robot-control-paradigm-hybrid-position-force.md)
- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>
