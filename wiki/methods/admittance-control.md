---
type: method
tags:
  - control
  - force-control
  - admittance
  - compliance
  - collaborative-robot
status: complete
updated: 2026-12-29
summary: "力输入、运动输出的柔顺控制，适合协作臂与人机交互。"
related:
  - ../concepts/impedance-control.md
  - ../overview/robot-control-paradigm-hybrid-position-force.md
  - ./direct-force-feedback-control.md
sources:
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
  - ../../sources/papers/alk_retarget_arxiv_2612_41192.md
original:
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
---


# Admittance Control（导纳控制）

导纳控制：以测得的外力为输入，输出位置/速度修正，实现力→运动的柔顺响应，与阻抗控制对偶。

## 一句话定义

> 导纳控制：以测得的外力为输入，输出位置/速度修正，实现力→运动的柔顺响应，与阻抗控制对偶。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Admittance | Admittance Control | 导纳控制 |
| F/T | Force/Torque Sensor | 外力测量 |
| Impedance | Impedance Control | 位置→力对偶关系 |

## 为什么重要

大负载臂、外环力控时常用 **导纳外环 + 位置内环** 结构。

## 核心原理

$M_d \ddot{x}_c + B_d \dot{x}_c + K_d x_c = f_{ext}$；解出修正轨迹 $x_c$ 送位置控制器。

```mermaid
flowchart LR
  F["F/T 传感器外力 f_ext (低通滤波)"] --> A["导纳外环动力学方程<br/>M_d ddx_c + B_d dx_c + K_d x_c = f_ext"]
  R["期望位置 x_d"] --> SUM["叠加修正量 x_d + x_c"]
  A -->|"运动修正 x_c"| SUM
  SUM --> P["高带宽位置内环控制器"]
  P --> ENV["机器人与接触环境"]
  ENV --> F
```

## 工程实践

低通滤波力信号；调 $M_d,B_d,K_d$ 模拟弹簧阻尼；内环高带宽位置跟踪。

[ALK Retarget](../entities/paper-alk-keypoint-retargeting.md) 在 UR3 接触操作中将参考轨迹的跟踪速度与腕部力信号驱动的质量—阻尼导纳响应叠加，得到末端速度目标。论文的仿真环节使用操作空间控制，导纳对任务表现的影响应据真机消融来判断。

## 主要技术路线

### 1. 力输入外环 + 位置内环

文内代表实现路径；详见 [关联概念/形式化](../concepts/impedance-control.md)。

### 2. 与相邻体系融合

常与 [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md) 中相邻类别 **级联或并联**（如 CTC+SMC、MPC+ILC、NN 补偿+PID）。

## 局限与风险

依赖力传感与内环带宽；纯位置内环不佳时导纳失效。

## 关联页面

- [ForceSteer](../entities/paper-forcesteer.md) — 冻结 VLA 并用力历史学习六轴虚拟阻尼，块内逐控制步柔顺修正；作者实测需区分装配与持续施力。

- [Impedance Control](../concepts/impedance-control.md)
- [Hybrid Force-Position](../concepts/hybrid-force-position-control.md)
- [LAC](../entities/paper-lac.md) — 线/角导纳增强轨迹后再 RL 跟踪；角通道不是自由刚体

## 参考来源

- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）
- [ALK Retarget 原文归档](../../sources/papers/alk_retarget_arxiv_2612_41192.md) — 论文 v1 的方法与真机评测。

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>

