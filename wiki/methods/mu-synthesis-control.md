---
type: method
tags:
  - control
  - robust-control
  - mu-synthesis
  - uncertainty
status: complete
updated: 2026-12-12
summary: "多自由度机器人多参数不确定性的进阶鲁棒设计工具。"
related:
  - ../overview/robot-control-paradigm-robust-control.md
  - ./h-infinity-control.md
original:
  - ../../sources/sites/mathworks-robust-controller-mu-synthesis.md
sources:
  - ../../sources/sites/mathworks-robust-controller-mu-synthesis.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
---


# Mu Synthesis Control（μ 综合控制）

μ 综合：在 H∞ 框架上显式处理 **结构化参数不确定性**（多关节耦合、多参数漂移），优化稳定裕度。

## 一句话定义

> μ 综合：在 H∞ 框架上显式处理 **结构化参数不确定性**（多关节耦合、多参数漂移），优化稳定裕度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| μ | Structured Singular Value | 结构化奇异值 |
| DK | D-K Iteration | μ 综合迭代 |
| H∞ | H-infinity Control | 上层鲁棒框架 |

## 为什么重要

比单一 $H_\infty$ 更贴合「每关节参数各不相等」的真实机构。

## 核心原理

用标准化块对角不确定性描述物理参数。若同一质量在多个方程中出现，应表示为同一个重复实参数，而不是相互独立的误差。分析鲁棒性能还需把加权性能通道纳入建模。

D 步固定控制器，估计结构化鲁棒性能上界并拟合随频率变化的缩放；K 步固定拟合的缩放环节，再解 H∞ 综合问题。混合实/复不确定性可用 G 缩放。可信的 μ 上界在目标频率范围小于 1 是针对该归一化目标的充分条件。

```mermaid
flowchart LR
  A["权重与结构化不确定对象"] --> K["K 步：综合控制器"]
  K --> D["D 步：上界估计与缩放拟合"]
  D -->|迭代| K
  D --> V["终值独立验证与实现检查"]
```

## 工程实践

先用标定范围构建不确定对象，定义扰动、跟踪误差和控制量权重。对综合得到的控制器分别复查名义性能、鲁棒稳定和鲁棒性能，再评估降阶、采样与时延。Peak MU 是上界，DG fit 是拟合缩放后的范数；两者差距大时不能直接从 K 步目标声称达标。

## 主要技术路线

- **无预设结构**：可综合较自由的控制器，但实现阶数可能升高。
- **固定结构整定**：明确 PID、定阶或可调块的结构，再在其中优化；便于部署，但仍不保证全局最优。
- **独立分析**：固定最终实现，再检查不确定区间与性能权重是否同时满足目标。

## 局限与风险

D-K 不保证全局最优；若上界未低于阈值，不自动证明真实闭环失效。结论只覆盖建模的不确定集合和频率范围，未建模饱和、碰撞或接触切换不在保证内。

## 关联页面

- [optimal-control](../concepts/optimal-control.md)
- [H-infinity Control](./h-infinity-control.md)
- [Robust Control Paradigm](../overview/robot-control-paradigm-robust-control.md)

## 参考来源

- [原厂文档与核对记录](../../sources/sites/mathworks-robust-controller-mu-synthesis.md)。

- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>

