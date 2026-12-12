---
type: overview
tags:
  - control
  - mpc
  - ilc
  - optimization
  - constraints
  - repetitive
status: complete
updated: 2026-09-19
summary: "MPC 处理约束与多目标滚动优化；ILC 利用重复运动历史误差改进跟踪精度；与 IL 策略滚动执行（Diffusion Policy / ACT）同名异构。"
related:
  - ../comparisons/robot-control-eight-paradigms-taxonomy.md
  - ../methods/model-predictive-control.md
  - ../methods/iterative-learning-control.md
  - ../concepts/receding-horizon-policy-execution.md
sources:
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
  - ../../sources/papers/receding_horizon_il_primary_refs.md
original: ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
---


# 滚动优化与迭代学习控制（体系⑥）

分别面向带硬约束的动态轨迹与高度重复工业轨迹，突破单步反馈的局部性。

## 一句话定义

分别面向带硬约束的动态轨迹与高度重复工业轨迹，突破单步反馈的局部性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MPC | Model Predictive Control | 滚动时域优化 |
| ILC | Iterative Learning Control | 重复轨迹批次学习 |
| OCP | Optimal Control Problem | 有限时域最优控制 |

## 为什么重要

人形步态、AGV 避障需要 **显式约束**；流水线搬运、定点打磨需要 **越重复越准**。

## 核心原理

MPC 每步求解有限时域 OCP 仅执行首控制量；ILC 将上批次全程误差映射为下一批次前馈补偿 $u_{k+1}=u_k + L e_k$。

**与 IL 策略滚动执行区分：** 模仿学习里的 [滚动预测执行](../concepts/receding-horizon-policy-execution.md)（如 [Diffusion Policy](../entities/paper-diffusion-policy.md) 的 receding horizon、[ACT](../entities/paper-act.md) 的 temporal ensemble）共享「有限视界 + 前缀执行 + 重规划」骨架，但 **无显式动力学 OCP**，且 ACT 默认 **重叠融合** 与 DP 式 **丢弃后缀** 不等价。

```mermaid
flowchart TD
    Root["滚动与迭代优化控制家族"] --> MPC["MPC (Model Predictive Control)"]
    Root --> ILC["ILC (Iterative Learning Control)"]
    Root --> ILRH["IL 策略滚动执行 (同名异构对比)"]
    MPC --> MPC1["每步求解有限时域显式动力学 OCP (acados / Crocoddyl)"]
    MPC1 --> MPC2["仅执行首控制量并下一拍重规划"]
    ILC --> ILC1["重复周期轨迹批次误差统计"]
    ILC1 --> ILC2["前馈更新 u_next = u_k + L * e_k"]
    ILRH --> DP["Diffusion Policy (无显式 OCP, 前缀执行并丢弃后缀)"]
    ILRH --> ACT["ACT Temporal Ensemble (无显式 OCP, 多步预测重叠融合)"]
```

## 代表性算法

| 算法 | 节点 |
|------|------|
| MPC | [model-predictive-control.md](../methods/model-predictive-control.md) |
| ILC | [iterative-learning-control.md](../methods/iterative-learning-control.md) |

## 工程实践

**一手资料复核：** 两者用不同的时间轴：MPC 在一次运动中按采样周期不断更新控制，ILC 在同一参考轨迹的下一次运行前更新整段前馈。验收 MPC 应记录求解超时、约束违反与兜底动作；验收 ILC 应固定任务相位、起始条件和负载，绘制逐批误差，区分可重复误差与偶发扰动。

MPC 用 acados/forces/crocoddyl 等实时求解；ILC 需周期一致与初始条件重复；与 CTC 前馈叠加。

## 局限与风险

MPC 算力与建模成本；ILC 仅适用于 **重复轨迹**，对非重复任务无效。

## 关联页面

- [Model Predictive Control](../methods/model-predictive-control.md)
- [Iterative Learning Control](../methods/iterative-learning-control.md)
- [滚动预测执行（IL 策略）](../concepts/receding-horizon-policy-execution.md) — DP vs ACT 一手对照

## 参考来源

- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）
- [receding_horizon_il_primary_refs.md](../../sources/papers/receding_horizon_il_primary_refs.md) — IL 侧 receding horizon 与 ACT TE 对照

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>
