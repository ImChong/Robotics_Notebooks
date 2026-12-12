---
type: method
tags:
  - control
  - nonlinear-control
  - feedback-linearization
  - model-based
status: complete
updated: 2026-12-12
summary: "通用非线性控制方法；CTC 可视为机器人动力学上的反馈线性化实例。"
related:
  - ../overview/robot-control-paradigm-model-based-nonlinear-dynamics.md
  - ./computed-torque-control.md
  - ../formalizations/control-lyapunov-function.md
sources:
  - ../../sources/courses/mit-6243j-feedback-linearization.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
original:
  - ../../sources/courses/mit-6243j-feedback-linearization.md
---


# Feedback Linearization Control（反馈线性化控制）

## 一句话定义

利用状态反馈和坐标变换，在满足条件的区域把非线性系统的全部或部分动力学变为线性，再设计线性跟踪律。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FL | Feedback Linearization | 反馈线性化 |
| DI | Dynamic Inversion | 由目标动态反求输入；微分同胚指可微且局部有可微逆的坐标变换 |
| CTC | Computed Torque Control | 机器人领域典型实现 |

## 为什么重要

用实测关节状态和动力学构造标称补偿后，外层可以在较简单的模型上设计跟踪反馈。但「输出跟得上」和「内部状态稳定」是两项独立验收，尤其是只选取少数输出时。

## 核心原理

**全状态线性化**寻找局部可逆的坐标变换 $z=\phi(x)$ 与反馈 $u=\alpha(x)+\beta(x)v$，使全状态满足线性动力学。以标称全驱动关节模型 $M(q)\ddot q+h(q,\dot q)=\tau$ 为例，代入 $\tau=M(q)v+h(q,\dot q)$ 得 $\ddot q=v$；力矩限幅后通常不再满足这个等式。

**输入输出线性化**以单输入单输出为例，若对 $y$ 求导到第 $r$ 阶才出现输入，且系数 $b(x)$ 在所考察区域非零，就可由 $y^{(r)}=a(x)+b(x)u$ 选 $u=(v-a(x))/b(x)$。当 $r<n$ 时仍有内动态；令输出及对应导数为零后的内动态称为零动态。相关条件见 [MIT 第 13 讲](../../sources/courses/mit-6243j-feedback-linearization.md)。

```mermaid
flowchart LR
  X["系统状态 x"] --> PHI["微分同胚变换 z = phi(x)"]
  PHI --> LIN["外环线性控制器 (LQR / PID)<br/>计算虚拟输入 v"]
  LIN --> INV["内环非线性消除律<br/>u = alpha(x) + beta(x) v"]
  X --> INV
  INV --> SYS["真实非线性系统 -> 状态 x"]
```

## 工程实践

先画出计划轨迹上的输入映射和有效域，检查会不会逼近奇异点、超出力矩或依赖不可测状态。输入输出线性化还应单独检查零动态；若条件不满足，应缩小工作域或改控制建模，不能只调外环增益。

## 主要技术路线

### 1. 微分同胚消非线性

文内代表实现路径；详见 [关联概念/形式化](../formalizations/control-lyapunov-function.md)。

### 2. 与相邻体系融合

常与 [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md) 中相邻类别 **级联或并联**（如 CTC+SMC、MPC+ILC、NN 补偿+PID）。

## 局限与风险

欠驱动系统不能直接复用全驱动关节的抵消律。模型误差、延迟和执行器饱和都会留下未补偿项；输出轨迹吻合也不能证明内状态有界。

## 关联页面

- [Computed Torque Control](./computed-torque-control.md)
- [Control Lyapunov Function](../formalizations/control-lyapunov-function.md)

## 参考来源

- [MIT 6.243J · Feedback Linearization，第 13 讲原文归档](../../sources/courses/mit-6243j-feedback-linearization.md)
- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- [MIT 原讲义 PDF](https://ocw.mit.edu/courses/6-243j-dynamics-of-nonlinear-systems-fall-2003/f6f814332cfeabe65d6a0977711d02ef_lec13_6243_2003.pdf)：先读 §13.1 的全驱动机械系统，再读 §13.2 的相对阶与全状态条件。

