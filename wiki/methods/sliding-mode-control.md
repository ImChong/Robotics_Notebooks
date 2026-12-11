---
type: method
tags:
  - control
  - robust-control
  - sliding-mode
  - disturbance-rejection
status: complete
updated: 2026-12-12
summary: "工业常用鲁棒控制：滑模面约束 + 切换控制抵抗扰动与模型误差。"
related:
  - ../overview/robot-control-paradigm-robust-control.md
  - ./computed-torque-control.md
  - ./h-infinity-control.md
sources:
  - ../../sources/courses/msu-me859-sliding-mode-control-lecture32.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
original:
  - ../../sources/courses/msu-me859-sliding-mode-control-lecture32.md
---


# Sliding Mode Control（滑模控制，SMC）

## 一句话定义

滑模控制先规定滑模面上的误差演化，再用切换控制使系统接近该面；在满足输入与扰动假设时，可提高对匹配扰动的鲁棒性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SMC | Sliding Mode Control | 滑模控制 |
| CTC | Computed Torque Control | 可与滑模鲁棒项合用的标称计算力矩控制 |
| RMS | Root Mean Square | 均方根，可用于报告误差与输出波动 |

## 为什么重要

可以把「误差到达滑模面」与「面内误差收敛」分开设计。机器人改变负载时，若误差可归入输入同一通道的残差，标称补偿可与鲁棒项合用；对于冲击、限流或非匹配扰动，不能照搬同一个结论。

## 核心原理

二阶标称跟踪例取 $s=\dot e+\lambda e$，其中 $\lambda>0$；理想面内 $s=0$ 时，误差满足 $\dot e=-\lambda e$。在合适的控制方向和有效域内，选鲁棒项使 $V=s^2/2$ 满足 $s\dot s\le-\eta|s|$（$\eta>0$），得到有限时间到达的充分条件。它要求输入控制能力覆盖相应有界残差，并不由写下符号函数自动保证。推导与适用域见 [MSU 第 32 讲](../../sources/courses/msu-me859-sliding-mode-control-lecture32.md)。

```mermaid
flowchart LR
  E["状态误差 (e, de)"] --> SM["构造滑模面 s = de + lambda*e"]
  SM --> SW["不连续/饱和切换律<br/>-K * sat(s / Phi) 抑制抖振"]
  E --> EQ["等效标称控制 tau_eq"]
  EQ --> SUM["tau = tau_eq + tau_switch"]
  SW --> SUM
  SUM --> P["存在匹配扰动/突变负载的被控系统"]
  P --> E
```

## 工程实践

用 $\operatorname{sat}(s/\Phi)$ 替代符号函数可缓和切换，代价是主要保证进入并保持在边界层附近，不能直接宣称精确到达 $s=0$。选边界层前应分别检查采样周期、速度估计噪声、输入饱和和允许稳态误差；轨迹误差和执行器输出抖动应分开比较。

## 主要技术路线

### 1. 滑模面 + 切换律

文内代表实现路径；详见 [关联概念/形式化](../formalizations/control-lyapunov-function.md)。

### 2. 与相邻体系融合

常与 [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md) 中相邻类别 **级联或并联**（如 CTC+SMC、MPC+ILC、NN 补偿+PID）。

## 局限与风险

理想瞬时切换不可直接实现在有限带宽执行器上；离散采样、延迟和未建模动态可造成高频抖振，甚至激发共振。边界层内的平衡点及误差界要另外核对，匹配扰动鲁棒性也不能扩展解释为任意外界干扰。

## 关联页面

- [control-lyapunov-function](../formalizations/control-lyapunov-function.md)
- [Robust Control Paradigm](../overview/robot-control-paradigm-robust-control.md)
- [Computed Torque Control](./computed-torque-control.md)

## 参考来源

- [MSU ME/ECE 859 · 滑模控制第 32 讲原文归档](../../sources/courses/msu-me859-sliding-mode-control-lecture32.md)
- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- [MSU 原讲义 PDF](https://www.egr.msu.edu/classes/me859/jchoi/2010/lecture/Lect_32.pdf)：前半讲说明到达与有效域，后半讲用饱和替换和层内平衡点说明抖振与稳态精度的取舍。

