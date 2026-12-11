---
type: method
tags:
  - control
  - adaptive-control
  - computed-torque
  - manipulation
status: complete
updated: 2026-12-12
summary: "CTC 与自适应辨识结合，缓解变负载导致的模型失配。"
related:
  - ../overview/robot-control-paradigm-adaptive-control.md
  - ./computed-torque-control.md
  - ./recursive-least-squares-control.md
original: ../../sources/papers/craig-adaptive-mechanical-manipulators-1986.md
sources:
  - ../../sources/papers/craig-adaptive-mechanical-manipulators-1986.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
---


# Adaptive Computed Torque Control（自适应计算力矩，A-CTC）

A-CTC 保留计算力矩控制的模型补偿和反馈结构，用跟踪过程中的信号在线修正选定的动力学参数。

## 一句话定义

> A-CTC 保留计算力矩控制的模型补偿和反馈结构，用跟踪过程中的信号在线修正选定的动力学参数。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| A-CTC | Adaptive Computed Torque Control | 自适应 CTC |
| CTC | Computed Torque Control | 基础框架 |
| SPR | Strictly Positive Real | 原报告证明使用的滤波误差通道条件 |
| PE | Persistent Excitation | 参数误差收敛所需的激励条件 |

## 为什么重要

如果机械臂的几何结构和大部分刚体参数已知，可只更新未知负载或摩擦参数。不必把整套控制器替换成黑盒模型，也不能指望一个固定补偿模型覆盖所有工况。

## 核心原理

Craig、Hsu 与 Sastry 的技术报告 §§3–7 从刚体机械臂的已知模型结构出发。令位置误差 $e=q_d-q$，把期望加速度与反馈组合成 $a_c=\ddot q_d+K_v\dot e+K_pe$。力矩命令为 $\tau=\widehat M(q)a_c+\widehat Q(q,\dot q)$，其中 $\widehat Q$ 汇总离心、科里奥利、重力及所建模的摩擦项。未知参数进入这些估计项，不是直接独立拟合每个矩阵元素。

式 (27) 的更新使用滤波误差 $\dot e+\alpha e$、动态回归量与估计惯量的逆，系数选择与严格正实误差通道配套。它不是普通的 RLS。报告对越过已知界限的估计作重置，并利用这些界限维持惯量正定。某些惯性参数的回归量含**实际**关节加速度，不能用参考加速度替代却仍援引原证明。

```mermaid
flowchart LR
  Q["期望关节轨迹"] --> P["期望加速度与 PD 误差"]
  F["关节状态与加速度信息"] --> P
  F --> I["动态回归量与滤波误差"]
  P --> C["按当前参数计算力矩"]
  I --> A["在线更新选定参数并检查边界"]
  A --> C
  C --> R["机械臂关节反馈"]
  R --> F
```

## 工程实践

部署前按已知／未知拆分模型，并单独验证加速度估计噪声、离散控制延迟、力矩限幅和参数边界。先在已知负载下验证固定模型，再分别记录变负载后的跟踪误差和相对独立辨识结果，不以一条误差曲线代替两项证据。报告 §8 的示例为垂直平面两连杆**仿真**，比较链节质量与摩擦参数估计及伺服误差；时标并非实机承诺。

## 主要技术路线

1. **固定模型 CTC**：参数可靠时先以 [Computed Torque Control](./computed-torque-control.md) 建立基线。
2. **直接更新参数化 CTC**：按报告的滤波跟踪误差更新未知项；需要核对回归量、估计惯量与证明假设是否一致。
3. **辨识后再更新模型**：以 [系统辨识](../concepts/system-identification.md) 为入口区分离线标定与在线估计。若改用 RLS，属于另一套估计和闭环分析，不能套用本报告的结论。

## 局限与风险

- 理想模型下的位置、速度误差收敛，与未知参数是否收敛是两个问题；报告 §7 对后者另加持续激励条件。
- 负载突变、碰撞、饱和、未建模柔顺性和传感延迟不在该连续时间理想保证内。跟踪平稳不能证明物理参数已辨识正确。
- 未核得与报告仿真同版的公开实现，只有方法流程，不把它画成已核对的源码运行时序。

## 关联页面

- [system-identification](../concepts/system-identification.md)
- [Computed Torque Control](./computed-torque-control.md)
- [Recursive Least Squares Control](./recursive-least-squares-control.md)

## 参考来源

- [Craig、Hsu 与 Sastry 的原始报告及核对记录](../../sources/papers/craig-adaptive-mechanical-manipulators-1986.md)
- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>

