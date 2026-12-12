---
type: method
tags:
  - control
  - ilc
  - repetitive
  - trajectory-tracking
  - manufacturing
status: complete
updated: 2026-12-12
summary: "重复轨迹任务的批次学习优化，工业流水线常用。"
related:
  - ../overview/robot-control-paradigm-receding-horizon-ilc.md
  - ./model-predictive-control.md
  - ./computed-torque-control.md
sources:
  - ../../sources/papers/bristow-tharayil-alleyne-ilc-survey-2006.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
original:
  - ../../sources/papers/bristow-tharayil-alleyne-ilc-survey-2006.md
---


# Iterative Learning Control（迭代学习控制，ILC）

## 一句话定义

迭代学习控制把上一轮任务的整段轨迹误差变成下一轮的前馈修正，用来减小能随任务重复的偏差。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ILC | Iterative Learning Control | 迭代学习控制 |
| LTI | Linear Time-Invariant | 线性时不变模型，常用于分析学习律 |
| RMS | Root Mean Square | 对整段跟踪误差求均方根 |

## 为什么重要

在同一工位反复执行同一路径时，摩擦、同一位置的负载变化等偏差可能重复出现。ILC 可用旧轨迹提前补偿这些偏差；本轮突发扰动仍由实时反馈处理。相比仅用当前误差的反馈，它学习的是下一轮的输入序列。

## 核心原理

将一次运行的采样堆叠成向量，取 $e_k=y_d-y_k$，典型学习律为 $u_{k+1}=Q(u_k+Le_k)$，其中 $k$ 是迭代而非单轮采样编号，$L$ 负责从误差构造修正，$Q$ 限制参与学习的频段。用 $Q=I$ 可得原式的加法更新。已结束回合的整段数据可用来对齐被控对象延迟，不意味着本轮反馈能看到未来。

在线性重复模型 $y_k=Pu_k+d$ 下，输入偏差的迭代传播矩阵为 $Q(I-LP)$。渐近稳定不等于每轮误差都会变小；[Bristow 等人的原文](../../sources/papers/bristow-tharayil-alleyne-ilc-survey-2006.md)分别分析谱半径条件和对误差传播算子的更强收缩条件。

```mermaid
flowchart LR
  M["上一批次记忆 u_k(t) 与误差 e_k(t)"] --> U["批次学习律与 Q-filter<br/>u_{k+1} = Q(u_k + L e_k)"]
  U -->|"第 k+1 次重复执行前馈"| SYS["机器人与经典反馈内环"]
  SYS -->|"记录全程轨迹偏差 e_{k+1}(t)"| M
```

## 工程实践

先固定轨迹、起始状态和采样对齐，保留已稳定的反馈内环，再限制初期修正幅度。每轮记录峰值、均方根误差和执行器余量，检查暂态是否变坏；Q 滤波器需结合实际 $P$ 与 $L$ 验证，不能单独保证单调收敛。

论文在微尺度沉积台的一条 x 轴轨迹上，第 50 轮相对反馈加参考前馈，报告最大误差降低 85%、均方根误差降低 92%。这是针对该系统和轨迹的结果，不是一般机械臂收益。

## 主要技术路线

### 1. 批次误差前馈叠加

文内代表实现路径；详见 [关联概念/形式化](../concepts/optimal-control.md)。

### 2. 与相邻体系融合

常与 [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md) 中相邻类别 **级联或并联**（如 CTC+SMC、MPC+ILC、NN 补偿+PID）。

## 局限与风险

时序不同、初始状态漂移或扰动不重复时，旧误差不再是可靠的前馈目标。缩窄学习频带可降低在高不确定频段的修正，但也可能留下更大的跟踪残差；不可把仿真收敛直接视为硬件通过。

## 关联页面

- [optimal-control](../concepts/optimal-control.md)
- [Receding Horizon & ILC Paradigm](../overview/robot-control-paradigm-receding-horizon-ilc.md)
- [Model Predictive Control](./model-predictive-control.md)

## 参考来源

- [Bristow、Tharayil、Alleyne 2006 · 原文归档](../../sources/papers/bristow-tharayil-alleyne-ilc-survey-2006.md)
- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- [IEEE 论文原文](https://doi.org/10.1109/MCS.2006.1636313)：分别读式 4 的学习律、分析小节的暂态反例与图 8–10 的实物调参案例。

