---
type: method
tags:
  - control
  - adaptive-control
  - system-identification
  - rls
status: complete
updated: 2026-12-12
summary: "递推求解线性参数的最小二乘估计，按采样更新模型参数；控制律和闭环安全须另行设计。"
related:
  - ../overview/robot-control-paradigm-adaptive-control.md
  - ../concepts/system-identification.md
  - ./adaptive-computed-torque-control.md
sources:
  - ../../sources/courses/mit-2161-rls-adaptive-filters.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
original:
  - ../../sources/courses/mit-2161-rls-adaptive-filters.md
---


# Recursive Least Squares for System Identification（RLS 递归最小二乘辨识）

## 一句话定义

递归最小二乘用新样本更新线性参数模型的最小二乘估计，不必反复重算全部历史；它是辨识器，不直接输出用于执行的控制命令。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RLS | Recursive Least Squares | 递归最小二乘 |
| SI | System Identification | 系统辨识 |
| PE | Persistent Excitation | 持续激励条件 |

## 为什么重要

例如根据关节运动与测得力矩估计变化的负载参数时，每条新样本到达就能递推更新。需要区分预测误差小与参数可信：数据只覆盖一种运动时，多组参数也可能产生几乎相同的输出。

## 核心原理

假设 $y_k\approx\phi_k^T\theta$，指数加权形式最小化 $\sum_{i=0}^k\lambda^{k-i}(y_i-\phi_i^T\theta)^2$，其中 $0<\lambda\le 1$。用更新前的 $\hat{\theta}_k,P_k$ 计算：

$$
e_k=y_k-\phi_k^T\hat{\theta}_k,\qquad
K_k=\frac{P_k\phi_k}{\lambda+\phi_k^TP_k\phi_k},
$$

$$
\hat{\theta}_{k+1}=\hat{\theta}_k+K_ke_k,\qquad
P_{k+1}=\frac{P_k-K_k\phi_k^TP_k}{\lambda}.
$$

$P_k$ 是带初始化正则的逆信息矩阵；无统计模型时不应把它直接解释成可信的参数方差。[MIT 讲义](../../sources/courses/mit-2161-rls-adaptive-filters.md) §2 给出秩一更新推导和反例。

```mermaid
flowchart LR
  S["实时观测回归向量 phi_k 与输出 y_k"] --> ERR["预测误差 e_k = y_k - phi_k^T theta_hat_k"]
  COV["协方差矩阵 P_k (可选遗忘因子)"] --> K["计算卡尔曼式增益 K_k"]
  K --> UPD["递推更新参数 theta_hat_{k+1} & 协方差 P_{k+1}"]
  ERR --> UPD
  UPD --> VERIFIED["检查参数范围与数据激励"]
  VERIFIED -->|"通过后可用于前馈补偿"| CTRL["自适应运动控制器"]
```

## 工程实践

从选定动力学模型构造对待辨识参数线性的回归向量，并先对齐位置、速度、加速度和力矩时间戳。用不同工况的留出数据验证预测，持续监控信息矩阵是否病态；激励不足或传感器异常时可暂停更新，避免未经检验的参数直接进入前馈。$\lambda<1$ 缩短记忆，有利于跟踪慢变，但也更易受近期噪声影响。

## 主要技术路线

### 1. 递推参数辨识

文内代表实现路径；详见 [关联概念/形式化](../concepts/system-identification.md)。

### 2. 与相邻体系融合

常与 [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md) 中相邻类别 **级联或并联**（如 CTC+SMC、MPC+ILC、NN 补偿+PID）。

## 局限与风险

没有足够激励时，逆信息矩阵可能病态，低预测误差仍不能证明物理参数可辨识。观测噪声、闭环相关性与漏建动力学可能带来偏差；讲义演示的是滤波算法，并未验证机器人闭环稳定性。

## 关联页面

- [System Identification](../concepts/system-identification.md)
- [Adaptive CTC](./adaptive-computed-torque-control.md)

## 参考来源

- [MIT 2.161 · RLS 讲义原文归档](../../sources/courses/mit-2161-rls-adaptive-filters.md)
- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- [MIT 课程官方讲义入口](https://ocw.mit.edu/courses/2-161-signal-processing-continuous-and-discrete-fall-2008/resources/rls/)：§2.4 与例 1 解释为什么同一信号可预测却不能唯一辨识过多系数。

