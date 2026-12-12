---
type: method
tags:
  - control
  - classical-control
  - linear-control
  - pole-placement
status: complete
updated: 2026-12-12
summary: "通过配置闭环极点位置直接塑造伺服动态响应，用于高精度伺服调校。"
related:
  - ../overview/robot-control-paradigm-classical-linear-feedback.md
  - ../methods/pid-control.md
  - ../methods/lqr-ilqr.md
  - ../formalizations/damped-systems.md
sources:
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
  - ../../sources/courses/mit-1630-topic-11-full-state-feedback.md
original:
  - ../../sources/courses/mit-1630-topic-11-full-state-feedback.md
---


# Pole Placement Control（极点配置控制）

人为指定闭环极点位置，直接塑造伺服收敛速度与振荡幅度。

## 一句话定义

> 人为指定闭环极点位置，直接塑造伺服收敛速度与振荡幅度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CL | Closed Loop | 闭环系统 |
| Pole | System Pole | 决定响应快慢与阻尼 |
| SISO | Single Input Single Output | 常见标定对象 |

## 为什么重要

当需要 **指定超调/调节时间** 而非仅「尽量小误差」时，极点配置比盲目调 PID 更系统。

## 核心原理

对状态空间 $(A,B)$ 若 $(A,B)$ 可控，选期望极点 $\{p_i\}$，求反馈 $K$ 使 $\text{eig}(A-BK)=\{p_i\}$；连续时间检验极点实部为负，离散时间检验极点严格在单位圆内。若某模态不可控，不能用状态反馈移动其极点。稳定调节与参考跟踪是两项不同指标：有稳定极点，不等于输出对阶跃参考的直流增益为 1。

```mermaid
flowchart LR
  S["线性化状态空间模型 (A, B)<br/>+ 期望闭环极点 {p_i} (阻尼/频率)"] --> ACK["Ackermann / place() 计算增益 K<br/>使 eig(A - B*K) = {p_i}"]
  ACK --> FB["状态反馈律 u = -K*x + r"]
  FB --> SYS["闭环系统与阶跃响应验证"]
```

## 工程实践

单关节伺服可先用二阶近似，由阻尼比和自然频率选主导极点，再检查离散模型、输入限幅和阶跃响应。Ackermann 公式的此处讲义推导针对可控单输入系统；多输入可用通用极点配置求解器，反馈增益不一定唯一。

教材算例用 $K=[14,57]$ 把极点移到 $-5,-6$，但还要单独加 $\bar N=-15$ 才使标称阶跃终值为 1。前馈只是把参考通道缩放；不保证在模型失配、恒扰动或输入饱和时仍有零稳态误差。

### 讲义示例代码时序

第 11 讲附录的 `step3.m` 为 MATLAB 离线对照，非硬件控制；本次未执行。

```mermaid
sequenceDiagram
    participant S as 教材 step3.m
    participant M as MATLAB 控制系统工具箱
    participant F as 对照曲线
    S->>M: tf2ss 将标称传递函数转换成状态空间
    S->>M: place 求 K，极点由算例指定
    S->>S: 从闭环直流增益求参考前馈系数
    S->>M: ss 构建不带与带前馈的闭环模型
    S->>M: step 与 freqresp 分别算两种响应
    M-->>S: 时间响应与频率响应
    S->>F: 绘制比较曲线
```

## 主要技术路线

### 1. 指定极点求状态反馈

文内代表实现路径；详见 [阻尼系统](../formalizations/damped-systems.md) 与 [LQR](../formalizations/lqr.md)。

### 2. 与相邻体系融合

常与 [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md) 中相邻类别 **级联或并联**（如 CTC+SMC、MPC+ILC、NN 补偿+PID）。

## 局限与风险

依赖准确线性化模型；强非线性区需分段或增益调度。

## 关联页面

- [lqr](../formalizations/lqr.md)
- [Classical Linear Feedback](../overview/robot-control-paradigm-classical-linear-feedback.md)
- [PID Control](./pid-control.md)
- [LQR / iLQR](./lqr-ilqr.md)

## 参考来源

- [MIT 16.30/31 第 11 讲全状态反馈与算例核对](../../sources/courses/mit-1630-topic-11-full-state-feedback.md)

- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>

