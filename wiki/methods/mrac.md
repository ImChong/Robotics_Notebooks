---
type: method
tags:
  - control
  - adaptive-control
  - mrac
status: complete
updated: 2026-12-12
summary: "经典自适应控制：参考模型对标 + 参数自适应律。"
related:
  - ../overview/robot-control-paradigm-adaptive-control.md
  - ./adaptive-computed-torque-control.md
  - ../formalizations/lyapunov.md
sources:
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
  - ../../sources/repos/python-control-0102-mrac-siso-examples.md
original:
  - ../../sources/repos/python-control-0102-mrac-siso-examples.md
---


# MRAC（模型参考自适应控制）

MRAC：指定理想参考模型动态，用自适应律在线调节控制器，使实际输出渐近匹配参考模型。

## 一句话定义

> MRAC：指定理想参考模型动态，用自适应律在线调节控制器，使实际输出渐近匹配参考模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MRAC | Model Reference Adaptive Control | 模型参考自适应 |
| Lyapunov | Lyapunov Stability | 自适应律设计依据 |
| MIT | MIT Rule | 经典自适应律（历史） |

## 为什么重要

固定增益与变化后的对象参数不再匹配时，MRAC 可以按闭环跟踪误差调节控制器；参考模型必须处于对象和执行器可实现的范围内。

## 核心原理

参考模型设定可实现的目标动态。以官方 Python Control 0.10.2 的一阶单输入单输出算例为例，被控对象为 $\dot x=Ax+Bu$，参考模型为 $\dot x_m=A_m x_m+B_m r$，控制器取 $u=k_x x+k_r r$。若存在匹配增益使 $A+B k_x^*=A_m$ 且 $B k_r^*=B_m$，则可按参考模型与实际状态的误差调节增益。

令 $e=x_m-x$，其 Lyapunov 版示例采用 $\dot k_r=\gamma\operatorname{sgn}(B)er$、$\dot k_x=\gamma\operatorname{sgn}(B)ex$，其中 $\gamma>0$ 且对象输入增益的符号已知。这是**标量直接法的一个实现**，并不是各类 MRAC 的统一公式。MIT 规则版增加参考输入和实际状态的滤波状态，按近似灵敏度更新。直接法更新控制器参数；间接法先辨识对象参数，再据此重算控制器。

```mermaid
flowchart LR
  R["参考输入 r"] --> RM["参考模型：状态 x_m"]
  R --> C["可调增益控制器"]
  C --> P["被控对象：状态 x"]
  P --> C
  RM --> E["跟踪误差 e = x_m - x"]
  P --> E
  E --> U["按误差和回归量更新前馈、反馈增益"]
  U --> C
```

## 工程实践

选参考模型时同时检查带宽、输入余量和可实现的跟踪动态。记录跟踪误差、输入峰值和增益轨迹：误差变小不意味着增益或物理参数可辨识。始终把模型匹配、可观测信号、输入方向与未建模动态作为独立检查项。

### 官方示例代码时序

以下对应 0.10.2 的 `mrac_siso_lyapunov.py`，仅为连续时间的离线积分示例，本次未运行。

```mermaid
sequenceDiagram
    participant S as mrac_siso_lyapunov.py
    participant L as Python Control
    participant A as adaptive_controller_state / output
    S->>L: ct.ss 建对象和参考模型，ct.nlsys 定义控制器
    S->>L: ct.interconnect 接闭环，方波送入两条参考通道
    loop 三种适应增益
        S->>L: ct.input_output_response 从零状态积分
        L->>A: 输入 r、x_m、x 及当前控制器状态
        A-->>L: 返回控制输入和前馈、反馈增益导数
        L-->>S: 返回状态和输出轨迹，再绘制对照曲线
    end
```

## 主要技术路线

### 1. 参考模型 + 自适应律

文内代表实现路径；详见 [关联概念/形式化](../formalizations/lyapunov.md)。

### 2. 与相邻体系融合

常与 [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md) 中相邻类别 **级联或并联**（如 CTC+SMC、MPC+ILC、NN 补偿+PID）。

## 局限与风险

跟踪分析依赖参考模型稳定性、匹配条件和对应自适应律的假设；参数收敛还需要相应的激励。示例不含接触切换、传感延迟、输入饱和或未建模高频动态，不能由一阶仿真曲线证明实际机械臂的鲁棒性。

## 关联页面

- [Adaptive Control Paradigm](../overview/robot-control-paradigm-adaptive-control.md)
- [Lyapunov](../formalizations/lyapunov.md)

## 参考来源

- [Python Control 官方版本化 MRAC 示例及源码核对](../../sources/repos/python-control-0102-mrac-siso-examples.md)

- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>

