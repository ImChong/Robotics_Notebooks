---
type: entity
project_id: paper-superservo
project: https://jiajindou.com/precise-control/
code: https://github.com/JIAjindou/SuperServo
arxiv: "2612.28275"
status: complete
updated: 2026-12-26
tags: [ntu, paper, robot-use-agent, trajectory-optimization, control]
summary: "SuperServo 将视觉智能体发出的带时间戳三维路点转为平滑参考，由 500 Hz 低层控制器补偿干扰并进行轨迹跟踪。"
original: ../../sources/papers/paper-superservo-2026-12-26.md
sources:
  - ../../sources/papers/paper-superservo-2026-12-26.md
  - ../../sources/repos/paper-superservo-2026-12-26.md
related:
  - ./openai-skydive.md
  - ../methods/robot-agent-harness.md
  - ../methods/computed-torque-control.md
  - ../methods/trajectory-optimization.md
  - ../concepts/control-inference-frequency-decoupling.md
---

# SuperServo：精确 System 0 如何赋能 System 2

## 一句话定义

SuperServo 将视觉智能体发出的带时间戳三维路点转为平滑参考，由 500 Hz 低层控制器补偿干扰并进行轨迹跟踪。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CTC | Computed Torque Control | 计算力矩控制 |
| NDO | Nonlinear Disturbance Observer | 非线性扰动观测器 |
| PD | Proportional Derivative | 比例微分控制 |
| FF | Feedforward | 前馈 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 南洋理工大学（NTU） |

## 为什么重要

频率快不是全部：同一高层正确计划若被低层误执行，会触发额外观察、停顿和重规划。提高 System 0 精度可降低上层反复修正。

## 核心原理

输入视觉反馈和 (x,y,z,T,g) 路点。最小化 jerk 的五次多项式产生连续 p/v/a，IK 和 Jacobian 将其映射到关节参考。计算力矩叠加 NDO 估计不确定载荷；饱和后力矩用于下一步观测更新。在线重规划只替换未执行部分，保留接续状态。作者在仿真中统一 2 ms 控制周期与力矩限幅。

## 流程总览

```mermaid
flowchart TD
  A["RGB-D 与目标"] --> B["System 2 时序路点"]
  B --> C["最小 jerk 轨迹"]
  C --> D["IK 和关节参考"]
  D --> E["CTC 与 NDO"]
  E --> F["MuJoCo 或机器人"]
  F --> A
  F --> E
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant M as Skydive GUI
  participant L as Live.submit
  participant R as route.optimize
  participant S as Servo
  participant P as MuJoCo
  M->>L: 整组路线或后续修订
  L->>R: 求后缀连续参考
  loop 每个模拟控制周期
  L->>S: p v a 和编码器
  S->>P: 限幅力矩
  P-->>S: 速度更新
  S->>S: observe 更新 NDO
  end
```

## 工程实践

### 评测与对比

| 指标 | 作者报告 | 边界 |
|---|---:|---|
| 方块放置总时长 | 78.58→19.85 s | JOG 两次均值，SS 一次，不是仅控制器消融 |
| 横推 tracking RMSE | 2.054→0.129 mm | 10 N、固定轨迹、CTC vs SS 仿真 |
| 块转移时长 | 22.48→15.29 s | 各三次，PD vs SS |
| 动态门 | 1× 0/4，0.08× 4/4 | 仿真时钟变化 |
| R1 Lite | 六类展示 | PD+速度前馈，不是 NDO 硬件对照 |

先运行官方归档校验，再选同轨迹仿真回放。记录时间应区分墙钟与仿真时间。

## 结论

**收益来自接口规划和执行精度共同改善。**

1. 把单次动作点击换为带时间戳路点，分别报告决策与执行时间。
2. 固定同一轨迹、负载、控制周期再对比 PD/FF/CTC/NDO。
3. 真机逐步验证本地控制接口；不要把慢时钟仿真当成实时表现。

## 局限与风险

模型不公开；有代码及记录路线，不代表可重跑私有模型原会话。真机没有 CTC+NDO 的定量对照；延迟导致实时升降门失效；插销对布局和接触敏感。没有独立复现。

## 关联页面

- [OpenAI Skydive](./openai-skydive.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [计算力矩控制](../methods/computed-torque-control.md)
- [轨迹优化](../methods/trajectory-optimization.md)
- [控制与推理频率解耦](../concepts/control-inference-frequency-decoupling.md)

## 参考来源

- [原始资料归档](../../sources/papers/paper-superservo-2026-12-26.md)
- [官方源码核验](../../sources/repos/paper-superservo-2026-12-26.md)

## 推荐继续阅读

- [官方入口](https://jiajindou.com/precise-control/)
