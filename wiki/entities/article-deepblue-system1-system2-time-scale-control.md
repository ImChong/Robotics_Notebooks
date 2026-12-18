---
type: entity
tags: [robotics, control, time-scale, architecture, blog]
status: complete
updated: 2026-12-18
project_id: deepblue-system1-system2-time-scale-control
project: https://mp.weixin.qq.com/s/NTkkjbDIchZTKuvYnFhBHg
original: ../../sources/blogs/wechat-deepblue-system1-system2-time-scale-control-2026-12-18.md
sources:
  - ../../sources/blogs/wechat-deepblue-system1-system2-time-scale-control-2026-12-18.md
related:
  - ../methods/robot-control-architecture.md
  - ../methods/robot-software-integration.md
  - ../methods/direct-force-feedback-control.md
  - ../formalizations/lyapunov.md
  - ./paper-sagevla-d0.md
summary: "深蓝具身智能用奇异摄动解释机器人如何分开慢规划与快反馈；分层频率是设计选择，不是闭环稳定性的证明。"
---

# Fast–Slow Systems in Robotics: Singular Perturbation and Hierarchical Control（机器人 System 1/2：奇异摄动与快慢分层）

## 一句话定义

在不同时间尺度上分配职责：慢层更新目标与参考，快层用最新本体或接触反馈跟踪并限制动作；奇异摄动可在明确动力学假设下分析其中一类快慢耦合系统。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
| --- | --- | --- |
| FOC | Field-Oriented Control | 驱动器侧的电流控制 |
| MPC | Model Predictive Control | 在约束下重复求解有限时域控制 |
| WCET | Worst-Case Execution Time | 判断任务是否能在控制截止时间前完成 |
| VLA | Vision-Language-Action Model | 从视觉与任务输入产生动作或参考；层级依实现而定 |

## 为什么重要

电机电流、接触修正和任务重规划不是同一种反馈。上层一条轨迹虽然语义上正确，如果生效时观测已过期或轨迹变化超出下层跟踪能力，仍会执行失败。

## 核心机制

对形如 `ẋ = f(x,z), ε ż = g(x,z)` 的连续系统，令 ε 为零并解出孤立根 `z = h(x)`，才能得到降阶慢系统；把慢变量冻结、切换到快时间，则得到边界层系统。轨迹近似要检查快侧吸引性和适用初值等条件；若要推出组合系统的指数稳定，还要检查慢侧指数稳定、正则性和耦合界，并证明 ε 足够小。线程频率相差十倍不等同于存在这样一个 ε。

```mermaid
flowchart LR
  G["任务与语义"] --> P["慢层：规划候选参考"]
  P --> I["校验时间戳、参考系、可达性与限幅"]
  I --> C["快层：本地闭环跟踪与约束检查"]
  C --> A["执行器与环境"]
  A -->|本体与接触反馈| C
  C -->|跟踪误差、超时或约束冲突| P
  C -->|参考过期| S["切换到已验证的回退行为"]
```

这是设计示意，不是文章的可运行源码。

## 工程实践

- **先写参考接口**：约定时间戳、坐标系、有效期及最大变化率；下层能拒绝过期参考。分开记录总线更新、驱动内部电流环、策略输出和命令实际生效的时间。
- **把实时性测出来**：固定迭代预算不等于有硬实时保证。应测最坏或尾部耗时、抖动、超期频率和回退状态。安全投影也不自动保证未来状态安全，还要明确可行性、延迟及失败策略。
- **项目口径**：[SageVLA-D0](./paper-sagevla-d0.md) 的 10 Hz System 1 与 40 Hz System 0 是臂手规划与机械臂纠偏频率，不是电机环频率；编号由项目定义，不能与本文的 System 1/2 直接对号入座。

### 原文图片核对：七层频率示例

| 层级 | 典型周期 | 图中频率 |
| --- | --- | --- |
| 电流环 | 100 μs | 10 kHz |
| 力矩环 | 1 ms | 1 kHz |
| 阻抗或短时域 MPC | 2–5 ms | 200–500 Hz |
| 局部状态估计 | 10–30 ms | 30–100 Hz |
| 轨迹参数化与调度 | 30–1,000 ms | 1–30 Hz |
| 世界模型推演 | 100 ms–1 s | 1–10 Hz |
| 语义任务规划 | 200 ms 至数秒 | 0.1–5 Hz |

各行是文章的示意值，允许取整和重叠。五个数量级指两个极端（10 kHz 与 0.1 Hz），**并非相邻层都相差十倍**。控制器执行频率也不等于闭环带宽。

## 局限与风险

奇异摄动的“快慢”首先是物理状态演化；语言模型的“慢”首先来自计算与通信。博客借用的是分工思想，不是对 VLA、离散任务切换、冲击接触或不确定参考的收敛证明。频率区间是文章的工程示例，不是通用选型标准。Spong 的案例是经典应用，不据此断言历史首创或直接传承。

## 关联页面

- [机器人控制系统架构](../methods/robot-control-architecture.md)
- [机器人软件集成](../methods/robot-software-integration.md)
- [直接力反馈控制](../methods/direct-force-feedback-control.md)
- [Lyapunov 稳定性](../formalizations/lyapunov.md)

## 参考来源

- [公众号文章、读取状态及经典文献归档](../../sources/blogs/wechat-deepblue-system1-system2-time-scale-control-2026-12-18.md)

## 推荐继续阅读

- [SageVLA-D0：以腕力和位姿做异步纠偏](./paper-sagevla-d0.md)
- [机器人智能体执行框架：上层规划与本地反馈](../methods/robot-agent-harness.md)
