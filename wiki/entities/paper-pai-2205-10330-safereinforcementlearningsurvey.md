---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
arxiv: "2205.10330"
summary: "用约束目标、可验证的控制接口与单独的安全成本评价，区别「高回报」和「满足安全条件」。"
related:
  - ../methods/safe-rl.md
  - ../methods/reinforcement-learning.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/vla.md
original:
  - ../../sources/papers/pai-audit-2205-10330.md
sources:
  - ../../sources/papers/pai-audit-2205-10330.md
  - ../../sources/papers/pai_awesome_2205_10330_safe-reinforcement-learning-survey.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# 安全强化学习综述 | A Review of Safe Reinforcement Learning: Methods, Theories and Applications

## 一句话定义

用约束目标、可验证的控制接口与单独的安全成本评价，区别「高回报」和「满足安全条件」。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| CMDP | Constrained Markov Decision Process | 带成本约束的决策过程 |
| CPO | Constrained Policy Optimization | 约束策略优化 |

## 为什么重要

CPO 的约束策略更新不同于部署时的安全滤波；基于模型证明的保障又不同于在固定基准上观察较少碰撞。

## 核心机制（归纳）

§2 的 CMDP 把折扣奖励最大化与累计成本预算分开；§3 按模型式和无模型分类，分别讨论策略优化、控制理论、形式化方法、Gaussian Process，以及多智能体约束；§4 分开写原始–对偶、CPO 和样本复杂度。

## 流程总览

```mermaid
flowchart LR
  A["定义奖励和安全成本"]
  B["选择训练与运行约束"]
  C["同口径评估回报和违规"]
  D["按保证假设审查部署"]
  A --> B --> C --> D
```

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Shangding Gu、Long Yang、Yali Du、Guang Chen、Florian Walter、Jun Wang、Alois Knoll |
| arXiv | 2205.10330 |
| 原文 | [核对版本](https://arxiv.org/pdf/2205.10330v5) |
| 策展入口 | [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) |

## 评测与指标

§6 总结 Safety Gym / Safe Control Gym 及多智能体仿真基准，包括 Safe Multi-Agent MuJoCo、Robosuite 与 Isaac Gym；这不是跨代码统一重跑结果。

## 与其他工作对比

CPO 的约束策略更新不同于部署时的安全滤波；基于模型证明的保障又不同于在固定基准上观察较少碰撞。

## 工程实践

同一任务固定成本事件定义、回合截断与阈值，分别画训练阶段成本、测试阶段成本和任务回报；发布时区分期望累计成本、逐步硬约束与最坏情形，不把均值约束当作每回合保障。

## 结论

用约束目标、可验证的控制接口与单独的安全成本评价，区别「高回报」和「满足安全条件」。

- 复现时落实输入与协议：同一任务固定成本事件定义、回合截断与阈值，分别画训练阶段成本、测试阶段成本和任务回报；发布时区分期望累计成本、逐步硬约束与最坏情形，不把均值约束当作每回合保障。
- 对外引用分清证据口径：§6 总结 Safety Gym / Safe Control Gym 及多智能体仿真基准，包括 Safe Multi-Agent MuJoCo、Robosuite 与 Isaac Gym；这不是跨代码统一重跑结果。
- 不外推超出原文的结论：模型误差、分布偏移、人类偏好、实时性及多智能体规模使文中理论保证不能直接转移到真机工业环境。

## 局限与风险

模型误差、分布偏移、人类偏好、实时性及多智能体规模使文中理论保证不能直接转移到真机工业环境。

## 关联页面

- [方法入口](../methods/safe-rl.md)
- [任务或方法入口](../methods/reinforcement-learning.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [原文核对归档](../../sources/papers/pai-audit-2205-10330.md)
- [原策展索引归档](../../sources/papers/pai_awesome_2205_10330_safe-reinforcement-learning-survey.md)，仅保留索引来源。

## 推荐继续阅读

- [核对版本全文](https://arxiv.org/pdf/2205.10330v5)
