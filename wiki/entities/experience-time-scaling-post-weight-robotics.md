---
type: entity
project_id: experience-time-scaling-post-weight-robotics
tags: [robot-learning, agent, reinforcement-learning]
status: complete
updated: 2026-12-15
project: https://experience-time-scaling.github.io/
summary: "冻结基础视觉语言模型，把并行任务练习转化为可执行技能和经验，再用整任务练习修补子任务交接。"
sources:
  - ../../sources/sites/experience-time-scaling.md
original:
  - ../../sources/sites/experience-time-scaling.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/embodied-agent-benchmarking.md
  - ../concepts/recursive-self-improvement.md
---

# 经验时间扩展：冻结权重、练习机器人技能 | Experience-time Scaling and the Dawn of Post-weight Robotics

## 一句话定义

不把练习经验更新到模型权重里，而是让智能体把可重复使用的经验写成技能代码和文字笔记，留给下一轮执行。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLM | Vision-Language Model | 提供视觉推理与代码生成的基础模型 |
| RL | Reinforcement Learning | 本报告指以交互反馈改进技能，不是对基础模型做梯度更新 |
| SR | Success Rate | 成功率；此报告不同结果采用的聚合口径需要分别核对 |

## 为什么重要

一次任务内多想几轮只能改善当前执行；把成功方案写成可调用技能，后续回合才有机会复用。这个方法的成本不消失，而是从模型权重训练转到交互试错、推理和技能维护。

## 核心原理

1. **通用技能预训练**：内层智能体在各回合读取同一版只读工具库，必要时临时写程序。外层智能体跨回合比较轨迹，将可复用方案整理为工具和记录，再交给下一轮。
2. **子任务练习**：根据可验证的阶段目标分别练习，由外层智能体维护模块与经验。技能公开可调物理参数，不把所有场景写成同一固定宏。
3. **整任务巩固**：从正常初始条件串起各阶段，重点修补实际交接中的物体位置偏差和失败恢复，而不是只从干净的阶段起点测成功。

```mermaid
flowchart LR
  A["冻结模型和只读技能库"] --> B["并行执行并记录结果"]
  B --> C["外层筛选、改写和版本化技能"]
  C --> A
  C --> D["分阶段练习"]
  D --> E["正常初始条件下整任务练习"]
  E --> F["评测、修补交接和沉淀技能"]
```

## 评测与证据

- 作者报告在 54 个未见 RoboDojo 任务变体上，预训练技能第一次更新 **38.9% → 57.5%**，第三次达 **68.9%** 后趋于饱和。
- 固定 Astra 6.0 high，从 **68.9% 到 81.1%** 的整任务结果，比宣传页跨版本比较更适合判断技能练习的贡献。只练阶段后直接串联为 **66.4%**，比起点还低，说明正常交接的误差要单独练。
- 最终 **99.26%** 为 Astra 6.3 xhigh 配合最终技能库的作者报告。无技能库的 6.3 xhigh 为 85.6%。报告脚注分别说明五维等权平均与最终评测的逐回合整体成功率；不能把 **22.5% → 99.26%** 写成同一模型、同一汇总口径的严格消融。
- 报告称整个工作累计约 **250 亿 token、400 万条机器人动作**，不是单次评测成本，也不是 400 万次独立真机试验。

## 与其他工作对比

与测试时多采样不同，这里优化的是跨回合保留的程序。与常规模型 RL 不同，更新对象是技能库与编排。报告的个别实体机器人案例、基准汇总和示例回放属于不同证据，不相互替代。

## 工程实践

做复现对照时固定基础模型版本、技能库版本、预算和留出任务。分别测从标准阶段起点与真实上一阶段结尾继续时的成功率，另记录实际用时、恢复、动作数和推理用量。

## 局限与风险

数据来自作者网站自报，不把 99.26% 当成开放场景真机成功率或独立榜单成绩。未确认可运行的完整训练仓与技能库；上图是报告方法流程，并非源码时序。未运行仿真或真机。

## 关联页面

- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [递归自我改进](../concepts/recursive-self-improvement.md)

## 参考来源

- [技术报告归档](../../sources/sites/experience-time-scaling.md)

## 推荐继续阅读

- [两阶段经验练习](https://experience-time-scaling.github.io/#two-phase-experience-time-rl)
- [消融：只练子任务为什么不够](https://experience-time-scaling.github.io/#where-the-gains-from-rl-come-from)
