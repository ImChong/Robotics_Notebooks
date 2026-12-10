---
type: entity
project_id: robot-learning-decade-of-interaction
tags: [paper, robot-learning, embodied-ai, human-robot-interaction, stanford, berkeley, ut-austin]
status: complete
updated: 2026-12-10
venue: "Science Robotics 11(121), Viewpoint"
summary: "从直接感知—行动与主动内部建模两条脉络回顾机器人学习，提出可引导、可探询、可修正和可迁移的交互议程。"
original: ../../sources/papers/robot_learning_interaction_science_robotics_aej9312.md
sources:
  - ../../sources/papers/robot_learning_interaction_science_robotics_aej9312.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-vabar-variational-automation-benchmark.md
  - ./paper-evolving-grand-challenges-of-robotics.md
doi: 10.1126/scirobotics.aej9312
---

# 机器人学习：从行动十年到交互十年｜Robot learning: From the decade of action to the decade of interaction

## 一句话定义

这篇 Viewpoint 主张在“机器人会做”的基础上，增加运行中的知识交换：人或其他机器人能问清它为何这样做、临时改变它的做法、让修正保留到下次，并把技能交给同伴。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 通过机器人试错或仿真数据学习策略 |
| IL | Imitation Learning | 从人的示范得到感知和动作之间的映射 |
| POMDP | Partially Observable Markov Decision Process | 用信念状态处理不可完全观察的世界 |
| VLA | Vision–Language–Action | 作者讨论的规模化感知到动作路线之一 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 佐治亚理工学院、得克萨斯大学奥斯汀分校、斯坦福大学、达姆施塔特工业大学、加州大学伯克利分校、密歇根大学安娜堡分校 |
| 类型 | Science Robotics 十周年期的 Viewpoint，非算法论文或新基准 |

文章把两个常被混用的闭环分开：机器人自己感知、行动并收集经验是一层；人、其他机器人或智能体**共享对技能的理解和修正**是另一层。后一层不是把遥控和触觉反射改个名字，也不是要求放弃前者。这一划分对应[机器人运行框架](../methods/robot-agent-harness.md)与[具身评测](../methods/embodied-agent-benchmarking.md)的接口设计问题。

## 核心原理与思想脉络

- **Gibson 式：直接从环境线索到行动。** 早期的反应式控制和借本体柔顺性完成接触，与后来从示范或试错学出的直接策略，在作者叙述中同属这条路线。不同数据通路的约束不同：真人示范耗人时，现实试错耗机器人时，仿真训练耗计算预算及建模工作。
- **Helmholtz 式：根据感知推断内部模型。** 从显式任务和运动规划，到主动观察、触探和基于信念的行动，再到从数据学习动力学。重点不是模型越大越好，而是要能采取动作验证并更新对世界的判断。
- **两者可以叠加。** 例如训练阶段借显式物理仿真，部署仍用直接输出动作的策略。作者建议把跨主体的信息交换放到两条路线之上，而不是用其中一条替代另一条。

```mermaid
flowchart LR
    S["感知与状态"] --> G["直接策略"]
    S --> H["内部表征与主动探查"]
    G --> A["执行与物理反馈"]
    H --> A
    A --> S
    A --> I["运行中交换目标、纠正或技能"]
    I --> H
    I --> G
```

上图是根据原文两条脉络与图 1 重画的概念图，不是执行架构或源码时序。

## 工程实践

可以用同一工位做四步验收：先测长时间运行和人工介入，再注入可描述的失败；给一次修正后换新样件，最后在不同本体上复测。这里是依据文章议程提出的工程读法，并非作者已执行的实验或统一标准。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 对比：指令执行与能力交互

| 操作 | 要区分的能力 |
|---|---|
| 引导 | 任务中途给新目标或修正，机器人能否当场改走另一条路径 |
| 探询 | 能否报告观察、预期和不确定性，并知道何时请求帮助 |
| 修正 | 少量示范或反馈是否能在当前任务生效，并在后续任务保留 |
| 迁移 | 技能在另一种本体上仍有多少可用，是否需要从头收数重训 |

作者借折毛巾说明差别：完成一条命令不等于能解释失败、学会改抓一角并把这项修正交给另一台机器人。

## 评测启示

这篇文章没有提供新的实验成绩。其评测建议从少量试次的成功率扩展到持续运行表现，包括节拍、吞吐、成本和自恢复；另外单独考察纠正多少次才能保留、置信判断是否靠谱、换本体后技能保留多少。对照时保留“同任务内换物体或布置”与真正新任务的区别，两者不能用同一分数概括。

作者还把同一任务在物体、姿态、布置和光照变化下可靠运行称为变体自动化，区别于固定布置的自动化；更复杂的灵巧操作另有接触、滑动、力控和仿真保真度瓶颈。

## 结论

将技能训练得更准与将技能做成可检查、可修正和可移交的能力，是两个验收目标。不把观点文章当性能对照，也不把“同任务泛化”当任意新任务通用。

## 局限与风险

两条思想史是作者用来解释技术取舍的视角，边界会重叠。灵巧手、接触控制、记忆与在线适应都不是单靠换接口就能解决。文中没有随附新模型、源码、权重或数据；也没有证明跨本体交互一定可在不更新参数的情况下完成。

## 关联页面

- [机器人运行框架](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [变体自动化基准 VABAR](./paper-vabar-variational-automation-benchmark.md)：作为站内延伸读物，不是本文公布的新基准。

## 参考来源

- [Science Robotics 原文与核对归档](../../sources/papers/robot_learning_interaction_science_robotics_aej9312.md)

## 推荐继续阅读

- [同刊：机器人领域不断演进的重大挑战](./paper-evolving-grand-challenges-of-robotics.md)
