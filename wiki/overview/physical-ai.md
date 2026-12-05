---
type: overview
tags: [physical-ai, embodied-ai, robotics, world-models]
status: complete
updated: 2026-12-03
summary: "从感知、决策、执行到反馈理解 Physical AI；区分快速控制、任务恢复与部署后迭代，并用真实任务验收闭环。"
related:
  - ../concepts/world-action-models.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ./robot-world-models-action-consequence-technology-map.md
  - ../entities/core-matter-state-of-physical-ai-2026.md
original:
  - ../../sources/sites/nvidia-physical-ai-glossary.md
  - ../../sources/sites/core-matter-state-of-physical-ai-2026.md
sources:
  - ../../sources/sites/nvidia-physical-ai-glossary.md
  - ../../sources/sites/core-matter-state-of-physical-ai-2026.md
  - ../../sources/papers/physical_ai_concepts_techniques_challenges_arxiv_2610_27045.md
---

# Physical AI（物理智能）｜Physical AI: From Model Outputs to Physical Outcomes

## 一句话定义

Physical AI 是让人工系统根据对物理环境的观测做决定、通过物理接口采取动作，并利用动作反馈调整行为；核心证据是实际效果，而不只是模型输出。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CPS | Cyber-Physical System | 计算、通信与物理过程耦合的系统 |
| VLA | Vision-Language-Action | 根据视觉和语言条件生成动作的一类策略 |
| WAM | World Action Model | 将世界状态预测与动作生成关联建模 |
| RFM | Robot Foundation Model | 面向机器人任务的一类基础模型 |
| Sim2Real | Simulation to Real | 将仿真中的策略或结论迁移到真实系统 |
| AGI | Artificial General Intelligence | 更通用的能力目标，不等于现有的实用闭环 |

## 为什么重要

同一条移动命令可能因延迟、接触、动力学或执行器限制而产生不同结果。只看识别准确率、动作预测误差或仿真成功率，无法判断系统在真实工位能否持续工作、何时需要干预、失败能否安全收尾。总览以 [NVIDIA 官方生命周期说明](../../sources/sites/nvidia-physical-ai-glossary.md)和 [Core Matter 现场部署追踪](../../sources/sites/core-matter-state-of-physical-ai-2026.md)为依据：前者解释怎么开发，后者提供部署阶段的观察，不替代独立技术验证。

## 核心原理

**快环在物理世界闭合，慢环用现场证据改系统。** 传感器观测环境和机器自身，控制器把目标约束成动作，执行结果回到状态估计；任务层判断是否继续、重试、转交或停止；更慢的工程迭代用日志改数据、仿真、策略或系统接口，再验证后部署。慢环不要求机器人在线更新模型权重。

```mermaid
flowchart LR
  W["物理环境和机器状态"] --> P["感知与状态估计"]
  P --> D["任务决策和约束检查"]
  D --> C["实时控制与执行"]
  C --> W
  P --> V["检查实际结果与异常"]
  V --> D
  V --> L["运行证据与失败日志"]
  L --> S["数据、训练、仿真与验证"]
  S -.-> D
```

### 技术版图与部署接口

| 组成 | 解决的问题 | 必须核对的接口 |
|---|---|---|
| 感知与状态估计 | 从有噪、可能过期的传感数据判断机器人与环境状态 | 时间戳、标定、观测失效与不确定性 |
| 世界建模、任务策略与规划 | 估计干预后果、选择动作和任务步骤 | 假设或适用域、动作语义、超时及回退 |
| 实时控制与执行 | 将命令变为实际运动或接触 | 执行周期、饱和、接触或停止反馈 |
| 数据、仿真与验证 | 产生或覆盖真实不易采到的条件，诊断与改善策略 | 随机化范围、场景覆盖、仿真和现场差异 |

[NVIDIA 三计算框架](../../sources/sites/nvidia-physical-ai-glossary.md)把职责分为训练/微调、仿真/验证、真实机器运行。这是开发和部署的职责划分，不是三个必须分开的物理设备，也不等于上图的运行时控制回路。

### 概念边界

以下沿用 [Zhang 等专著 §1.2–1.3](https://arxiv.org/html/2610.27045v1#S1.SS2) 的工作性区分，而非通用定义：

| 概念 | 如何区分 |
|---|---|
| 数字 AI | 文本或视频生成可以是组件，但单独生成内容不产生可验证的物理干预。 |
| 具身 AI | 强调身体怎样约束感知和动作，也包括模拟具身智能体；Physical AI 在这里强调真实作用与反馈，也可以由分布式设备实现。 |
| 信息物理系统（CPS） | 描述计算和物理过程的集成；Physical AI 描述该系统用观测、推断或适应作物理干预的能力，并非所有有反馈的控制器都展示了高级自主性。 |
| 数字孪生、世界模型 | 前者关联特定实体或过程并更新数字表征，后者用于推演世界变化；两者可以支持仿真或规划，但不等于能执行和验收任务的完整系统。 |

## 工程实践：怎样判断真的能部署

1. **定义工况和边界。** 固定工件、任务和允许变化，写清接触限制、超时、人工介入与停机判据。
2. **分开记计划、命令和物理结果。** 例如搬运任务同时记规划放置位姿、发送动作和真实放置误差，以及人工复位、重试和周期时间。仿真回放、受控真机、一段现场运行应分别记分。
3. **先验证能否长时间工作，再验证能否搬到下一处。** 原报告 p.13 在其 25 个有日期的具名项目中列出 6 个常态使用、3 个扩张或续约；这是发布方样本的状态分类，不是行业部署比例。p.43–44 还把任务代价、人工干预和跨站点复用分开。验收至少保留成功/失败数、每小时干预、周期分布、故障恢复与地点变化。

## 局限与风险

- 术语页是 NVIDIA 对自身开发方法的说明；产业报告是发布方的追踪样本。两者都不能替任何给定设备承诺安全、实时性或泛化。
- 388 页专著只核对了总览所引用的定义、闭环与评测段落和章节导航，没有标为全文通读；各领域的证明和实验仍需回到相应一手材料。
- 仿真有诊断和覆盖价值，但不能替代真机对照、线上监控或现场安全验收。

## 关联页面

- [World Action Models](../concepts/world-action-models.md) 与[机器人世界模型技术地图](robot-world-models-action-consequence-technology-map.md)：动作后果如何进入预测和规划。
- [Sim2Real](../concepts/sim2real.md) 与 [Reinforcement Learning](../methods/reinforcement-learning.md)：怎么建立训练和物理验证的对应。
- [State of Physical AI 2026](../entities/core-matter-state-of-physical-ai-2026.md)：产业证据、部署口径及其限制。

## 参考来源

- [NVIDIA：Physical AI 官方说明全文归档](../../sources/sites/nvidia-physical-ai-glossary.md)
- [Core Matter：State of Physical AI 2026 公开阅读版归档](../../sources/sites/core-matter-state-of-physical-ai-2026.md)
- [Physical AI: Concepts, Techniques, and Challenges：定义、闭环和评估章节核查](../../sources/papers/physical_ai_concepts_techniques_challenges_arxiv_2610_27045.md)

## 推荐继续阅读

- 看 [NVIDIA 原文](https://www.nvidia.com/en-us/glossary/generative-physical-ai/) 的三个开发阶段，再用[专著 §11.1](https://arxiv.org/html/2610.27045v1#S11.SS1) 区分策略输出、实际动作和物理结果。
- 看 [Core Matter 报告](https://stateofphysical.ai/reports/state-of-physical-ai-2026/explore) p.13、43–44，练习区分演示、试点、常态部署和可跨地点复用的证据。

## 机器人研究议程

- [机器人领域不断演进的重大挑战（Science Robotics 2026）](../entities/paper-evolving-grand-challenges-of-robotics.md)：从基础科学、使能技术与应用约束看物理 AI 与机器人系统。
