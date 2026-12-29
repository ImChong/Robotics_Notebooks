---
title: "Skill（机器人技能）"
type: concept
tags: [reinforcement-learning, skill-learning, temporal-abstraction, hierarchical, manipulation]
topic: [reinforcement-learning]
status: complete
updated: 2026-12-29
summary: "可由上层选择并跨控制步运行的机器人行为，调用时检查启动条件，执行后依据可观测效果决定如何交接。"
related:
  - ../methods/hierarchical-reinforcement-learning.md
  - ../methods/action-chunking.md
  - ../methods/agent-skill-packaging.md
  - ../entities/paper-effect-driven-skill-abstractions.md
  - ../entities/paper-dex-s0.md
  - ../entities/paper-gap-graph-as-policy.md
original:
  - ../../sources/papers/generalized_value_functions_gvf_primary_refs.md
  - ../../sources/papers/effect-driven-skill-abstractions_arxiv_2611_33229.md
  - ../../sources/papers/dex_s0_arxiv_2611_38281.md
  - ../../sources/papers/gap_arxiv_2607_05369_full_reading_2026_11_15.md
  - ../../sources/sites/method-agent-skill-packaging-primary-20261126.md
---

# Skill（机器人技能）

## 一句话定义

机器人技能是可在不同任务中调用的一段行为，例如抓取或放置。上层选择技能和目标，底层生成连续的控制动作，并依据观察到的状态决定何时结束、完成了什么。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 可用于学习技能内部策略或技能选择策略 |
| HRL | Hierarchical Reinforcement Learning | 用不同层分别选择技能和生成底层动作 |
| MDP | Markov Decision Process | 描述底层状态、动作及其逐步转移 |
| SMDP | Semi-Markov Decision Process | 描述持续时间可变的技能级决策 |

## 为什么重要

在抓取、搬运、放置这样的长任务里，上层可以依据物体状态选择下一步，底层则在多个控制步内处理轨迹与接触。把技能的启动范围和结束效果写清楚，也能把失败定位到选错技能、执行失败或两个技能交接不上。

## 核心原理

### 启动、执行与终止

在经典 Options 框架中，一个 option $o$ 由启动集合 $I_o$、内部策略 $\pi_o$ 和终止规则 $\beta_o$ 组成。状态属于 $I_o$ 时，上层可以选用它。内部策略逐步选动作，终止规则在状态转移后决定是否继续。给定底层 MDP 和一组选项，若上层每次选一个 option 并运行到终止，则技能级决策可用 SMDP 描述，单次持续时间可以变化。

```mermaid
flowchart LR
  H["上层选择技能及目标"] --> I{"可以启动？"}
  I -->|"可以"| P["底层按当前观测生成动作"]
  I -->|"条件不足"| R["返回阻塞原因"]
  P --> F["取得执行反馈"]
  F --> T{"满足终止条件？"}
  T -->|"继续"| P
  T -->|"结束"| V["核验效果并返回结束原因"]
  R --> H
  V --> H
```

### 和相邻术语的关系

| 术语 | 表示什么 | 调用或验收时关注什么 |
|---|---|---|
| 机器人技能 | 实现某种任务效果的一段行为 | 从什么状态能启动，如何执行，结束后物体或机器人发生了什么变化 |
| [动作块](../methods/action-chunking.md) | 一次推理给出多个未来控制步的动作 | 计划多长、实际执行多长、何时重新观测和推理 |
| 技能标签或技能码 | 提供给控制器的名称、索引或学习得到的表示 | 同一标签在不同起点触发哪些行为，状态效果能否分辨 |
| [Agent Skills](../methods/agent-skill-packaging.md) | 供智能体加载的工作流指引及可选资源，以 `SKILL.md` 为入口 | 何时加载、怎样调用工具，以及怎样检查工作流结果 |

## 工程实践

- **先定义交接状态。** 以抓取后放置为例，抓取技能要求目标已定位且可达，输出末端和夹爪动作。结束时用观测确认物体是否被抬起并保持抓持。上层据此决定能否启动放置，并单独记录超时、滑落和执行异常。
- **分开评估选择、执行和串联。** 在留出的起点统计技能的成功率、结束原因和耗时。再用前一技能实际到达的状态启动后一技能，比较串联成功率与独立评测结果，定位交接问题。
- **核对技能码如何接到控制器。** [Effect-Driven Skill Abstractions](../entities/paper-effect-driven-skill-abstractions.md) 用预测到的状态变化区分技能码，由底层控制器在每一步读取当前观测并生成动作。[Dex-S0](../entities/paper-dex-s0.md) 把 `grasp` 等语义标签与粗略腕部路径、局部深度和本体观测一起送入控制器。[GaP](../entities/paper-gap-graph-as-policy.md) 则用带输入输出类型的可执行节点及控制边组织后续步骤。

## 局限与风险

- 技能的可用范围随工作空间、传感器和机器人本体变化。替换平台或工具时，应重测启动条件与后续任务所需的结束状态。
- 固定时长的技能可能在子目标完成前就退出。成功、失败、超时和外部中断应有可区分的回执，以便上层做相应处理。
- 独立技能评测使用的初态可能比实际交接更理想。还要观察前一个技能引入的位姿误差、物体状态变化和未见起点。

## 关联页面

- [分层强化学习](../methods/hierarchical-reinforcement-learning.md) — 学习技能选择和底层执行策略。
- [动作块](../methods/action-chunking.md) — 将多个控制步的动作作为一次推理输出。
- [Agent Skills 封装](../methods/agent-skill-packaging.md) — 代理如何组织并加载工作流指引。
- [Effect-Driven Skill Abstractions](../entities/paper-effect-driven-skill-abstractions.md) — 用状态效果划分离线技能。
- [Dex-S0](../entities/paper-dex-s0.md) — 以技能名、粗轨迹和局部观测驱动执行。
- [GaP](../entities/paper-gap-graph-as-policy.md) — 通过数据边和控制边组合可执行节点。

## 参考来源

- [Sutton、Precup 与 Singh，Options 框架核读归档](../../sources/papers/generalized_value_functions_gvf_primary_refs.md) — 归档第 1 节覆盖启动集合、内部策略和终止规则。
- [Effect-Driven Skill Abstractions v1 归档](../../sources/papers/effect-driven-skill-abstractions_arxiv_2611_33229.md) — 用预测状态效果定义技能码。
- [Dex-S0 v1 归档](../../sources/papers/dex_s0_arxiv_2611_38281.md) — 语义技能标签、腕部路径和底层观测接口。
- [GaP v1 全文归档](../../sources/papers/gap_arxiv_2607_05369_full_reading_2026_11_15.md) — 可执行节点与技能组合。
- [Agent Skills 规范核读归档](../../sources/sites/method-agent-skill-packaging-primary-20261126.md) — 技能目录与 `SKILL.md` 结构。

## 推荐继续阅读

- [Between MDPs and Semi-MDPs](https://www.sciencedirect.com/science/article/pii/S0004370299000521) — 第 2、3 节定义 options 与技能级决策。
- [Agent Skills Specification](https://agentskills.io/specification) — 代理工作流技能的文件格式及加载方式。
