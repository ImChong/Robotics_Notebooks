---
type: entity
project_id: paw-agentic-robotics-fable
project: https://pokeandwiggle.com/blog/agentic-robotics
tags: [poke-and-wiggle, robotics, evaluation, technical-blog]
status: complete
updated: 2026-12-01
summary: "Poke & Wiggle 在同一真机布局上比较 Agent 编写并迭代的 Python 技能与端到端策略，分别考察成功、泛化、恢复、耗时和成本。"
original:
  - ../../sources/blogs/paw-agentic-robotics-fable.md
sources:
  - ../../sources/blogs/paw-agentic-robotics-fable.md
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../methods/agentic-manipulation-policies.md
  - ../methods/agent-planning-feedback.md
---
# Chapter 3: An Agentic Robotics Fable · 代码技能与端到端策略

## 一句话定义

Poke & Wiggle 在同一真机布局上比较 Agent 编写并迭代的 Python 技能与端到端策略，分别考察成功、泛化、恢复、耗时和成本。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 文章中的视觉语言动作策略类别 |
| OOD | Out of Distribution | 超出示范位姿覆盖的测试布局 |
| SR | Success Rate | 完成任务的真机回合比例 |
| WAM | World-Action Model | 作者建议可作为 Agent 技能的一类模型 |

## 为什么重要

Agent 在执行前把技能编成代码，在抓取失败、连接失败等分支检查场景并尝试恢复；这种机制可以与端到端策略在同场景比较成功率、周期时间和失败后行为，而不是只看能否完成一次演示。

## 核心原理

- 代码路线读 10 条带步骤标签的遥操作示范，同时获得技能库、运动规划器和任务模拟器；最多做 30 次模拟练习和 10 次实机练习来修改 Python。定版后同一配置按三种布局各跑 30 次，每模型每任务 90 次，十任务 900 次，由人评分。
- 作者报告代码技能在 8/10 项任务胜过用 300 条示范训练的端到端策略；Fable 5.2 总体 65% 成功，最佳端到端 Rho D300 为 37%。外推布局 Fable 52%，Rho D300 从名义 53% 降到 13%。不能将其解读成只有示范量这一项不同。
- 名义布局的成功回合中，遥操平均 47 秒，D300 端到端组均值 46 秒，五个较强 Agent 为 124–177 秒。各 Agent 成功覆盖的任务不同。紧配合装箱、连续接触开锁等任务中，端到端更有优势。
- 同一 Astra 模型的直接控制与技能对照中，直接控制约每回合 12 次模型请求，技能路径约 1 次；倒螺丝的成功示例约从 11 分钟缩到 1 分钟。比较只在该小组任务进行，不是所有任务的倍数。

```mermaid
flowchart LR
    A["十条示范、模拟器与技能库"] --> B["编写 Python 技能"]
    B --> C["练习：先模拟，后真机"]
    C --> D{"失败信号能否定位"}
    D -->|可定位| B
    D -->|定版| E["三组布局独立真机评测"]
    E --> F["人工标注成功、进度、恢复与耗时"]
```

## 具体案例与指标口径

- Fable 5.2 有 88% 的步骤首次成功，并修复 27% 的失败子任务。文中的 87% 泛化保留是对名义成功率高于 20% 的任务求外推／名义 SR 比值的中位数，不是外推 SR；其最终整体 SR 仍是 65%。
- DC 插头演示通常把两端都提到空中相接；Fable 则固定桌面一端，再移动另一端插合。原文还记录了 Fable 在 9/10 项任务自建轻量替身工位调试全套技能，不应与平台模拟练习次数混算。
- 自评有缺失。六模型有自评且经人工评分的样本中，226 回合被软件判为完成但人工判失败；这个数不能以六模型所有定版回合作分母。

## 工程实践

用 [智能体式操作策略](../methods/agentic-manipulation-policies.md) 分离上层决策与连续控制，用 [规划与反馈](../methods/agent-planning-feedback.md) 定义可观测失败及有界恢复。单独报告总体 SR、外推 SR、子任务恢复、成功耗时及动作失败；记录自评缺失，不能把有 verdict 的子集准确率套到所有回合。文章公开逐技能可视化示例，未确认完整 harness 或检查点公开，不画未核实的源码调用时序。

### 源码运行时序图

**不适用**：Poke & Wiggle 系列实机对照评测博客归纳（仅披露评测设定与结论，未公开发布完整实验控制源码）。

## 局限与风险

前置技能和规划器、额外真机试错、API 观测和执行栈本身都有成本。文中 Agent 成本是模型 token，端到端是 GPU 小时折算，不含共同的人力、工位与工程成本，不能直接解释成整套部署同价。机器人、任务、评测窗口都来自该农场，不能直接外推到工业节拍、安全等级或其他本体。

## 关联页面

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 在策略执行与真实世界泛化/恢复成本口径中对照代码技能与端到端策略。
- [智能体式操作策略](../methods/agentic-manipulation-policies.md)
- [规划与反馈](../methods/agent-planning-feedback.md)
- [第 1 章：配对真机评测](paw-reality-check.md) · [第 2 章：真机复现基础设施](paw-agent-native-cern.md)

## 参考来源

- [第 3 章官方原文、结果与指标定义](../../sources/blogs/paw-agentic-robotics-fable.md)

## 推荐继续阅读

- [官方真机评测入口](https://pokeandwiggle.com/leaderboard)
