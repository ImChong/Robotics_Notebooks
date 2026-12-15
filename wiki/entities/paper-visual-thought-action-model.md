---
type: entity
project_id: visual-thought-action-model
tags: [paper, robotics]
status: complete
updated: 2026-12-15
arxiv: "2612.19032"
summary: "让视频专家规划较长的视觉事件，再把视觉计划压成高频控制可复用的动作记忆。"
project: https://visual-thought-action-model.github.io/
sources:
  - ../../sources/papers/visual-thought-action-model-arxiv-2612-19032.md
original:
  - ../../sources/papers/visual-thought-action-model-arxiv-2612-19032.md
related:
  - ../concepts/world-action-models.md
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/manipulation.md
---

# VTA：用视觉想象指导闭环操作 | Visual Thought Action Model: Grounding Video Foundation Models for Generalizable Robot Manipulation

## 一句话定义

让视频专家规划较长的视觉事件，再把视觉计划压成高频控制可复用的动作记忆。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| IDM | Inverse Dynamics Model | 将视觉计划编译为动作表征 |

## 为什么重要

仅靠回放视觉想象无法应对新观测；仅用高频动作策略则不具备同样的长时序视频先验。

## 核心原理

先划分语义子任务并生成视觉事件，再通过逆动力学编译动作记忆；闭环动作专家结合实时观测消费这份记忆，规划速率与控制速率分开。

```mermaid
flowchart LR
  A["语义子任务"] --> B
  B["想象视觉事件"] --> C
  C["逆动力学编译动作记忆"] --> D
  D["反馈式动作专家执行"]
```

## 评测与证据

83.8% RoboTwin Clean2Random；五项未见真机任务报告 81%，直接控制对照 84%，平均用时约 25 秒对 15 分钟。视频专家用约 20 小时目标具身适配数据。

## 与其他工作对比

将视觉指令跟随、可执行性和任务完成分开评估，不把选对画面当成会做动作。

## 工程实践

留下计划视频、动作执行时间和末端偏差，回查失败到底是规划偏了还是跟踪没做成。

本次为论文核对，未验证可运行实现。

## 局限与风险

作者在倒水例中观察到视频遵循指令却完成不了动作，RL 也没有解决该例。

## 结论

视频计划是闭环策略的输入，不是闭环控制本身。

## 关联页面

- [世界动作模型](../concepts/world-action-models.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/visual-thought-action-model-arxiv-2612-19032.md)

## 推荐继续阅读

- [论文正文](https://arxiv.org/html/2612.19032v1)
- [作者项目页](https://visual-thought-action-model.github.io/)
