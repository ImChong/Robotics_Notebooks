---
type: entity
project_id: unicraft
tags: [paper, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "先统一坐标、单位与末端工具定义，技能不必为每台机器人重写运动学接口。"
arxiv: "2611.26376"
original: ../../sources/papers/paper-unicraft.md
sources:
  - ../../sources/papers/paper-unicraft.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# UniCraft：用几何约定对齐跨本体技能 | Alignment Drives Reuse: Learning Generalizable Robot-Use Agents from Heterogeneous Experience

## 一句话定义

先统一坐标、单位与末端工具定义，技能不必为每台机器人重写运动学接口。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

先统一坐标、单位与末端工具定义，技能不必为每台机器人重写运动学接口。

## 核心原理

各环境观测 → 回合局部坐标与统一任务结构 → 技能与编排 → 本体适配器执行并反馈。

```mermaid
flowchart LR
  N0["各环境观测"] --> N1
  N1["回合局部坐标与统一任务结构"] --> N2
  N2["技能与编排"] --> N3
  N3["本体适配器执行并反馈。"]
```

## 评测

表 4 的 RoboDojo 零样本为 115/210（54.8%），只用固定布局 0。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

不是全布局 RoboDojo 排行榜分数；冻结技能库与接口适配的贡献不可混写。未核实公开实现。

## 结论

表 4 的 RoboDojo 零样本为 115/210（54.8%），只用固定布局 0。 不是全布局 RoboDojo 排行榜分数；冻结技能库与接口适配的贡献不可混写。未核实公开实现。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://arxiv.org/abs/2611.26376v1)
- [核对记录](../../sources/papers/paper-unicraft.md)

## 推荐继续阅读

先看[一手材料](https://arxiv.org/abs/2611.26376v1)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
