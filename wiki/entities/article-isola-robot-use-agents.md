---
type: entity
project_id: article-isola-robot-use-agents
tags: [article, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "把机器人视作模型可操作的工具，给后来分散的演示与系统研究提供了讨论入口。"
original: ../../sources/blogs/article-isola-robot-use-agents.md
sources:
  - ../../sources/blogs/article-isola-robot-use-agents.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# Phillip Isola：机器人使用智能体 | Robot-use agents

## 一句话定义

把机器人视作模型可操作的工具，给后来分散的演示与系统研究提供了讨论入口。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

把机器人视作模型可操作的工具，给后来分散的演示与系统研究提供了讨论入口。

## 核心原理

电脑使用类比 → 机器人接口 → 现有示例 → 性能与安全边界。

```mermaid
flowchart LR
  N0["电脑使用类比"] --> N1
  N1["机器人接口"] --> N2
  N2["现有示例"] --> N3
  N3["性能与安全边界。"]
```

## 评测

原文串起 Embody、Waddle 和 Robocurve，不是新的训练或评测报告。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

命名与范式讨论不提供统一指标，不能据此判定所有后续系统共享同一个动作协议。

## 结论

原文串起 Embody、Waddle 和 Robocurve，不是新的训练或评测报告。 命名与范式讨论不提供统一指标，不能据此判定所有后续系统共享同一个动作协议。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html)
- [核对记录](../../sources/blogs/article-isola-robot-use-agents.md)

## 推荐继续阅读

先看[一手材料](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
