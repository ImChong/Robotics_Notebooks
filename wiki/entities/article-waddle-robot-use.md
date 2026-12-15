---
type: entity
project_id: waddle-labs-robot-use
tags: [article, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "代表前沿智能体以机器人接口与已有技能为工具的早期示范。"
project: https://www.waddlelabs.ai/research/introducing-waddle
original: ../../sources/sites/waddle-labs-robot-use.md
sources:
  - ../../sources/sites/waddle-labs-robot-use.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# Waddle：用通用智能体连接机器人接口 | Introducing Waddle: Agents That Control Robots

## 一句话定义

代表前沿智能体以机器人接口与已有技能为工具的早期示范。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

代表前沿智能体以机器人接口与已有技能为工具的早期示范。

## 核心原理

图像与任务 → 智能体选择或编写程序 → 机器人接口执行 → 反馈。

```mermaid
flowchart LR
  N0["图像与任务"] --> N1
  N1["智能体选择或编写程序"] --> N2
  N2["机器人接口执行"] --> N3
  N3["反馈。"]
```

## 评测

作者发布的插接、折叠等演示用于展示能力范围。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

未见同协议的数值成功率；精选演示不能代表批量性能、实时性或安全。

## 结论

作者发布的插接、折叠等演示用于展示能力范围。 未见同协议的数值成功率；精选演示不能代表批量性能、实时性或安全。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://www.waddlelabs.ai/research/introducing-waddle)
- [核对记录](../../sources/sites/waddle-labs-robot-use.md)

## 推荐继续阅读

先看[一手材料](https://www.waddlelabs.ai/research/introducing-waddle)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
