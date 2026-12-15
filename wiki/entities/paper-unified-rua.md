---
type: entity
project_id: unified-rua
tags: [paper, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "不再用长串坐标文本来表达密集动作，同时保留对话和工具路由。"
arxiv: "2612.16356"
original: ../../sources/papers/paper-unified-rua.md
sources:
  - ../../sources/papers/paper-unified-rua.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# Unified-RUA：在同一模型里解码文本和连续轨迹 | Unified-RUA: Unifying Multimodal Reasoning and Continuous Trajectory Generation in a Robot-Use Agent

## 一句话定义

不再用长串坐标文本来表达密集动作，同时保留对话和工具路由。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

不再用长串坐标文本来表达密集动作，同时保留对话和工具路由。

## 核心原理

多模态输入 → 首 token 选择推理或动作 → 专用动作子词表并行预测轨迹系数 → 还原并执行轨迹块。

```mermaid
flowchart LR
  N0["多模态输入"] --> N1
  N1["首 token 选择推理或动作"] --> N2
  N2["专用动作子词表并行预测轨迹系数"] --> N3
  N3["还原并执行轨迹块。"]
```

## 评测

原文报告域内 SFT 后 LIBERO 2,000 回合 95.4%；单张 RTX PRO 6000 整回合策略 API 的平均单块延迟 204.2 ms。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

不是整回合耗时也不是执行器闭环延迟；62 个未见桌面试次是 MuJoCo，不能当真机。未核实公开实现。

## 结论

原文报告域内 SFT 后 LIBERO 2,000 回合 95.4%；单张 RTX PRO 6000 整回合策略 API 的平均单块延迟 204.2 ms。 不是整回合耗时也不是执行器闭环延迟；62 个未见桌面试次是 MuJoCo，不能当真机。未核实公开实现。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://arxiv.org/abs/2612.16356v1)
- [核对记录](../../sources/papers/paper-unified-rua.md)

## 推荐继续阅读

先看[一手材料](https://arxiv.org/abs/2612.16356v1)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
