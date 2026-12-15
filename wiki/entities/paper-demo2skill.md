---
type: entity
project_id: demo2skill
tags: [paper, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "把视频转成可编辑场景与可验证的交互；一段人类示范可以为不同机器人手重新指定腕和指尖。"
arxiv: "2611.39453"
project: https://orangerangeangenge.github.io/Demo2Skill/
code: https://github.com/OrangeRangeAngeNge/Demo2Skill
repository_owner: OrangeRangeAngeNge
original: ../../sources/papers/paper-demo2skill.md
sources:
  - ../../sources/papers/paper-demo2skill.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# Demo2Skill：把第一视角演示转成灵巧技能 | Demo2Skill: Equipping Robo-Use Agents with Dexterous Skills through Demonstration and Simulation

## 一句话定义

把视频转成可编辑场景与可验证的交互；一段人类示范可以为不同机器人手重新指定腕和指尖。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

把视频转成可编辑场景与可验证的交互；一段人类示范可以为不同机器人手重新指定腕和指尖。

## 核心原理

单目视频 → 场景重建及交互检查 → 分段手轨迹迁移与接触修正 → 导出验证过的轨迹或调用技能。

```mermaid
flowchart LR
  N0["单目视频"] --> N1
  N1["场景重建及交互检查"] --> N2
  N2["分段手轨迹迁移与接触修正"] --> N3
  N3["导出验证过的轨迹或调用技能。"]
```

## 源码运行时序图

静态核对[入口](https://github.com/OrangeRangeAngeNge/Demo2Skill/blob/08643e8231b6bc85db600afa535d0ca34abff163/src/ego2skill/pipeline.py)；未运行。

```mermaid
sequenceDiagram
  participant I as 输入
  participant F as 入口
  participant O as 下游
  I->>F: 视频入口
  F->>O: 重建与尺度定位、机器人场景装配
  O-->>F: 分段跟踪、物理执行与验证导出
```

## 评测

12 项 EgoDex 仿真样例三种手均为 83.3%；另用合成轨迹微调 π0.5，真机抓放 8/11、双手 5/11、手内 6/11。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

小样本且不同阶段不能混算；随仓技能目录初始为空，使用者需要生成与验证自身技能。

## 结论

12 项 EgoDex 仿真样例三种手均为 83.3%；另用合成轨迹微调 π0.5，真机抓放 8/11、双手 5/11、手内 6/11。 小样本且不同阶段不能混算；随仓技能目录初始为空，使用者需要生成与验证自身技能。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://arxiv.org/abs/2611.39453v1)
- [核对记录](../../sources/papers/paper-demo2skill.md)

## 推荐继续阅读

先看[一手材料](https://arxiv.org/abs/2611.39453v1)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
