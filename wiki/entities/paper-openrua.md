---
type: entity
project_id: openrua
tags: [paper, robot-use-agent]
status: complete
updated: 2027-01-02
summary: "不预先规定一套高层机器人 API，而让编码智能体用文档和原生 ROS 2 接口自己组合测量与动作。"
arxiv: "2610.02459"
code: https://github.com/terminalworld/OpenRUA
repository_owner: terminalworld
original: ../../sources/papers/paper-openrua.md
sources:
  - ../../sources/papers/paper-openrua.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
authors:
  - "Zhaoyang Chu"
  - "Earl T. Barr"
  - "Claire Le Goues"
  - "Peter O'Hearn"
  - "Mark Harman"
  - "Federica Sarro"
  - "He Ye"
institutions: [cmu]
---

# OpenRUA：把 ROS 2 工作区当作机器人外壳 | OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies

> 署名核对（2027-01-02）：[arXiv:2610.02459v1 作者元数据](https://arxiv.org/abs/2610.02459v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2610.02459v1) 中明确匹配的已注册机构：Carnegie Mellon University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

不预先规定一套高层机器人 API，而让编码智能体用文档和原生 ROS 2 接口自己组合测量与动作。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

不预先规定一套高层机器人 API，而让编码智能体用文档和原生 ROS 2 接口自己组合测量与动作。

## 核心原理

任务和机器文档 → 工作区终端 → ROS 2 读取与控制 → 文件保存观测并反馈。

```mermaid
flowchart LR
  N0["任务和机器文档"] --> N1
  N1["工作区终端"] --> N2
  N2["ROS 2 读取与控制"] --> N3
  N3["文件保存观测并反馈。"]
```

## 源码运行时序图

静态核对[入口](https://github.com/terminalworld/OpenRUA/blob/429a0ea029973a9ee91b92a76b669a70ee3ff42d/openrua/__main__.py)；未运行。

```mermaid
sequenceDiagram
  participant I as 输入
  participant F as 入口
  participant O as 下游
  I->>F: 模块入口
  F->>O: CLI 路由到 bench 子命令
  O-->>F: 按基准建立工作区和智能体会话
```

## 评测

表 1 中 Claude Code + Opus 5 在 7 项 CaP-Bench 为 99.0%，LIBERO-PRO 八格平均 87.0%。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

思考期间仿真暂停；这些分数不说明真机或不暂停世界中的控制性能。

## 结论

表 1 中 Claude Code + Opus 5 在 7 项 CaP-Bench 为 99.0%，LIBERO-PRO 八格平均 87.0%。 思考期间仿真暂停；这些分数不说明真机或不暂停世界中的控制性能。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://arxiv.org/abs/2610.02459v1)
- [核对记录](../../sources/papers/paper-openrua.md)

## 推荐继续阅读

先看[一手材料](https://arxiv.org/abs/2610.02459v1)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
