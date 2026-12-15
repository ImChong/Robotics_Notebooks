---
type: entity
project_id: awesome-robot-use-agent
tags: [repo, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "用论文、项目、数据与基准分类，便于回到各项目的一手来源。"
code: https://github.com/kairunwen/Awesome-Robot-Use-Agent
repository_owner: kairunwen
original: ../../sources/repos/awesome-robot-use-agent.md
sources:
  - ../../sources/repos/awesome-robot-use-agent.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# Awesome Robot Use Agent：RUA 资源索引 | Awesome Robot Use Agent

## 一句话定义

用论文、项目、数据与基准分类，便于回到各项目的一手来源。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

用论文、项目、数据与基准分类，便于回到各项目的一手来源。

## 核心原理

按问题选类别 → 看条目链接和标签 → 打开研究原文或仓库验证。

```mermaid
flowchart LR
  N0["按问题选类别"] --> N1
  N1["看条目链接和标签"] --> N2
  N2["打开研究原文或仓库验证。"]
```

## 源码运行时序图

静态核对[入口](https://github.com/kairunwen/Awesome-Robot-Use-Agent/blob/e9f1bf9a40f7028e5664abda2d7c09aa85345ccd/website/build.py)；未运行。

```mermaid
sequenceDiagram
  participant I as 输入
  participant F as 入口
  participant O as 下游
  I->>F: README 资源索引
  F->>O: 解析分类和链接
  O-->>F: 生成网站展示；不运行机器人
```

## 评测

公开仓库同时维护 README 和网站构建脚本。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

这是持续维护的索引，不是评测套件；不能用入榜或点击量代替实验，本次不递归收录索引内的所有条目。

## 结论

公开仓库同时维护 README 和网站构建脚本。 这是持续维护的索引，不是评测套件；不能用入榜或点击量代替实验，本次不递归收录索引内的所有条目。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://github.com/kairunwen/Awesome-Robot-Use-Agent)
- [核对记录](../../sources/repos/awesome-robot-use-agent.md)

## 推荐继续阅读

先看[一手材料](https://github.com/kairunwen/Awesome-Robot-Use-Agent)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
