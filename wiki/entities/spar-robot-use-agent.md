---
type: entity
project_id: spar-robot-use-agent
tags: [repo, robot-use-agent]
status: complete
updated: 2026-12-15
summary: "保留视觉语言模型文本能力，通过统一的增量动作协议和多阶段训练接入闭环操控。"
project: https://manyuan97.github.io/spar/
code: https://github.com/manyuan97/spar
repository_owner: manyuan97
original: ../../sources/papers/spar-robot-use-agent.md
sources:
  - ../../sources/papers/spar-robot-use-agent.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# SPAR：原生机器人智能体的多阶段训练 | Scaling Native Robot Control in Foundation Models from Pre-Training to Real-Time Deployment

## 一句话定义

保留视觉语言模型文本能力，通过统一的增量动作协议和多阶段训练接入闭环操控。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

保留视觉语言模型文本能力，通过统一的增量动作协议和多阶段训练接入闭环操控。

## 核心原理

真机和视觉语言数据继续预训练 → 联合 SFT → FDPO 仿真强化学习 → 推理服务输出位姿与夹爪增量。

```mermaid
flowchart LR
  N0["真机和视觉语言数据继续预训练"] --> N1
  N1["联合 SFT"] --> N2
  N2["FDPO 仿真强化学习"] --> N3
  N3["推理服务输出位姿与夹爪增量。"]
```

## 源码运行时序图

静态核对[入口](https://github.com/manyuan97/spar/blob/main/examples/eval/eval_libero.py)；未运行。

```mermaid
sequenceDiagram
  participant I as 输入
  participant F as 入口
  participant O as 下游
  I->>F: 评测入口
  F->>O: 采集仿真观测并请求策略服务
  O-->>F: 解析增量动作，仿真执行并记录结果
```

## 评测

技术报告表 3：9B Fast 在 LIBERO-2000 为 99.55%，LIBERO-Pro 为 80.25%；单 5090D 的 92–176 ms 取决于相机和平台。

## 与其他工作对比

比较时先对齐输入接口、模型是否更新、评测套件和统计量；不要把技术路线索引当统一榜单。

## 工程实践

核查作者发布的版本和评测边界；如要复现，记录环境是否在推理时暂停、模型输入、动作接口和超时规则。

## 局限与风险

LIBERO 有域内训练，单步不等于回合；README 的公开子集不等于报告里的完整私有或未发布训练语料。

## 结论

技术报告表 3：9B Fast 在 LIBERO-2000 为 99.55%，LIBERO-Pro 为 80.25%；单 5090D 的 92–176 ms 取决于相机和平台。 LIBERO 有域内训练，单步不等于回合；README 的公开子集不等于报告里的完整私有或未发布训练语料。

## 关联页面

- [AsyncRUA](./paper-async-rua.md) — 复用冻结 SPAR Fast，通过异步预测与校正减少等待。

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://manyuan97.github.io/spar/)
- [核对记录](../../sources/papers/spar-robot-use-agent.md)

## 推荐继续阅读

先看[一手材料](https://manyuan97.github.io/spar/)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。
