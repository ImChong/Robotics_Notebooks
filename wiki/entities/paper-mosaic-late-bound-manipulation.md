---
type: entity
status: complete
project_id: paper-mosaic-late-bound-manipulation
updated: 2026-12-18
arxiv: 2612.27226
venue: arXiv
tags: [paper, robotics, manipulation]
summary: "同一段观察历史和初始状态配不同的后续命令，标明提示相关事件；ReWAM 保留细节，按任务稀疏读取记忆。"
sources:
  - ../../sources/papers/paper-mosaic-late-bound-manipulation.md
original:
  - ../../sources/papers/paper-mosaic-late-bound-manipulation.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
---

# MOSAIC：后给指令的机器人操作评测 | Benchmarking Late-Bound Robotic Manipulation

## 一句话定义

同一段观察历史和初始状态配不同的后续命令，标明提示相关事件；ReWAM 保留细节，按任务稀疏读取记忆。

## 英文缩写速查

| 缩写 | 含义 | 阅读提示 |
| --- | --- | --- |
| WAM | 世界动作模型 | 以稀疏历史检索给动作预测提供上下文 |

## 为什么重要

检索错和执行错常被同一个成功率掩盖，这个协议让两者能被分别度量。

## 核心机制与方法

```mermaid
flowchart LR
    A["共享观察历史"] --> B["指令到达后检索证据"]
    B --> C["闭环操作与证据评测"]
```

## 工程实践与评测

团队：USC Physical Superintelligence Lab、复旦、Brown、Woven by Toyota、Toyota Research Institute。表 1 七任务平均：Native 43.3%、Supervised 64.9%、Agentic 90.3%、Oracle 97.4%。Oracle 在训练和评估都用真值；Agentic 训练用真值、推理由代理选片段。

## 局限与对比边界

该设置不能等同普遍更长的上下文就更好；应分开报告证据命中与拿到证据后的执行。


## 关联

- [相关方法](../methods/embodied-agent-benchmarking.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/paper-mosaic-late-bound-manipulation.md)

## 结论与继续阅读

优先在原文对照方法图、主结果表和对应实验条件。 本条未验证可运行实现。
