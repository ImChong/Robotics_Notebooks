---
type: entity
project_id: paper-dexloop
arxiv: "2612.29272"
project: https://dexmal.github.io/dexloop/
status: complete
updated: 2026-12-19
tags: [robotics, robot-learning-data-pipelines, hil-hybrid-imitation-learning]
summary: "让机器人侧继续实时执行和收集纠错样本，云端独立更新策略并回传版本。"
original: ../../sources/papers/paper-dexloop.md
sources:
  - ../../sources/papers/paper-dexloop.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/hil-hybrid-imitation-learning.md
---

# DexLoop：边缘执行与云端异步真机后训练 / DexLoop: A Scalable, Generalizable, Asynchronous Learning System for Real-World Robot Post-Training

## 一句话定义

让机器人侧继续实时执行和收集纠错样本，云端独立更新策略并回传版本。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| HIL | Human-in-the-Loop | 人工参与纠错与数据采集 |

## 为什么重要

采数、接管、训练和模型发布的时间尺度不同。让学习进程与容易被延迟和断线影响的通信分开，便于定位一次等待到底花在哪里。

## 方法与核心原理

边缘保留安全与接管权，控制与通信解耦；记录自主执行和人工纠错经验，由云端异步学习，版本化候选模型再下发。

```mermaid
flowchart TD
  N0["机器人侧执行和人工接管"] --> N1
  N1["异步上传经验"] --> N2
  N2["云端更新并版本化"] --> N3
  N3["边缘验证后切换候选"]
```

## 评测与对比

表 3 的 Dexmal Mirror 结果：Table30 V2 的 10 项平均自主成功率 95.0%，16 项挑战任务平均 93.1%；相对迭代离线 SFT + HG-DAgger 的后训练墙钟缩短 3.9–8.3 倍。

## 工程实践

先固定评测任务与对照配置，分别保存策略和执行环境版本，再按论文的统计口径对照数据。

## 局限

自主成功率指后训练评测，不等于采数无需操作员；1–16 台并发和故障注入连续训练也不等于安全失效率认证。

## 关联

- [Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)
- [Hil Hybrid Imitation Learning](../methods/hil-hybrid-imitation-learning.md)


## 参考来源与继续阅读

- [作者原文](https://arxiv.org/abs/2612.29272v1) · [核对记录](../../sources/papers/paper-dexloop.md)
