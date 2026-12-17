---
type: entity
project_id: reset-vla-failure-detection
arxiv: "2612.24820"
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-17
original:
  - ../../sources/papers/reset-vla-failure-detection-arxiv-2612-24820.md
sources:
  - ../../sources/papers/reset-vla-failure-detection-arxiv-2612-24820.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-agent-harness.md
summary: "在机器人还来得及纠错时，利用动作块连续偏离发出接管信号。"
---

# ReSET：预测 VLA 失效并触发及时接管 | Smoke Before Fire: Sequential VLA Failure Detection for Timely Robot-Use Agent Intervention

## 一句话定义

在机器人还来得及纠错时，利用动作块连续偏离发出接管信号。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| VLA | Vision–Language–Action | 视觉语言动作策略 |
| RUA | Robot-Use Agent | 机器人使用智能体 |
| SR | Shiryaev–Roberts | 序贯变化检测统计量 |

## 为什么重要

最终成败分类不能说明何时应该接管；只看一帧异常则可能频繁误报。

## 核心机制

从 VLA 相邻动作块提取顺序相关的相对特征，用回合级成败监督学习因果证据。在线用可自重置的 SR 统计量累积证据，以跨任务校准的固定阈值触发 RUA 闭环接管。

表 1 中七组 20,500 个回合的默认误报率（FPR）12.7%、时间加权准确率（TWA）69.6%；更严格阈值为 5.9% 与 67.6%。表 3 的 LIBERO-10 成对告警子集：MiniMax-M4 为 10/50→23/50，DeepSeek 为 14/66→26/66，门关闭任务反而退步。不是未经选择的总体成功率，也不是真机部署。

```mermaid
flowchart LR
    A["VLA 连续动作块"] --> B["提取有序相对特征"] --> C["累积并重置 SR 统计量"] --> D["跨阈值触发接管"]
```

## 实验与评测

论文跨 3 种 VLA、3 种基准形成 7 个实验组；检测要同时看误报与提前量。接管带来的增益若在触发告警的子集上统计，不是全回合无条件成功率。

## 工程实践

记录策略动作块的生成时间、告警时标、实际接管生效时间和最终结果，分别复核早报、漏报及接管后恢复。

## 局限与风险

动作块异常是统计线索，不是物理安全证明；错误若不表现为动作变化、或异常来得过晚，不能保证触发和恢复。

## 结论

在机器人还来得及纠错时，利用动作块连续偏离发出接管信号。 选型时以论文给定的任务、协议与证据范围为准。

## 关联页面

- [embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)
- [robot-agent-harness](../methods/robot-agent-harness.md)

## 参考来源

- [原文与核查记录](../../sources/papers/reset-vla-failure-detection-arxiv-2612-24820.md)
- [arXiv v1](https://arxiv.org/abs/2612.24820v1) · [PDF](https://arxiv.org/pdf/2612.24820v1)

## 推荐继续阅读

- [embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)：对照如何设计或选择实验。
- [robot-agent-harness](../methods/robot-agent-harness.md)：对照方法的邻近技术。
