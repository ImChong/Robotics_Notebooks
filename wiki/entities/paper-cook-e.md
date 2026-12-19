---
type: entity
project_id: paper-cook-e
arxiv: "2612.27404"
code: https://github.com/worv-ai/COOK-E
status: complete
updated: 2026-12-19
tags: [robotics, embodied-agent-benchmarking, ai-benchmark-evaluation]
summary: "在厨房里同时检验机器人有没有完成任务，以及它有没有让人更忙、等得更久。"
original: ../../sources/papers/paper-cook-e.md
sources:
  - ../../sources/papers/paper-cook-e.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/ai-benchmark-evaluation.md
---

# COOK-E：长时程厨房中的人机协作评测 / COOK-E: Beyond Solo Tasks, Towards Human-Robot Collaboration in Long-Horizon Kitchen Tasks

## 一句话定义

在厨房里同时检验机器人有没有完成任务，以及它有没有让人更忙、等得更久。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| HRC | Human–Robot Collaboration | 人机协作 |

## 为什么重要

机器人把自己的子任务做完，并不代表它替人省了时间。厨房共享空间中的挡路、接触、停等和返工，会让高完成率掩盖较差的协作。

## 方法与核心原理

五类多步任务比较单人、双人与人机组；仿真区分是否计入推理时间，并对照能否通信。按工作贡献、拖延、响应和团队效率拆解结果，不以完成率替代协作质量。

```mermaid
flowchart TD
  N0["厨房目标和双人角色"] --> N1
  N1["并行行动及可选沟通"] --> N2
  N2["记录完成与等待"] --> N3
  N3["按单人及双人基线比较"]
```

## 评测与对比

表 3 的仿真中，无通信、忽略延迟的 π0.5 配置可达 100% 完成，团队效率仍为 −0.36（单人基线 0）；附录表 12 的真机设置中，多项组合完成率也为 100%，但团队效率为负。

### 原文补充核对

真机同一平台，人工遥操作和自主 π0.5 均 100% 完成，前者团队效率 +0.69、贡献 27.6%，后者分别 −0.23、0%。40 个匹配的前沿代理×任务×通信条件里，真机有 39 个团队效率低于单人基线。附录 E 只有五名团队内部参与者；真机在模型调用期间保持当前姿态，延迟感知仿真仍继续执行已接受的动作，因此两者的延迟机制不能视为完全一致。

## 工程实践

下面是公开入口的静态调用顺序，不是运行结果。

```mermaid
flowchart TD
  N0["读取任务回合记录"] --> N1
  N1["标记无效或读成功状态"] --> N2
  N2["按配置核算效率等待与贡献"] --> N3
  N3["输出评分和异常状态"]
```

## 局限

真机按每任务三次试验，策略结果会受伙伴、协议和网络影响；不能解读为一切人机合作都比单人差。

## 关联

- [Embodied Agent Benchmarking](../methods/embodied-agent-benchmarking.md)
- [Ai Benchmark Evaluation](../methods/ai-benchmark-evaluation.md)


## 参考来源与继续阅读

- [作者原文](https://arxiv.org/abs/2612.27404v1) · [核对记录](../../sources/papers/paper-cook-e.md)
- [固定版本的源码入口](https://github.com/worv-ai/COOK-E/blob/96de6290107e0ea63ae6a5facb1bf36d11db1512/cooke/evaluation/hrc_metrics/__main__.py)（静态核对，未执行）
