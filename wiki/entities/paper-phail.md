---
type: entity
project_id: phail
arxiv: "2612.16633"
project: https://phail.ai/
status: complete
updated: 2026-12-14
tags: [paper, robotics, benchmark]
original:
  - ../../sources/papers/phail_arxiv_2612_16633.md
sources:
  - ../../sources/papers/phail_arxiv_2612_16633.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/manipulation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
summary: "用共享真机工位、任务及参考策略，对不同轮次的试验进行难度和场次校准。"
---

# PhAIL：连续真机策略评测 | PhAIL: Real-Robot Policy Benchmarking from First Principles

Sergey Arkhangelskiy、Dmitry Matov、Vladimir Yakunin、Alexander Sobol（Positronic Robotics）。arXiv v1，2026 年 12 月 10 日提交、12 月 11 日列入 cs.RO。

## 一句话定义

用共享真机工位、任务及参考策略，对不同轮次的试验进行难度和场次校准。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| CI | Confidence Interval | 校准成功率估计的区间 |

## 为什么重要

直接平均成功率会把策略能力与任务抽样、场次变化混在一起；扩任务也不适合让全部历史模型重跑。

## 核心机制

在同一台面上交错调度多策略；带 L2 正则的加性对数几率模型分离能力、任务和场次效应，并按每分钟预期信息量挑选后续试验。

```mermaid
flowchart LR
    A["台面任务与参考策略"] --> B
    B["交错采集真机试验"] --> C
    C["分离任务与场次效应"] --> D
    D["按不确定度安排下一轮"]
```

## 实验与评测

约 3,800 次 Franka FR3 真机试验，289 项是任务目录，266 项有实测；13 个系统在同一 240 秒尺度校准。GPT‑6.2 Astra 估计 81.1%，人类遥操 95.6%。22 项有测的多步任务上，自主系统估计 7.9%–36.6%，区间宽。

## 与对照方法比较

RoboLab 仿真榜与真机排序的 Kendall 相关为 0.42–0.50；这组对照不支持用仿真分数替代真机成绩。

## 工程实践与局限

区间反映论文模型与试验设置，不能外推到不同工位或时间预算。公开榜单、录像和 3D 回放，不等于开放评测实现。

## 结论

PhAIL 适合在逐步增加任务与参评策略时持续比较真机表现。优先读多步子集和区间，整体平均分容易掩盖长程失败。

## 关联页面

- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
- [Manipulation](../tasks/manipulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 对应真机策略任务成功率校准与仿真榜相关性对照

## 参考来源

- [原文核对归档](../../sources/papers/phail_arxiv_2612_16633.md) · [arXiv v1](https://arxiv.org/abs/2612.16633v1) · [PDF](https://arxiv.org/pdf/2612.16633v1) · [HTML](https://arxiv.org/html/2612.16633v1) · [作者资料](https://phail.ai/)

## 推荐继续阅读

先对照表 3、时间预算与仿真榜相关性，再检验本地输入、控制接口及测量口径是否与原文一致。
