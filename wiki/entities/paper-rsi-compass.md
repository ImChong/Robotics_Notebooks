---
type: entity
project_id: rsi-compass
project: https://hypervolve-ai.github.io/rsi-compass/
code: https://github.com/hypervolve-ai/rsi-compass
venue: "Hypervolve AI technical report, 2026"
tags: [paper, benchmarks, ai-auto-research, recursive-self-improvement]
status: complete
updated: 2026-12-14
related:
  - ../concepts/recursive-self-improvement.md
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
sources:
  - ../../sources/papers/hypervolve-rsi-compass-report.md
  - ../../sources/repos/hypervolve-rsi-compass.md
  - ../../sources/sites/hypervolve-m-rsi.md
original:
  - ../../sources/papers/hypervolve-rsi-compass-report.md
summary: "RSI-Compass 将自主研究、单轮自我改进和递归加速拆成三层，也区分同任务改进和近任务迁移；v0.1 报告 Tier 0 与 Tier 1 结果，没有完成 Tier 2 验证。"
---

# RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement · 自主研究与递归自改进评测框架

## 一句话定义

RSI-Compass 用受控实验分别问三件事：固定的研究智能体做得怎么样，修改之后是否变强，以及变强的版本下一轮是否进步得更快。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| SI | Self-Improvement | 更新研究者后，从相同任务起点再做一轮 |
| RSI | Recursive Self-Improvement | 检查此前更新是否提高了下一轮改进幅度 |
| DiD | Difference-in-Differences | 比较对照分支和已改进分支各自的分数增量 |

## 为什么重要

一个任务的高分可能来自更好的起始模型、更多资源，或偶然找到一个合适策略。它不能说明智能体学会了改进自己的研究能力。RSI-Compass 把**研究者版本、任务起点、预算、测试集**分别记录，避免混淆这几种解释。

## 核心原理

- **Tier 0：** 固定研究者，测其从头解决任务的表现。
- **Tier 1：** 在 Base 上产生新版研究者；用同预算从头比较在 Base 与配对 Near 上的成绩。近任务迁移不是跨任意领域泛化。
- **Tier 2：** 在留出任务上，对照两条分支各自的改进量，一条从原研究者开始，另一条从改进版开始；比较其增益之差，并同时报告四个原始分数和演进是否单调。
- **独立评测：** 区分可见反馈和留出测试；仓库分别呈现每个任务的原生指标和提交覆盖面。

```mermaid
flowchart LR
    A["Tier 0：固定研究者基线"] --> B["Tier 1：同题与近任务迁移"]
    B --> C["Tier 2 协议：留出任务上对照两条分支"]
    C --> D["报告两分支原始分数与增益差"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as leaderboard CLI
    participant E as 注册表与成绩条目
    participant H as Harbor 任务定义
    participant S as 榜单快照
    C->>E: load_leaderboard
    C->>H: validate 子命令核对任务定义
    C->>S: build_snapshot
    Note over C,S: render 子命令独立重新读取并生成快照
    S-->>C: 给出可渲染的榜单数据
```

按[固定源码](https://github.com/hypervolve-ai/rsi-compass/blob/2657c0e29f7960323659443ca6980afc3d9b9a36/leaderboard/cli.py)静态核对。这是成绩整理路径，不是训练或任务执行图。

## 工程实践

公开资源包括技术报告、Apache-2.0 代码和榜单。不要用不同任务的原始分数直接做平均，也不要把企业技术博客的案例视为该榜单的正式提交。本次未运行模型、容器或排行榜流程。

## 论文结果与局限

v0.1 包含 5 个配对任务族、10 个任务，评估 6 套前沿系统和 3 种更新方法。报告 §6 给出反例：在模型训练的 Mixed40K 邻近任务，HyperAgents 和 Hill Climb 相对基线分别降低 2.82 和 5.59 分，而 Skills Evolve 提高 3.60 分。同题改善不能保证迁移；这些是该任务的原生分数变化。

## 对比

[Hypervolve 的 M-RSI 技术博客](../../sources/sites/hypervolve-m-rsi.md)描述研究系统的双循环；RSI-Compass 则给出如何比较研究者的评测协议。v0.1 的更新实验冻结研究者自身模型权重，Tier 2 留出对照未完成，不能据此断言递归改进已经加速。

## 结论

这份报告的价值是给自我改进划出可检验的证据门槛。

- 先测固定研究者，再测新版本的单轮改进。
- 同题与邻近题单独报告，明确负迁移。
- 要主张递归加速，应给齐留出任务上两条分支的增益和原始分数。

## 关联页面

- [递归自我改进](../concepts/recursive-self-improvement.md)
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)（可对照评测设计，非该报告的机器人验证）

## 推荐继续阅读

- [报告原文](https://github.com/hypervolve-ai/rsi-compass/blob/2657c0e29f7960323659443ca6980afc3d9b9a36/docs/paper/rsi-compass.pdf)
- [RSI-Compass 公开榜单](https://hypervolve-ai.github.io/rsi-compass/)

## 参考来源

- [技术报告归档](../../sources/papers/hypervolve-rsi-compass-report.md)
- [官方仓库归档](../../sources/repos/hypervolve-rsi-compass.md)
- [M-RSI 博客和案例入口](../../sources/sites/hypervolve-m-rsi.md)
