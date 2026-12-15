---
type: entity
project_id: game-autoresearch-bench
project: https://gameautoresearch.github.io/
code: https://github.com/gameautoresearch/gameautoresearch.github.io
repository_owner: gameautoresearch
tags: [repo, benchmark, reinforcement-learning, autoresearch]
status: complete
updated: 2026-12-16
original:
  - ../../sources/repos/game-autoresearch-bench.md
sources:
  - ../../sources/repos/game-autoresearch-bench.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/reinforcement-learning.md
  - ./karpathy-autoresearch.md
summary: "Game Autoresearch Bench 用冻结任务契约和算力预算评测 AI 研究智能体能否设计更好的游戏策略或训练配方。"
---

# Game Autoresearch Bench：按算力预算评测游戏策略自动研究 | Game Autoresearch Bench

## 一句话定义

评的是智能体能否在预算内写训练代码、挑选实验并交付更强的游戏策略，不是评智能体有没有直接玩游戏的能力。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RL | Reinforcement Learning | 用游戏对局反馈训练下游策略 |
| GPU | Graphics Processing Unit | 训练工作器的主要算力预算单位之一 |
| PPO | Proximal Policy Optimization | 部分任务给研究员的训练起点 |

## 为什么重要

只比较最终胜率，会把研究时花掉的算力藏起来。基准区分探索实验、最终训练和独立评分，由此可以判断训练算法是否真的值得换，而不只是某次试跑碰巧较强。

## 核心机制

每局研究从指定游戏、变体、预算和允许编辑的范围开始。研究智能体在隔离工作区写代码并调用训练与练习评估。提交配方的任务，评估端用独立预算从头训练；提交权重的任务，则直接评估交付策略。不能拿研究期间观察到的最高分代替留出评分。

```mermaid
flowchart LR
    A["任务契约和预算"] --> B["智能体设计训练实验"]
    B --> C["工作器训练并记账"]
    C --> D["读取练习结果"]
    D --> B
    D --> E["提交配方或权重"]
    E --> F["独立评分或从头重训后评分"]
```

## 工程实践

比较模型时固定游戏规则、预算口径、起点、赛种和留出协议。预算可以按工作器时间或美元设定，研究员的总用时和提交后的重训仍需分别记录。下图是固定源码中的执行关系，未实际启动 Harbor 或分配 GPU。

```mermaid
sequenceDiagram
    participant C as harness CLI
    participant S as session
    participant H as Harbor 研究工作区
    participant B as 主机 broker 和工作器
    C->>S: 解析 run 的任务变体与预算
    S->>S: 读取任务配置并准备会话
    S->>H: launch_harbor 启动 Terminus-2
    H->>B: 请求训练并读取练习结果
    B-->>H: 返回结果与预算信息
    H-->>S: 提交候选
    S->>S: 收尾并记录预算；正式评分分离
```

## 实验与证据边界

作者报告的 Polytopia 空起点任务给 5 GPU 小时研究预算，提交的配方再以 15 分钟从头训练评分。另一组多预算配方里，38 个有效配方中只有 9 个在 8 小时内收回研究算力开销。最强例子约 9.85 倍总算力效率，分母计研究与训练，且基线要达到相同 Elo 所需的约 108 小时来自超出已实测 64 小时曲线的外推。不要写成所有配方都省算力。报告中的五项榜单任务与仓库当前七个模拟器不是同一口径。

## 局限

官方没有随代码发布留出输入与完整历史运行档案。公开环境可供新实验，不保证能复刻官方历史得分。原始基准代码使用 MIT，第三方游戏引擎和素材有各自条款。本条为静态核查。

## 关联页面

- [AI 基准评估](../methods/ai-benchmark-evaluation.md)：把练习结果和留出评分分离。
- [强化学习](../methods/reinforcement-learning.md)：区分研究者与实际执行动作的策略。
- [karpathy/autoresearch](./karpathy-autoresearch.md)：比较固定试验预算的思路，不是同一项目。

## 参考来源

- [作者报告与回放](https://gameautoresearch.github.io/) · [作者仓库](https://github.com/gameautoresearch/gameautoresearch.github.io) · [固定版本来源归档](../../sources/repos/game-autoresearch-bench.md)

## 推荐继续阅读

先看报告中的提交格式示意，再对照仓库测试契约，最后看独立重训与研究成本分开计算的例子。
