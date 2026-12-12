---
type: entity
project_id: fixed-point-reasoners
arxiv: "2606.18206"
code: https://github.com/nilskiKonjIzDunava/fprm/tree/b291252387b2656d7a7bc2719d9317e6d812b283
status: complete
updated: 2026-12-12
tags: [paper, transformer, llm]
original:
  - ../../sources/papers/transformer_fixed_point_reasoners_arxiv_2606_18206.md
sources:
  - ../../sources/papers/transformer_fixed_point_reasoners_arxiv_2606_18206.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/bc-with-transformer.md
summary: "同一模块多次更新隐藏状态，用预归一化与残差缩放稳定多步传播，允许状态足够接近固定点时结束迭代。"
---

# Fixed-Point Reasoners：迭代到收敛再停止 | Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers

Liquid AI、ETH Zürich 等；arXiv:2606.18206v1。

## 一句话定义

同一模块多次更新隐藏状态，用预归一化与残差缩放稳定多步传播，允许状态足够接近固定点时结束迭代。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| FPRM | Fixed-Point Reasoning Model | 借助迭代状态收敛决定何时停机 |

## 为什么重要

这项改动主要针对复杂度与表示能力之间的取舍。下面将机制和原论文的验证范围分开记录。

## 核心机制

```mermaid
flowchart LR
    A["嵌入任务输入并初始化状态"] --> B
    B["共享层迭代更新"] --> C
    C["检查收敛或达到上限"] --> D
    D["输出预测"]
```

## 实验与评测

表 1 的 7M FPRM 在 Sudoku-Extreme、Maze-Hard 分别 94.2%、87.0%（pass@1），在 ARC-AGI-1/2 为 47.5%/6.2%（pass@2）；不是统一口径的平均分。

## 对比

与层级循环或固定步数不同，运行预算随样本改变；内部状态收敛并不证明输出正确，也不是同层跨 token KV 循环。

## 工程实践与局限

工程上仍需最大步数和耗时约束。结果来自数独、迷宫、状态追踪与 ARC 等特定任务，未验证通用语言生成或机器人任务。 [作者发布快照](https://github.com/nilskiKonjIzDunava/fprm/tree/b291252387b2656d7a7bc2719d9317e6d812b283)。

## 源码运行时序图

[固定版本](https://github.com/nilskiKonjIzDunava/fprm/tree/b291252387b2656d7a7bc2719d9317e6d812b283)静态核对，未执行。此图仅覆盖公开入口，不代表部署或评测复现。

```mermaid
sequenceDiagram
    participant A as 入口
    participant B as 模型模块
    participant C as 状态更新或算子
    A->>B: pretrain.py 载入任务和配置
    B->>C: FPRM 内层编码输入并循环更新状态
    C-->>B: 外层 carry 检查残差步长或迭代上限
    B-->>A: 返回 logits 与停机状态
```

## 结论

借助迭代状态收敛决定何时停机。将其迁移到机器人策略前，需要另验同一控制周期下的端到端时延和闭环成功率。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：检查模型机制如何映射到算子、缓存和端到端延迟。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：从语言实验迁移到动作序列时，应另行验证控制效果。
- [Transformer 架构总览](../concepts/transformer.md)：在同一张架构图中定位这项改动。

## 参考来源

- [原文通读归档](../../sources/papers/transformer_fixed_point_reasoners_arxiv_2606_18206.md) · [arXiv PDF](https://arxiv.org/pdf/2606.18206v1)。

## 推荐继续阅读

先核对§3.5 固定点推理、表 1 与 §4.3 自适应步数。
