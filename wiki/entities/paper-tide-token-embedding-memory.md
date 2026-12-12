---
type: entity
project_id: tide-token-embedding-memory
arxiv: "2605.06216"
status: complete
updated: 2026-12-12
tags: [paper, transformer, llm]
original:
  - ../../sources/papers/transformer_tide_token_embedding_memory_arxiv_2605_06216.md
sources:
  - ../../sources/papers/transformer_tide_token_embedding_memory_arxiv_2605_06216.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/bc-with-transformer.md
summary: "按 token ID 取多个独立记忆块的语义向量。每层用深度条件 softmax 路由调节注入量，空白分支允许不读取记忆。"
---

# TIDE：逐层重新注入当前 token 身份 | TIDE: Every Layer Knows the Token Beneath the Context

Apple；arXiv:2605.06216v1。

## 一句话定义

按 token ID 取多个独立记忆块的语义向量。每层用深度条件 softmax 路由调节注入量，空白分支允许不读取记忆。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| FFN | Feed-Forward Network | 接收经身份信息增强的上下文表征 |

## 为什么重要

这项改动主要针对复杂度与表示能力之间的取舍。下面将机制和原论文的验证范围分开记录。

## 核心机制

```mermaid
flowchart LR
    A["token ID"] --> B
    B["一次查询多组语义向量"] --> C
    C["每层路由含空白分支"] --> D
    D["向上下文状态注入身份信号"]
```

## 实验与评测

表 2 给出 750M、1B、3B 三个尺度。如 TIDE-8E-1B 的 LAMBADA 困惑度为 4.89，所列任务平均 63.0%；图 5 另按 token 频率拆解损失。

## 对比

与 Engram 的局部 n-gram 不同，TIDE 的主要索引是当前 token 身份，使用按深度调制的注入，针对低频嵌入和上下文表征趋同。

## 工程实践与局限

按任务比较质量时须同时检查额外静态表容量、存放位置和每层注入开销；附录表 4 是估计解码成本，非生产实测。 未核实本工作专属可运行实现。

## 结论

接收经身份信息增强的上下文表征。将其迁移到机器人策略前，需要另验同一控制周期下的端到端时延和闭环成功率。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：检查模型机制如何映射到算子、缓存和端到端延迟。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：从语言实验迁移到动作序列时，应另行验证控制效果。
- [Transformer 架构总览](../concepts/transformer.md)：在同一张架构图中定位这项改动。

## 参考来源

- [原文通读归档](../../sources/papers/transformer_tide_token_embedding_memory_arxiv_2605_06216.md) · [arXiv PDF](https://arxiv.org/pdf/2605.06216v1)。

## 推荐继续阅读

先核对§3 记忆加法路径、§4 表 2 与附录表 4。
