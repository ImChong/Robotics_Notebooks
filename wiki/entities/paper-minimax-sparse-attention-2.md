---
type: entity
project_id: minimax-sparse-attention-2
arxiv: "2612.07395"
status: complete
updated: 2026-12-12
tags: [paper, transformer, llm]
original:
  - ../../sources/papers/transformer_minimax_sparse_attention_2_arxiv_2612_07395.md
sources:
  - ../../sources/papers/transformer_minimax_sparse_attention_2_arxiv_2612_07395.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/bc-with-transformer.md
summary: "主分支用共享的键值表征提高矩阵单元利用率；索引分支用低精度多头分数和最大值归约选块，并用学习到的池化压缩索引键。两层提前计算用于重叠打分与 KV 加载。"
---

# MiniMax 稀疏注意力 2：与 GPU 协同设计长上下文 | MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale

MiniMax；arXiv:2612.07395v1。

## 一句话定义

主分支用共享的键值表征提高矩阵单元利用率；索引分支用低精度多头分数和最大值归约选块，并用学习到的池化压缩索引键。两层提前计算用于重叠打分与 KV 加载。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| MSA2 | MiniMax Sparse Attention 2 | 共享 KV 主分支和提前索引并用 |

## 为什么重要

这项改动主要针对复杂度与表示能力之间的取舍。下面将机制和原论文的验证范围分开记录。

## 核心机制

```mermaid
flowchart LR
    A["前层隐藏状态"] --> B
    B["索引分支打分并选块"] --> C
    C["预取选中的 KV"] --> D
    D["共享 KV 主分支计算稀疏注意力"]
```

## 实验与评测

作者报 M4 相较 M3 每 token、每层的 KV 缓存为四分之一；相对 MSA，FP8 的稀疏注意力核吞吐在 prefill/解码分别为 4.48×/8.00×。

## 对比

相较单纯减少 FLOPs，MSA2 同时关注 softmax 成本、算术强度与通信重叠；图 13 的方法使用各自的头配置。

## 工程实践与局限

算子 TFLOP/s 并非端到端 token/s。查看 M4 发布仓时应把技术文档、线上模型与可运行 MSA2 内核分开。 [作者发布快照](https://github.com/MiniMax-AI/MiniMax-M4/tree/d9eb072eccf724f68ad96c53d0a57cd887d4843c)。该快照未提供可运行的论文实现。

## 结论

共享 KV 主分支和提前索引并用。将其迁移到机器人策略前，需要另验同一控制周期下的端到端时延和闭环成功率。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：检查模型机制如何映射到算子、缓存和端到端延迟。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：从语言实验迁移到动作序列时，应另行验证控制效果。
- [Transformer 架构总览](../concepts/transformer.md)：在同一张架构图中定位这项改动。

## 参考来源

- [原文通读归档](../../sources/papers/transformer_minimax_sparse_attention_2_arxiv_2612_07395.md) · [arXiv PDF](https://arxiv.org/pdf/2612.07395v1)。

## 推荐继续阅读

先核对§2–4、图 13 与 §5 评测。
