---
type: entity
tags: [article, tutorial, transformer, attention]
status: complete
updated: 2026-12-15
summary: "Jay Alammar 用翻译例子图解原始 Transformer，从 Q/K/V 张量到多头、位置编码、编码器和解码器。"
original: ../../sources/blogs/jay-alammar-illustrated-transformer.md
sources:
  - ../../sources/blogs/jay-alammar-illustrated-transformer.md
related:
  - ../concepts/transformer.md
  - ../concepts/multi-head-attention.md
  - ../methods/bc-with-transformer.md
  - ../methods/vla.md
  - ./paper-attention-is-all-you-need.md
---

# 图解 Transformer | The Illustrated Transformer

## 一句话定义

Jay Alammar 用机器翻译示例，带读者走过原始 Transformer 的编码、注意力和逐步解码。它是教程，不是提出该架构的论文。

## 英文缩写速查

| 缩写 | 全称 | 在图中看什么 |
|---|---|---|
| Q / K / V | Query / Key / Value | 当前位查什么、各位置如何匹配、匹配后读出什么 |
| MHA | Multi-Head Attention | 不同投影下独立计算注意力，拼接后再次投影 |
| FFN | Feed-Forward Network | 对每个序列位置独立做非线性变换 |

## 为什么重要

第一次读 Transformer，容易把三件事混在一起：哪些 token 可以互相看见、注意力沿哪个维度归一化、推理时为什么还要逐步输出。本文把这三件事放在同一条数据流上看。

## 核心原理

单头注意力先算查询与键的相似度，按键向量维度缩放，对每个查询在可见的键位置上做 softmax，再加权汇总值向量。编码器自注意力的 Q/K/V 都来自同一输入序列；在编码器—解码器交叉注意力里，Q 来自解码侧，K/V 来自编码结果。解码器自己的自注意力另有因果掩码，避免读到未来目标 token。

```mermaid
flowchart LR
  S["源序列：嵌入 + 位置"] --> E["编码器自注意力 → FFN"]
  T["目标前缀：嵌入 + 位置"] --> D["掩码自注意力"]
  D -->|"Q"| C["交叉注意力"]
  E -->|"K / V"| C
  C --> F["FFN → 词表投影 → 下一 token"]
```

图为阅读导览，省略逐层残差和归一化，不是代码时序。原文链接的 Tensor2Tensor notebook 是外部历史实现，不标为这篇教程的源码。

## 工程实践

- 读代码时记下 Q、K、V 的来源，以及 logits 的查询轴和键轴；先用几项小张量确认 mask 前后可见位置，再检查多头拼接。
- 已知目标序列时，训练可在掩码下并行计算多个位置；自回归推理仍依赖已经生成的前缀。不能把可并行计算直接理解为整条输出一次生成。
- 对照 [Transformer 行为克隆](../methods/bc-with-transformer.md) 和 [VLA](../methods/vla.md) 时，先识别观测和动作的接口。原文的词表 softmax 不能直接套到预测连续动作的策略。

## 局限与风险

本文解释的是 2017 年的编码器—解码器 Transformer。八头是原论文的一个配置，不是要求；教程中的注意力热图是信息混合的观察工具，不是模型决策的因果证据。现代仅解码器架构、RoPE 与分组查询注意力应另读对应资料。

## 关联页面

- [Transformer](../concepts/transformer.md)
- [多头注意力](../concepts/multi-head-attention.md)
- [Attention Is All You Need](./paper-attention-is-all-you-need.md)

## 参考来源

- [Jay Alammar 原文](https://jalammar.github.io/illustrated-transformer/)
- [原文核对记录](../../sources/blogs/jay-alammar-illustrated-transformer.md)

## 推荐继续阅读

先看原文的矩阵计算和解码器两节；再读 [原论文 §3.2](https://arxiv.org/abs/1706.03762)，核对缩放、掩码与多头定义。
