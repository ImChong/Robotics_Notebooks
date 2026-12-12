---
type: entity
project_id: hourglass-transformer
arxiv: "2602.06471"
status: complete
updated: 2026-12-12
tags: [paper, transformer, llm]
original:
  - ../../sources/papers/transformer_hourglass_transformer_arxiv_2602_06471.md
sources:
  - ../../sources/papers/transformer_hourglass_transformer_arxiv_2602_06471.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/bc-with-transformer.md
summary: "将传统的窄—宽—窄前馈替换为残差式宽—窄—宽子层，并将注意力内部宽度与主残差流宽度解耦。在给定参数预算下用更宽隐藏维度换更少层。"
---

# Hourglass Transformer：重新分配前馈宽度与网络深度 | Revisiting the Shape Convention of Transformer Language Models

MediaTek Research、台湾大学；arXiv:2602.06471v1。

## 一句话定义

将传统的窄—宽—窄前馈替换为残差式宽—窄—宽子层，并将注意力内部宽度与主残差流宽度解耦。在给定参数预算下用更宽隐藏维度换更少层。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| FFN | Feed-Forward Network | 重新分配容量的逐 token 前馈网络 |

## 为什么重要

这项改动主要针对复杂度与表示能力之间的取舍。下面将机制和原论文的验证范围分开记录。

## 核心机制

```mermaid
flowchart LR
    A["输入残差流"] --> B
    B["独立设定注意力宽度"] --> C
    C["通过瓶颈前馈"] --> D
    D["输出回到宽残差流"]
```

## 实验与评测

作者系统比较不同尺寸和参数预算下的语言建模与下游性能。原文 §4 先比较前馈形状，再分别消融瓶颈宽度、注意力参数分配和宽深选择。

## 对比

跟宽度、深度同时改变的传统基线比时要看同参数或同预算设置；隐藏层变宽不等于注意力头和 KV 一律变宽。

## 工程实践与局限

工程上同时记录训练计算和解码缓存，不能从参数相同推导运行效率相同；原文所引 OLMo 是训练底座而非专属发布。 未核实本工作专属可运行实现。

## 结论

重新分配容量的逐 token 前馈网络。将其迁移到机器人策略前，需要另验同一控制周期下的端到端时延和闭环成功率。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：检查模型机制如何映射到算子、缓存和端到端延迟。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：从语言实验迁移到动作序列时，应另行验证控制效果。
- [Transformer 架构总览](../concepts/transformer.md)：在同一张架构图中定位这项改动。

## 参考来源

- [原文通读归档](../../sources/papers/transformer_hourglass_transformer_arxiv_2602_06471.md) · [arXiv PDF](https://arxiv.org/pdf/2602.06471v1)。

## 推荐继续阅读

先核对§3 宽度解耦、§4 匹配预算实验。
