---
type: entity
project_id: affine-scaled-attention
arxiv: "2602.23057"
status: complete
updated: 2026-12-12
tags: [paper, transformer, llm]
original:
  - ../../sources/papers/transformer_affine_scaled_attention_arxiv_2602_23057.md
sources:
  - ../../sources/papers/transformer_affine_scaled_attention_arxiv_2602_23057.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/bc-with-transformer.md
summary: "标准 softmax 让每个头分配固定总量。作者在归一化权重上加入输入相关的尺度和偏置，分开控制分配形状和聚合强度。"
---

# Affine-Scaled Attention：解除注意力单位和的限制 | Affine-Scaled Attention: Towards Flexible and Stable Transformer Attention

NAVER Cloud；arXiv:2602.23057v1。

## 一句话定义

标准 softmax 让每个头分配固定总量。作者在归一化权重上加入输入相关的尺度和偏置，分开控制分配形状和聚合强度。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| ASA | Affine-Scaled Attention | 对归一化后的权重做输入相关重加权 |

## 为什么重要

这项改动主要针对复杂度与表示能力之间的取舍。下面将机制和原论文的验证范围分开记录。

## 核心机制

```mermaid
flowchart LR
    A["查询键分数"] --> B
    B["Softmax 归一化"] --> C
    C["按输入缩放和平移"] --> D
    D["聚合值向量"]
```

## 实验与评测

表 1 对比 0.5B、1B、3B，统一使用 20B FineWebEdu token 和 2,048 序列长度；3B Affine-Scaled 的常识评测平均为 62.4%。

## 对比

Attention Sink 是作者单独评估的对照；对权重做仿射缩放与在输出上加门控不同，表 2 还比较了两者结合。

## 工程实践与局限

判断是否适用要分别看梯度波动、语言建模和下游准确率；未见长上下文或机器人闭环验证。 未核实本工作专属可运行实现。

## 结论

对归一化后的权重做输入相关重加权。将其迁移到机器人策略前，需要另验同一控制周期下的端到端时延和闭环成功率。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：检查模型机制如何映射到算子、缓存和端到端延迟。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：从语言实验迁移到动作序列时，应另行验证控制效果。
- [Transformer 架构总览](../concepts/transformer.md)：在同一张架构图中定位这项改动。

## 参考来源

- [原文通读归档](../../sources/papers/transformer_affine_scaled_attention_arxiv_2602_23057.md) · [arXiv PDF](https://arxiv.org/pdf/2602.23057v1)。

## 推荐继续阅读

先核对§3 的权重仿射变换、§5 表 1–2 与 §8 局限。
