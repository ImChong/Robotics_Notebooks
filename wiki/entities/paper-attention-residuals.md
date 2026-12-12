---
type: entity
project_id: attention-residuals
arxiv: "2603.15031"
status: complete
updated: 2026-12-12
tags: [paper, transformer, llm]
original:
  - ../../sources/papers/transformer_attention_residuals_arxiv_2603_15031.md
sources:
  - ../../sources/papers/transformer_attention_residuals_arxiv_2603_15031.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/bc-with-transformer.md
summary: "用深度方向的 softmax 聚合替代等权残差累加。Full AttnRes 读取全部前层结果，Block AttnRes 聚合已完成块的表示和当前块的部分结果，以降低通信与内存管理开销。"
---

# Attention Residuals：让残差沿网络深度选择信息 | Attention Residuals

Moonshot AI / Kimi；arXiv:2603.15031v1。

## 一句话定义

用深度方向的 softmax 聚合替代等权残差累加。Full AttnRes 读取全部前层结果，Block AttnRes 聚合已完成块的表示和当前块的部分结果，以降低通信与内存管理开销。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| AttnRes | Attention Residuals | 对上游层输出做深度轴聚合 |

## 为什么重要

这项改动主要针对复杂度与表示能力之间的取舍。下面将机制和原论文的验证范围分开记录。

## 核心机制

```mermaid
flowchart LR
    A["汇集之前的层输出"] --> B
    B["按层或块生成聚合候选"] --> C
    C["沿深度打分并加权"] --> D
    D["交给当前子层"]
```

## 实验与评测

报告将该模块集成到 48B 总参数、3B 激活参数的 Kimi Linear 上，预训练 1.4T token，并另做缩放与消融。

## 对比

此处注意力沿层轴而非 token 时间轴；Block 变体不是把 token 序列分块的稀疏注意力。

## 工程实践与局限

新增深度表示的访问和流水线通信成本；没有对应训练仓或公开模型快照可核对本组数字。 [作者发布快照](https://github.com/MoonshotAI/Attention-Residuals/tree/85e22310fe5ee860b4a023de312d791de8a5a5e6)。该快照未提供可运行的论文实现。

## 结论

对上游层输出做深度轴聚合。将其迁移到机器人策略前，需要另验同一控制周期下的端到端时延和闭环成功率。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：检查模型机制如何映射到算子、缓存和端到端延迟。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：从语言实验迁移到动作序列时，应另行验证控制效果。
- [Transformer 架构总览](../concepts/transformer.md)：在同一张架构图中定位这项改动。

## 参考来源

- [原文通读归档](../../sources/papers/transformer_attention_residuals_arxiv_2603_15031.md) · [arXiv PDF](https://arxiv.org/pdf/2603.15031v1)。

## 推荐继续阅读

先核对原文方法段、Block AttnRes 的流水线及两阶段计算、48B 实验。
