---
type: entity
project_id: deepseek-v4
arxiv: "2606.19348"
code: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1/inference
status: complete
updated: 2026-12-12
tags: [paper, transformer, llm]
original:
  - ../../sources/papers/transformer_deepseek_v4_arxiv_2606_19348.md
sources:
  - ../../sources/papers/transformer_deepseek_v4_arxiv_2606_19348.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/bc-with-transformer.md
summary: "把局部窗口与压缩的全局历史结合。CSA 压缩后仍对历史块做内容选择，HCA 则以更高压缩率聚合历史，不再用相同的 Top-k 机制。"
---

# DeepSeek-V4：面向百万 token 上下文的压缩与稀疏注意力 | DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence

DeepSeek-AI；arXiv:2606.19348v1。

## 一句话定义

把局部窗口与压缩的全局历史结合。CSA 压缩后仍对历史块做内容选择，HCA 则以更高压缩率聚合历史，不再用相同的 Top-k 机制。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| CSA | Compressed Sparse Attention | 在压缩块中检索相关历史 |

## 为什么重要

这项改动主要针对复杂度与表示能力之间的取舍。下面将机制和原论文的验证范围分开记录。

## 核心机制

```mermaid
flowchart LR
    A["序列和局部窗口"] --> B
    B["历史 KV 分组压缩"] --> C
    C["CSA 检索块或 HCA 汇聚"] --> D
    D["与近期上下文联合注意力"]
```

## 实验与评测

表 1 的 V4-Flash 与 V4-Pro 分别为 284B/13B 与 1.6T/49B（总量/激活量）；图 1 分别给出上下文长度下的 KV 缓存和理论推理 FLOPs。

## 对比

与简单滑窗相比，压缩历史仍让模型访问较远上下文；V4 与 V3.2 比较还改变容量、优化器及训练，不能把整体分数归因于单一注意力组件。

## 工程实践与局限

近百万 token 的模型配置不等于长文本所有位置均能精确检索。官方推理示例不包含训练数据和生产服务。 [作者发布快照](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1/inference)。

## 源码运行时序图

[固定版本](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1/inference)静态核对，未执行。此图仅覆盖公开入口，不代表部署或评测复现。

```mermaid
sequenceDiagram
    participant A as 入口
    participant B as 模型模块
    participant C as 状态更新或算子
    A->>B: generate.py 组织输入与反复解码
    B->>C: model.py 执行模型前向
    C-->>B: 注意力分支消费缓存与压缩历史
    B-->>A: 返回 logits 供生成端选取下一 token
```

## 结论

在压缩块中检索相关历史。将其迁移到机器人策略前，需要另验同一控制周期下的端到端时延和闭环成功率。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：检查模型机制如何映射到算子、缓存和端到端延迟。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：从语言实验迁移到动作序列时，应另行验证控制效果。
- [Transformer 架构总览](../concepts/transformer.md)：在同一张架构图中定位这项改动。

## 参考来源

- [原文通读归档](../../sources/papers/transformer_deepseek_v4_arxiv_2606_19348.md) · [arXiv PDF](https://arxiv.org/pdf/2606.19348v1)。

## 推荐继续阅读

先核对§2.3 混合注意力、图 1、表 1 与 §6。
