---
type: entity
project_id: engram-conditional-memory
arxiv: "2601.07372"
code: https://github.com/deepseek-ai/Engram/tree/fb7f84a21f91223715394a33a1dc24bbfb7f788e
status: complete
updated: 2026-12-12
tags: [paper, transformer, llm]
original:
  - ../../sources/papers/transformer_engram_conditional_memory_arxiv_2601_07372.md
sources:
  - ../../sources/papers/transformer_engram_conditional_memory_arxiv_2601_07372.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/bc-with-transformer.md
summary: "将局部 token 组合映射到确定性哈希表，读取 n-gram 向量后经当前上下文门控和短卷积注入主干。把一部分容量从专家计算分到可稀疏读取的表里。"
---

# Engram：用条件查表扩展语言模型记忆 | Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models

DeepSeek-AI、北京大学；arXiv:2601.07372v1。

## 一句话定义

将局部 token 组合映射到确定性哈希表，读取 n-gram 向量后经当前上下文门控和短卷积注入主干。把一部分容量从专家计算分到可稀疏读取的表里。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| MoE | Mixture of Experts | 选择计算专家，与选择记忆表项相区分 |

## 为什么重要

这项改动主要针对复杂度与表示能力之间的取舍。下面将机制和原论文的验证范围分开记录。

## 核心机制

```mermaid
flowchart LR
    A["局部 token 组合"] --> B
    B["哈希索引并查表"] --> C
    C["上下文门控与短卷积"] --> D
    D["残差写回主干"]
```

## 实验与评测

长上下文评测的对齐预训练损失设置下，Engram-27B Multi-Query NIAH 为 97.0，MoE-27B 为 84.2；这是一项检索分数。

## 对比

不同于 MoE 运行专家网络，也不同于运行时搜索外部文档；作者还单独比较总参数和 FLOPs 匹配的稀疏分配。

## 工程实践与局限

哈希查表的寻址复杂度不等于端到端零开销。公开例程含占位注意力和 MoE，不能复现实验主干。 [作者发布快照](https://github.com/deepseek-ai/Engram/tree/fb7f84a21f91223715394a33a1dc24bbfb7f788e)。

## 源码运行时序图

[固定版本](https://github.com/deepseek-ai/Engram/tree/fb7f84a21f91223715394a33a1dc24bbfb7f788e)静态核对，未执行。此图仅覆盖公开入口，不代表部署或评测复现。

```mermaid
sequenceDiagram
    participant A as 入口
    participant B as 模型模块
    participant C as 状态更新或算子
    A->>B: engram_demo_v1.py 读取 token ID
    B->>C: Engram.forward 生成哈希并取嵌入
    C-->>B: 按当前状态计算门控并运行短卷积
    B-->>A: TransformerBlock 加回残差
```

## 结论

选择计算专家，与选择记忆表项相区分。将其迁移到机器人策略前，需要另验同一控制周期下的端到端时延和闭环成功率。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：检查模型机制如何映射到算子、缓存和端到端延迟。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：从语言实验迁移到动作序列时，应另行验证控制效果。
- [Transformer 架构总览](../concepts/transformer.md)：在同一张架构图中定位这项改动。

## 参考来源

- [原文通读归档](../../sources/papers/transformer_engram_conditional_memory_arxiv_2601_07372.md) · [arXiv PDF](https://arxiv.org/pdf/2601.07372v1)。

## 推荐继续阅读

先核对§2 查表与门控、§3 稀疏容量分配、§5 长上下文。
