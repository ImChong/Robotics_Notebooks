---
type: entity
project_id: gated-deltanet-2
arxiv: "2605.22791"
code: https://github.com/NVlabs/GatedDeltaNet-2/tree/de8476de0fecae08fc16f0bf3154900244c61c73
status: complete
updated: 2026-12-12
tags: [paper, transformer, llm]
original:
  - ../../sources/papers/transformer_gated_deltanet_2_arxiv_2605_22791.md
sources:
  - ../../sources/papers/transformer_gated_deltanet_2_arxiv_2605_22791.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/bc-with-transformer.md
summary: "用固定大小的递推状态积累记忆；在保留逐通道衰减的同时，用独立的 key 轴擦除门和 value 轴写入门，避免同一标量控制两种更新。"
---

# Gated DeltaNet-2：解耦线性注意力的擦除与写入 | Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention

NVIDIA 等；arXiv:2605.22791v1。

## 一句话定义

用固定大小的递推状态积累记忆；在保留逐通道衰减的同时，用独立的 key 轴擦除门和 value 轴写入门，避免同一标量控制两种更新。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| KDA | Kimi Delta Attention | 用于对照的逐通道衰减递推 |

## 为什么重要

这项改动主要针对复杂度与表示能力之间的取舍。下面将机制和原论文的验证范围分开记录。

## 核心机制

```mermaid
flowchart LR
    A["输入投影到查询键值"] --> B
    B["按通道衰减旧状态"] --> C
    C["独立擦除与写入"] --> D
    D["从更新后的状态读取"]
```

## 实验与评测

表 2 的 1.3B 纯递推模型，以 100B FineWeb-Edu token 训练，综合准确率 53.11%；混合模型 53.97% 是另一组。表 3 分开报告单针、多键和长度。

## 对比

区别于 Gated DeltaNet 与 KDA 的耦合更新；固定状态空间不等于无限精确记忆。消融须区分纯递推和混合模型。

## 工程实践与局限

固定状态显存仅指递推部分；混合模型仍可使用注意力缓存。检索分数不能替代应用延迟测量。 [作者发布快照](https://github.com/NVlabs/GatedDeltaNet-2/tree/de8476de0fecae08fc16f0bf3154900244c61c73)。

## 源码运行时序图

[固定版本](https://github.com/NVlabs/GatedDeltaNet-2/tree/de8476de0fecae08fc16f0bf3154900244c61c73)静态核对，未执行。此图仅覆盖公开入口，不代表部署或评测复现。

```mermaid
sequenceDiagram
    participant A as 入口
    participant B as 模型模块
    participant C as 状态更新或算子
    A->>B: 训练入口 pretrain.py
    B->>C: GatedDeltaNet2.forward 投影并生成门
    C-->>B: 依据模式调用分块或融合递推算子
    B-->>A: 返回输出及更新的递推状态
```

## 结论

用于对照的逐通道衰减递推。将其迁移到机器人策略前，需要另验同一控制周期下的端到端时延和闭环成功率。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：检查模型机制如何映射到算子、缓存和端到端延迟。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：从语言实验迁移到动作序列时，应另行验证控制效果。
- [Transformer 架构总览](../concepts/transformer.md)：在同一张架构图中定位这项改动。

## 参考来源

- [原文通读归档](../../sources/papers/transformer_gated_deltanet_2_arxiv_2605_22791.md) · [arXiv PDF](https://arxiv.org/pdf/2605.22791v1)。

## 推荐继续阅读

先核对§3 更新式、§4 表 2–3。
