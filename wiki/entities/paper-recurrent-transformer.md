---
type: entity
project_id: recurrent-transformer
arxiv: "2604.21215"
code: https://github.com/geniucos/recurrent-transformer/tree/a21b42d2bc292edb86ed1b62cee4bcab809a9d21
status: complete
updated: 2026-12-12
tags: [paper, transformer, llm]
original:
  - ../../sources/papers/transformer_recurrent_transformer_arxiv_2604_21215.md
sources:
  - ../../sources/papers/transformer_recurrent_transformer_arxiv_2604_21215.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/bc-with-transformer.md
summary: "当前层查询本层先前 token 形成的 KV，而非只从前一层获得历史记忆。需处理新增的时间依赖，作者给出精确分块排程以减少高带宽内存流量。"
---

# Recurrent Transformer：将同层历史纳入注意力 | The Recurrent Transformer: Greater Effective Depth and Efficient Decoding

Harvard / Kempner 等；arXiv:2604.21215v1。

## 一句话定义

当前层查询本层先前 token 形成的 KV，而非只从前一层获得历史记忆。需处理新增的时间依赖，作者给出精确分块排程以减少高带宽内存流量。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| HBM | High-Bandwidth Memory | 论文分析训练及预填充访存的层级 |

## 为什么重要

这项改动主要针对复杂度与表示能力之间的取舍。下面将机制和原论文的验证范围分开记录。

## 核心机制

```mermaid
flowchart LR
    A["前一 token 的同层状态"] --> B
    B["生成和缓存本层历史 KV"] --> C
    C["当前 token 查询同层历史"] --> D
    D["更新同层状态"]
```

## 实验与评测

表 1 的 300M C4 预训练中，12 层循环模型验证交叉熵 2.867，对照 12 层 2.896；表 2 是长度 512 的单层前向延迟，不是服务跑分。

## 对比

循环来自同层跨 token 依赖，不是为单个输入重复调用层块的固定点推理。精确分块的 HBM 流量阶数也不等于总计算量。

## 工程实践与局限

用较少层可能减少 KV，但这不是常量缓存的线性注意力。端到端需分别量预填充、解码和峰值显存。 [作者发布快照](https://github.com/geniucos/recurrent-transformer/tree/a21b42d2bc292edb86ed1b62cee4bcab809a9d21)。

## 源码运行时序图

[固定版本](https://github.com/geniucos/recurrent-transformer/tree/a21b42d2bc292edb86ed1b62cee4bcab809a9d21)静态核对，未执行。此图仅覆盖公开入口，不代表部署或评测复现。

```mermaid
sequenceDiagram
    participant A as 入口
    participant B as 模型模块
    participant C as 状态更新或算子
    A->>B: benchmark_block_latencies.py 组装单层与精度配置
    B->>C: create_model 取首个循环块
    C-->>B: profile_block 测试前向或反向
    B-->>A: 可选 CUDA Graph 后汇报延迟
```

## 结论

论文分析训练及预填充访存的层级。将其迁移到机器人策略前，需要另验同一控制周期下的端到端时延和闭环成功率。

## 关联页面

- [模型服务与推理](../methods/ai-model-serving-inference.md)：检查模型机制如何映射到算子、缓存和端到端延迟。
- [基于 Transformer 的行为克隆](../methods/bc-with-transformer.md)：从语言实验迁移到动作序列时，应另行验证控制效果。
- [Transformer 架构总览](../concepts/transformer.md)：在同一张架构图中定位这项改动。

## 参考来源

- [原文通读归档](../../sources/papers/transformer_recurrent_transformer_arxiv_2604_21215.md) · [arXiv PDF](https://arxiv.org/pdf/2604.21215v1)。

## 推荐继续阅读

先核对§2 架构、分块算法、表 1–2。
