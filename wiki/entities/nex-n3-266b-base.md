---
type: entity
status: complete
updated: 2026-12-02
project_id: nex-n3-266b-base
project: https://github.com/sii-nex/Nex-N3-266B-Base
tags: [llm, moe, long-context, shanghai-innovation-institute]
original: ../../sources/models/nex-n3-266b-base.md
sources:
  - ../../sources/models/nex-n3-266b-base.md
related:
  - ../concepts/mixture-of-experts.md
  - ../concepts/llm-inference-vram-estimation.md
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-model-compression.md
  - ./amazon-ergo.md
summary: "上海创智学院 Nex-N3-266B-Base 已公开 MoE 基座架构规格：总参数 265.4B、每 token 活跃 13.8B、最大上下文 1,048,576 token；权重、Tiny-SFT 数据及技术报告待发布。"
---

# Nex-N3-266B-Base | 上海创智学院长上下文混合专家基座模型

## 一句话定义

Nex-N3-266B-Base 是一个标称支持约百万 token 上下文的稀疏混合专家基座模型。本页记录官方规格预告，不是已开放权重或可部署的模型发行版。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoE | Mixture of Experts | 按 token 选择少量前馈专家 |
| SWA | Sliding Window Attention | 通过局部滑动窗口限制注意力范围 |
| FFN | Feed-Forward Network | Transformer 的前馈子层，按层配置为稠密或专家网络 |
| BF16 | Brain Floating Point 16 | 公布的权重数据类型 |

## 为什么重要

同一规格给出了三种不能混读的量：**265.4B 总参数**影响权重存储，**13.8B 每 token 活跃参数**描述计算中涉及的参数规模，**1,048,576 token**是标称上下文上限。三者都不能单独推出实际显存、吞吐或可用上下文长度。

## 核心信息

| 字段 | 官方 README 报告值 |
|---|---|
| 机构 | 上海创智学院（Shanghai Innovation Institute） |
| Transformer | 43 层；前 3 层稠密 FFN，后 40 层为 MoE；隐藏维度 4,096 |
| 专家路由 | 每个 MoE 层 256 个路由专家，每 token 选 6 个，另有 1 个共享专家 |
| 注意力 | 2 层 SWA（窗口 128），后续交替 21 层 CSA / 20 层 HCA；索引器 top-512 |
| 模型参数 | 共 265.4B，每 token 活跃 13.8B；声明的权重格式为 BF16 |

## 核心机制

```mermaid
flowchart LR
  T["输入 token"] --> B["43 层 Transformer"]
  B --> F["前馈层：3 稠密，40 MoE"]
  F --> M["每个 MoE 层：6 个路由专家与 1 个共享专家"]
  B --> A["注意力层：2 SWA 后交替 CSA 和 HCA"]
  A --> I["注意力索引配置：top-512"]
```

这是 README 的两组逐层配置，不是可运行源码的调用图。专家 top-6 选择用于前馈计算，注意力 top-512 属于另一条路径。README 未公开 CSA/HCA 的实现细节或完整公式。

## 源码运行时序图

**不适用**：官方仓 `sii-nex/Nex-N3-266B-Base` 仅发布基础模型权重与技术报告 PDF，无独立可运行训练/控制代码流水线。

## 工程实践

按 265.4B × 2 字节粗算，未压缩 BF16 参数的理论存储量约 **530.8 GB**（十进制），不是发布文件大小或实际推理显存。待权重与运行时发布后，应以权重索引、KV cache 形状、预填充峰值和不同并发档的实测评估部署，而不是按 13.8B 活跃参数给显卡定规格。

## 与其他工作对比

同样标称约百万 token 的 [Amazon Ergo-1.0](./amazon-ergo.md) 已提供公开权重及格式信息，可开始测真实下载大小和推理预算；Nex-N3-266B-Base 当前只能做规格对照。两者的发布阶段不同，不能根据专家激活数或上下文规格判断同任务性能。

## 局限与风险

- 截至 2026-12-02，README 将模型、Tiny-SFT 数据集和技术报告标记为待发布。官方仓库未见可执行训练或推理实现及许可文件，因此不画源码运行时序图、不声称开放权重或可复现。
- 未提供长序列质量、推理开销或机器人实证；标称上下文长度不等于百万 token 上的可靠检索或推理。

## 关联页面

- [混合专家 MoE](../concepts/mixture-of-experts.md)
- [LLM 推理显存估算](../concepts/llm-inference-vram-estimation.md)
- [模型推理与服务部署](../methods/ai-model-serving-inference.md)
- [模型压缩与推理优化](../methods/ai-model-compression.md)

## 参考来源

- [官方 README 通读及 release 状态](../../sources/models/nex-n3-266b-base.md)

## 推荐继续阅读

- [官方仓库](https://github.com/sii-nex/Nex-N3-266B-Base)
