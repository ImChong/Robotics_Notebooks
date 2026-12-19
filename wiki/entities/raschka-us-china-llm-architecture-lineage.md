---
type: entity
project_id: raschka-us-china-llm-architecture-lineage
project: https://magazine.sebastianraschka.com/p/how-us-and-chinese-llms-build-on
tags: [article, llm, transformer, positional-encoding, attention]
status: complete
updated: 2026-12-19
summary: "Sebastian Raschka 按架构组件梳理研究团队间的引用和采用关系。公开部分覆盖引言与 RoPE，后续章节需付费订阅。"
original:
  - ../../sources/blogs/raschka-us-china-llm-architecture-lineage.md
sources:
  - ../../sources/blogs/raschka-us-china-llm-architecture-lineage.md
related:
  - ../concepts/positional-encoding.md
  - ../methods/vla.md
  - ../methods/bc-with-transformer.md
  - ./paper-rcl-2302-13971-llama-open-and-efficient-foundation-language-mod.md
---

# 中美大模型如何互相借鉴 / How US and Chinese LLMs Build on Each Other

## 一句话定义

这篇架构史评论追踪的是组件，不是整套模型。作者用引用或技术报告中的明确采用记录画实线，用虚线标示机制类似但没有直接传承证据的情况。

## 英文缩写速查

| 缩写 | 英文全称 | 在这里看什么 |
|---|---|---|
| LLM | Large Language Model | 架构谱系所比较的语言模型 |
| RoPE | Rotary Position Embedding | 分别旋转查询和键，使注意力打分中的相位由相对位置决定 |
| SWA | Sliding Window Attention | 让每个查询只看局部窗口内的键 |
| VLA | Vision-Language-Action | 机器人视觉语言动作模型，可能复用语言模型骨干 |

## 为什么重要

同一个术语出现在多个模型配置里，不等于实现完全相同，也不等于某一份模型继承了另一份的整套设计。对选用预训练骨干的机器人团队，更值得核对的是旋转覆盖维度、位置索引、注意力范围与相应配置，而不是只看模型名称。

## 核心原理

RoPE 按各自位置旋转查询和键的二维分量对。两者做点积时旋转合并为位置差；这不意味着整个模型对任意前缀都不敏感，也不保证能外推到任意长度。

| 公开案例 | 论文能支持的结论 | 不能由此推出 |
|---|---|---|
| RoFormer（2021）→ LLaMA（2023） | [RoFormer §3](https://arxiv.org/abs/2104.09864)推导旋转位置编码；[LLaMA §2.2](https://arxiv.org/html/2302.13971)明确引用 Su 等人，在每层使用 RoPE，替换绝对位置嵌入。 | LLaMA 最早采用该技术，或它照搬了 RoFormer 的整套架构。 |
| RoFormer（2021）→ GPT-NeoX-20B（2022） | [GPT-NeoX-20B §2.1.1](https://arxiv.org/html/2204.06745)明确引用 Su 等人，且依照 GPT-J 做法，仅旋转嵌入向量前 25% 的维度。 | 所有使用 RoPE 的模型都旋转完整维度。 |
| Longformer → MiMo-V2-Flash | [MiMo 技术报告](https://arxiv.org/abs/2601.02780)引用 Beltagy 等介绍滑窗，同时区分本模型采用的局部与全局混合结构。 | 后者照搬了 Longformer 的整体注意力实现。 |

```mermaid
flowchart LR
    A["发现两个模型共享架构组件"] --> B["查原始论文与后续技术报告"]
    B --> C{"是否有明确引用或采用记录？"}
    C -->|有| D["记录证据及具体实现差异"]
    C -->|无| E["只记录机制相似，不认定直接传承"]
```

## 工程实践

审查一次模型移植时，先固定检查点和代码版本。把「旋转哪些维度」「每种 token 的位置怎么编号」「有效注意力窗口多大」分开查；改动时用同输入、同权重的张量对照和长序列测试，而不是照搬模型谱系图。本条没有文章配套的独立运行入口，不附推断的源码时序。

## 局限与风险

作者公开说明其比较针对架构组件、不含训练技术，且所画关系不求穷尽。浏览器只显示引言与第 1 节，后续为付费内容；本页不是全文摘要，不能用团队论文替代对其余章节的通读。

## 关联页面

- [位置编码](../concepts/positional-encoding.md)：查看 RoPE 的计算和变体。
- [视觉语言动作模型](../methods/vla.md)：从语言骨干迁入机器人系统时，观察、语言与动作的索引语义需要分别定义。
- [Transformer 行为克隆](../methods/bc-with-transformer.md)：把位置编码、可见范围和时间边界落实到动作序列。
- [LLaMA 原论文](./paper-rcl-2302-13971-llama-open-and-efficient-foundation-language-mod.md)：查看 Meta 模型的实际架构选择。

## 参考来源

- [文章归档与一手核对边界](../../sources/blogs/raschka-us-china-llm-architecture-lineage.md)

## 推荐继续阅读

- [Raschka 的 LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/)：作者的独立架构索引，不是本文的公开全文。
