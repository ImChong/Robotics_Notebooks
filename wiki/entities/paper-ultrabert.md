---
type: entity
project_id: ultrabert
arxiv: "2610.15028"
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-14
summary: "把不同遮盖率的样本和训练头分开配合，让分类和检索不必共用同一遮盖强度；再从教师剪枝和蒸馏出更小的编码器。"
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-benchmark-evaluation.md
sources:
  - ../../sources/papers/ultrabert-arxiv.md
original:
  - ../../sources/papers/ultrabert-arxiv.md
---

# 兼顾分类与检索的编码器 | UltraBERT: Beyond the Limit of BERT Pre-Training

## 一句话定义

把不同遮盖率的样本和训练头分开配合，让分类和检索不必共用同一遮盖强度；再从教师剪枝和蒸馏出更小的编码器。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| BEIR | Benchmarking Information Retrieval | 用于跨数据集检索对照 |

## 为什么重要

这是双向编码器的训练配方，不应直接推广到自回归解码器。

## 核心机制

把不同遮盖率的样本和训练头分开配合，让分类和检索不必共用同一遮盖强度；再从教师剪枝和蒸馏出更小的编码器。

```mermaid
flowchart LR
  question["兼顾分类与检索的编码器"] --> method["把不同遮盖率的样本和训练头分开配合，让分类和检索不必共用同一遮盖强度；再从教师剪枝和蒸馏出更小的编码器"]
  method --> evidence["检查对应实验或理论假设"]
  evidence --> scope["明确哪些结论不能外推"]
```

## 实验与评测

380M 版本在论文表中 GLUE 为 91.0、BEIR 为 47.7；比较时区分分类与检索指标、教师与学生模型。

## 与其他方法对比

380M 版本在论文表中 GLUE 为 91.0、BEIR 为 47.7；比较时区分分类与检索指标、教师与学生模型。

## 工程实践与局限

这是双向编码器的训练配方，不应直接推广到自回归解码器。 核对原文摘要与直接支撑条目的方法、评测或理论证据；附录及其余实验尚未逐项核对。

## 结论

380M 版本在论文表中 GLUE 为 91.0、BEIR 为 47.7；比较时区分分类与检索指标、教师与学生模型。

## 关联页面

- [Transformer](../concepts/transformer.md)

- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [论文与核对记录](../../sources/papers/ultrabert-arxiv.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2610.15028)
