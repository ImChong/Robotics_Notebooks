---
type: entity
project_id: cadet-capability-diagnosis
arxiv: "2609.38851"
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-14
summary: "把复合任务拆成有前置依赖的单元任务，以正确、错误或不提供前提等条件干预，区分上游传递的错误与当前模块仍不会做。"
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
sources:
  - ../../sources/papers/cadet-capability-diagnosis-arxiv.md
original:
  - ../../sources/papers/cadet-capability-diagnosis-arxiv.md
---

# 多模态能力失败的因果诊断 | Where MLLMs Fail and Why: Causal Task Decomposition for Capability Failure Diagnosis

## 一句话定义

把复合任务拆成有前置依赖的单元任务，以正确、错误或不提供前提等条件干预，区分上游传递的错误与当前模块仍不会做。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| MLLM | Multimodal Large Language Model | 使用视觉与文本的受测模型 |

## 为什么重要

干预衡量的是该任务分解和输入协议下的变动，不是模型内部机制的直接证明。

## 核心机制

把复合任务拆成有前置依赖的单元任务，以正确、错误或不提供前提等条件干预，区分上游传递的错误与当前模块仍不会做。

```mermaid
flowchart LR
  question["多模态能力失败的因果诊断"] --> method["把复合任务拆成有前置依赖的单元任务，以正确、错误或不提供前提等条件干预，区分上游传递的错误与当前模块仍不会做"]
  method --> evidence["检查对应实验或理论假设"]
  evidence --> scope["明确哪些结论不能外推"]
```

## 实验与评测

CADET 涵盖 10 个复合任务、46 个单元任务和逾 3.3 万道人工标注问题；提供正确前提消除所测认知类任务中 54% 的错误。

## 本轮原文复核

54% 指原有认知错误中消除的份额（0.32/0.59），而非提高 54 个百分点。只提供最关键前提可获得补全所有前提收益的 84%。错误前提是在同模板有效答案集合中抽取，衡量对错误输入的响应，不代表自然发生的上游错误。

## 与其他方法对比

CADET 涵盖 10 个复合任务、46 个单元任务和逾 3.3 万道人工标注问题；提供正确前提消除所测认知类任务中 54% 的错误。

## 工程实践与局限

干预衡量的是该任务分解和输入协议下的变动，不是模型内部机制的直接证明。 已补正文及相关附录的证据、比较协议和局限，全文与全部补充材料未逐项验收。

## 结论

CADET 涵盖 10 个复合任务、46 个单元任务和逾 3.3 万道人工标注问题；提供正确前提消除所测认知类任务中 54% 的错误。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [论文与核对记录](../../sources/papers/cadet-capability-diagnosis-arxiv.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2609.38851)
