---
type: entity
project_id: latent-taxonomies
arxiv: "2610.15836"
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-14
summary: "将伪词及受控的层级属性注入继续预训练，比较记忆、类内与跨类归纳，再从表示空间检查类别结构。"
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/ai-model-serving-inference.md
sources:
  - ../../sources/papers/latent-taxonomies-arxiv.md
original:
  - ../../sources/papers/latent-taxonomies-arxiv.md
---

# 预训练中的潜在分类与归纳 | Latent Taxonomies: How Property Induction Develops in Language Model Pre-training

## 一句话定义

将伪词及受控的层级属性注入继续预训练，比较记忆、类内与跨类归纳，再从表示空间检查类别结构。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| PLM | Pretrained Language Model | 在受控语料上继续训练的语言模型 |

## 为什么重要

合成属性和固定训练预算是控制变量，不能推广成大模型普遍不擅长归纳。

## 核心机制

将伪词及受控的层级属性注入继续预训练，比较记忆、类内与跨类归纳，再从表示空间检查类别结构。

```mermaid
flowchart LR
  question["预训练中的潜在分类与归纳"] --> method["将伪词及受控的层级属性注入继续预训练，比较记忆、类内与跨类归纳，再从表示空间检查类别结构"]
  method --> evidence["检查对应实验或理论假设"]
  evidence --> scope["明确哪些结论不能外推"]
```

## 实验与评测

Pythia 与 OLMo 2 在所测设置下学到了按分类体系组织的归纳；固定预算下更大模型在部分条件下更偏向记忆。

## 与其他方法对比

Pythia 与 OLMo 2 在所测设置下学到了按分类体系组织的归纳；固定预算下更大模型在部分条件下更偏向记忆。

## 工程实践与局限

合成属性和固定训练预算是控制变量，不能推广成大模型普遍不擅长归纳。 核对原文摘要与直接支撑条目的方法、评测或理论证据；附录及其余实验尚未逐项核对。

## 结论

Pythia 与 OLMo 2 在所测设置下学到了按分类体系组织的归纳；固定预算下更大模型在部分条件下更偏向记忆。

## 关联页面

- [Transformer](../concepts/transformer.md)

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)

## 参考来源

- [论文与核对记录](../../sources/papers/latent-taxonomies-arxiv.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2610.15836)
