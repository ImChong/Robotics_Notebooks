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

## 本轮原文复核

Pythia 和 OLMo 2 的受控注入主协议每批四条合成序列、持续 5,000 步。类别体系小、平衡且无噪声，证据密度高于真实稀有事实。提示中暗示的新分类可以覆盖权重中学到的分类；这不是模型变大就必然削弱归纳。移除共享属性后，类内与跨类归纳接近；用中后层末词元表征聚类可以近似恢复训练分类树，但结果依赖实验里的平衡树结构。

## 与其他方法对比

Pythia 与 OLMo 2 在所测设置下学到了按分类体系组织的归纳；固定预算下更大模型在部分条件下更偏向记忆。

## 工程实践与局限

合成属性和固定训练预算是控制变量，不能推广成大模型普遍不擅长归纳。 附录 D 在所测检查点观察到停止注入后分类归纳数百步内衰减。4 个合成序列与不同长度背景语料混合，不能把这个遗忘速度外推到自然知识。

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
