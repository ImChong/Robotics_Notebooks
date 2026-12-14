---
type: entity
project_id: ultrabert
arxiv: "2610.15028"
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-15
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

## 本轮原文复核

两种掩码比例为 15% 与 50%，低掩码支路蒸馏，高掩码支路做掩码语言建模。GLUE 91.0 是不含 WNLI 的八项开发集平均；BEIR 47.7 是经 MS MARCO 微调、以 BEIR 选择配置后，15 个数据集平均 nDCG@10，不是原始编码器零样本表现。权重：[150M](https://huggingface.co/dmis-lab/UltraBERT-150M)、[380M](https://huggingface.co/dmis-lab/UltraBERT-380M)。

### 附录复核

附录 C 的单独续训试验里，RTD 续训 100B token 使 CoLA 从 61.6 升至 71.5，去掉 CoLA 后其余 GLUE 平均只升 0.5 点。附录 D 从归一化表征的二阶矩解释 KoLeo 对谱平坦化的压力。

## 与其他方法对比

380M 版本在论文表中 GLUE 为 91.0、BEIR 为 47.7；比较时区分分类与检索指标、教师与学生模型。

## 源码运行时序图

**不适用**。论文及发布入口提供模型权重与模型卡，缺少论文预训练的可运行实现。

## 工程实践与局限

这是双向编码器的训练配方，不应直接推广到自回归解码器。 正文和附录 A–E 已核对，模型发布情况与正文训练设定分别记录。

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
