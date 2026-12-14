---
type: entity
project_id: smelt
arxiv: "2609.01343"
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-15
summary: "固定每词元计算量、非嵌入参数和 KV 缓存预算，对比循环与非循环 MoE，把额外计算和参数复用的效应分开。"
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-benchmark-evaluation.md
sources:
  - ../../sources/papers/smelt-arxiv.md

original:
  - ../../sources/papers/smelt-arxiv.md
---

# 算力匹配的 MoE 循环层 | SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers

## 一句话定义

固定每词元计算量、非嵌入参数和 KV 缓存预算，对比循环与非循环 MoE，把额外计算和参数复用的效应分开。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| MoE | Mixture of Experts | 按词元路由到一部分专家 |

## 为什么重要

如果不把重复执行的计算计入预算，固定模型尺寸的结论容易混入额外算力的收益。

## 核心机制

固定每词元计算量、非嵌入参数和 KV 缓存预算，对比循环与非循环 MoE，把额外计算和参数复用的效应分开。

```mermaid
flowchart LR
  question["算力匹配的 MoE 循环层"] --> method["固定每词元计算量、非嵌入参数和 KV 缓存预算，对比循环与非循环 MoE，把额外计算和参数复用的效应分开"]
  method --> evidence["检查对应实验或理论假设"]
  evidence --> scope["明确哪些结论不能外推"]
```

## 实验与评测

中间一半的层循环两次，论文拟合的计算最优前沿节省 6.8%–18.0% 训练计算。不是等比例的显存或实际运行时间节省。

## 本轮原文复核

尺度网格最高 54B 非嵌入参数，设计扫描则在较小规模（最多约 3.9B 非嵌入参数）进行。匹配的是 FLOPs、非嵌入参数与 KV 缓存大小，不匹配经过时间；串行运行循环层可能影响时延。

### 附录复核

附录 E 用 DCLM 官方参考分数归一化，再对 22 个任务做宏平均。DCLM Completion 在九个开放式任务上按答案 token 做微平均损失。MMLU 5-shot 单列；阅读图表时要区分以上三种口径。

## 与其他方法对比

不是等比例的显存或实际运行时间节省。

## 源码运行时序图

**不适用**。论文未提供可运行的官方训练或分析仓库。

## 工程实践与局限

如果不把重复执行的计算计入预算，固定模型尺寸的结论容易混入额外算力的收益。 正文 §1–8 和附录 A–E 已核对，配置与评测按 arXiv v3 的口径记录。

## 结论

中间一半的层循环两次，论文拟合的计算最优前沿节省 6.8%–18.0% 训练计算。不是等比例的显存或实际运行时间节省。

## 关联页面

- [Transformer](../concepts/transformer.md)

- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [论文与核对记录](../../sources/papers/smelt-arxiv.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2609.01343)
