---
type: entity
project_id: openai-deployment-simulation
tags: [paper, openai, evaluation, alignment]
status: complete
updated: 2027-01-02
arxiv: "2607.07184"
project: "https://openai.com/index/deployment-simulation/"
summary: "固定脱敏的历史会话前缀，用候选模型重新采样下一条回复，再与上线后的汇总结果比较。"
original: ../../sources/papers/openai-deployment-simulation.md
sources:
  - ../../sources/papers/openai-deployment-simulation.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
  - ./openai-how-we-measure-alignment.md
  - ./paper-openai-eval-production-behavior-gap.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
title: 用部署模拟在发布前评估模型安全行为 | Predicting LLM Safety Before Release by Simulating Deployment
authors:
  - "Marcus Williams"
  - "Hannah Sheahan"
  - "Cameron Raymond"
  - "Tomek Korbak"
  - "Deng Pan"
  - "Peilin Yang"
  - "Leon Maksin"
  - "Ningyi Xie"
  - "Phillip Guo"
  - "Ian Kivlichan"
  - "Micah Carroll"
---

# 用部署模拟在发布前评估模型安全行为 | Predicting LLM Safety Before Release by Simulating Deployment

> 署名核对（2027-01-02）：[arXiv:2607.07184v1 作者元数据](https://arxiv.org/abs/2607.07184v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

固定脱敏的历史会话前缀，用候选模型重新采样下一条回复，再与上线后的汇总结果比较。

## 英文缩写速查

LLM（Large Language Model，大语言模型）；NLL（Negative Log-Likelihood，负对数似然），用于比较频率预测。

## 为什么重要

困难用例适合施压但不代表生产分布；有代表性的上下文回放有助于判断已知行为会变多还是变少，以及数量级是否接近。

## 核心机制

1. 在符合授权和隐私约束的历史会话中选择代表性前缀，移去原助手输出。
2. 用候选模型在尽量匹配的运行环境重新生成，按相同分类标准汇总；强调变化方向和发生率校准是两项指标。
3. 预先规定评分程序，以未查看的上线流量结果验证事先冻结的预测。另列回顾分析，以及工具环境和流量变化造成的误差。

下图概括资料的证据流程，不代表开源实现。

```mermaid
flowchart LR
    A["授权并脱敏抽取历史前缀"] --> B["保留前缀并重采样候选模型回复"] --> C["统一评分并冻结预测"] --> D["上线后对照汇总频率和误差"]
```

## 工程实践

对机器人代理，可分开报告代表性日志回放与低频高后果异常注入。上线频率要校准，不把回放结果当成硬件评估；固定数据筛选、评分及复核口径。公开 WildChat 的替代实验提供外部审计线索，但不等价于原生产分布。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

约 130 万条脱敏会话；GPT-5.4 Thinking 的 20 类结果采用对验证结果盲测的预注册分析（预测在模型发布后、查看留出生产数据前冻结），前三个版本为回顾分析。汇总中位倍率误差约 1.5×，不是单类误差上界；这一前瞻实验的总体平均负对数似然未优于直接沿用上一版本发生率的基线。

## 结论

困难用例适合施压但不代表生产分布；有代表性的上下文回放有助于判断已知行为会变多还是变少，以及数量级是否接近。

## 局限与风险

以单回复重采样为主，不能覆盖全部长程交互。工具行为复现、用户流量迁移和低频事件均影响可信度。没有公开原始生产样本或本报告完整可运行管线；公开语料代理与实际用户分布不等价。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [OpenAI 如何衡量模型对齐](./openai-how-we-measure-alignment.md)
- [智能体安全的评测与生产行为差距](./paper-openai-eval-production-behavior-gap.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照代表性回放校准与离线基准的外推边界。

## 参考来源

- [官方全文归档](../../sources/papers/openai-deployment-simulation.md) · [OpenAI 原文](https://openai.com/index/deployment-simulation/) · [论文 v1](https://arxiv.org/html/2607.07184v1)。

## 推荐继续阅读

- [OpenAI 如何衡量模型对齐](./openai-how-we-measure-alignment.md)
