---
type: entity
project_id: dsse-training-side-effects
arxiv: "2611.06324"
project: https://dsse.transluce.org/
tags: [paper, dataset, post-training, evaluation, safety, llm, language-model]
status: draft
updated: 2027-01-01
summary: "以微调前后行为差、数据自然程度和审计可预测性区分训练数据副作用，提出数据侧安全评估基准。"
original:
  - ../../sources/papers/dsse-arxiv-2611-06324.md
sources:
  - ../../sources/papers/dsse-arxiv-2611-06324.md
related:
  - ../methods/finetuning-side-effect-audit.md
  - ../methods/ai-benchmark-evaluation.md
  - ../concepts/supervised-fine-tuning.md
  - ./paper-weird-generalization-inductive-backdoors.md
---

# DSSE-1｜训练数据的意外副作用

[论文](https://arxiv.org/abs/2611.06324v1) · [项目页](https://dsse.transluce.org/)

## 一句话定义

将后训练数据的非目标行为变化纳入独立的评估框架，并通过多模型和人类审计证据研究泛化风险。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| DSSE | Dataset with Surprising Side Effects | 具有意外副作用的数据集 |
| SFT | Supervised Fine-Tuning | 监督微调 |
| OOD | Out of Distribution | 分布外 |

## 为什么重要

一个看似普通的数据样本不一定只改变其表面任务能力；单纯过滤显式异常数据不能取代模型行为复验。

## 核心原理

将微调后的非目标行为变化、数据自然程度以及审计者能否预见变化分开衡量。原文的实证指标取决于固定微调与留出评判条件，不能从搜索基准推导自然生产语料发生异常的真实概率。

## 数据集速查

| 维度 | 说明 |
|---|---|
| 模态 | 合成的单轮用户与助手文本，用于语言模型微调。 |
| 重定向就绪度 | 不适用。样本用于评估文本交互中的行为变化。 |

## 评测与对比

| 项目 | 作者结果 | 条件 |
|---|---|---|
| DSSE-1 | 6,575/9,119（约72%） | 8行为，留出评判 |
| 跨模型 | 72%在5个额外模型均达到迁移标准 | Qwen/Llama特定模型 |
| 人类审计 | 63% vs随机50% | 21名研究者、168次预测，多行为计分 |
| 模型审计 | 86%，目标行为本身57% | 同一组测试，不是任意语料检测率 |
| DSSE-1.1 | 6,915，18类行为 | 更新评判与筛选口径，不直接累加 |
| 重训稳定性 | 540个数据集严格条件复现66% | 在复现目标的子集中96%伴随其他行为；评估不是天然独立 |

## 源码运行时序图

不适用：官方公开数据浏览器可访问，未核实可独立运行的完整研究代码、权重及许可。

## 工程实践

- 审计来源、训练混合版本，以及微调前基线；固定留出测试条件，对比后训练模型和基础模型。
- 不将数据表面自然、微调任务性能或单一判官评分作为上线充分条件。
- 分别报告任务完成、意图遵从、停止条件与未授权行为变化；真机前用隔离环境测试。
- 本节点仅收录防御性证据、评估边界，不包含有害行为构造方法或训练素材。已补核主要技术方法和结果附录，逐字实例与全部附录未通读，保持 draft。

## 局限

合成、小规模、单轮行为，判官依赖、重训不稳定、多行为计分；未验证实体机器人效果。

## 结论

微调副作用是独立的上线验收对象，需要保留跨模型、跨域和多项行为证据，而不是简单用任务成功率替代。

## 关联页面

- [微调副作用监测](../methods/finetuning-side-effect-audit.md)
- [AI 基准评估](../methods/ai-benchmark-evaluation.md)
- [SFT](../concepts/supervised-fine-tuning.md)
- [异常泛化研究](./paper-weird-generalization-inductive-backdoors.md)

## 参考来源

- [原文归档](../../sources/papers/dsse-arxiv-2611-06324.md)

## 推荐继续阅读

- [Transluce 监督预测](https://transluce.org/finetuning-effect-prediction)
