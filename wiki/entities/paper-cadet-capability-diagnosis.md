---
type: entity
project_id: cadet-capability-diagnosis
arxiv: "2609.38851"
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-15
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
| SCM | Structural Causal Model | 任务依赖的结构因果模型 |
| NC / IC / RC | Natural / Intrinsic / Resilience Capability | 三种前提条件下的能力 |

## 为什么重要

干预衡量的是该任务分解和输入协议下的变动，不是模型内部机制的直接证明。

## 核心机制

将每个多模态组合任务拆成带依赖的单元任务，使评测能量化上游失误传播。在同一目标问题上分别留空、提供正确前提、提供错误前提，得到自然能力 NC、内禀能力 IC、错误前提下能力 RC。固定其余前提状态后，对单一前提的改变给出 N-Score 与 S-Score；附录 A 说明作为必要性及充分性概率下界的条件。

```mermaid
flowchart LR
  x["组合多模态任务"] --> g["单元任务及依赖图"]
  g --> i["为指定前提注入正确、错误或留空"]
  i --> m["同一模型回答目标问题"]
  m --> s["统计 NC、IC、RC 及前提贡献"]
```

## 实验与评测

- CADET 有 10 类任务、46 个单元任务、逾 33,000 条标注问题。12 个模型按同一依赖图评测；43 个结构化单元任务优先规则评分，其中 98.03% 的回答直接由确定性比对判定（附录 C）。
- 作者测得在认知类任务中，正确前提消除约 **54%** 的自然失败。对其选定的关键前提，单独供给其中最重要一项，可取得全前提增益的约 **84%**。
- 附录 D 比较有图文与纯文本前提、仅重复前提问题等设置。马尔可夫链单元任务另按步骤展开，避免和一般单元任务混报。

## 与其他工作对比

- **vs 端到端复合任务总分评测**：常规基准只报告最终准确率，无法区分「上游前提算错导致的级联失败」与「前提正确时当前模块仍不会做」；CADET 通过三态前提干预（NC / IC / RC）与 N-Score / S-Score 将两类误差解耦。
- **vs 纯文本前提与重复前提对照（附录 D）**：在同一视觉输入与目标问题下比较图文前提、纯文本前提及仅重复前提问题，验证增益来自有效前提信息而非提示词重复。
- **vs 常规多模态 / 具身基准（[AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)）**：定位为因果能力诊断框架，与 [具身智能体评测方法](../methods/embodied-agent-benchmarking.md) 的闭环成功率评测互补。

## 结论

这套干预可以区分前提导致的级联错误与前提正确后仍然存在的剩余错误，判断依赖于任务图和注入协议。

- 同时报自然能力、正确前提下能力和错误前提下能力。
- 看关键前提的边际贡献，别依赖子任务原始准确率给它排序。
- 保留同一视觉输入、目标问题和评分规则，并标注改动的前提及未建模因素。

## 工程实践与局限

附录 E 的结构因果模型是评测者定义的任务依赖。干预量估计适用于声明的前提集合，不能映射为模型的内部计算步骤。不同提示位置、视觉标记和数据分布需要重验。

## 源码运行时序图

**不适用**。论文与附录列出问题构造、评测提示和原始素材来源，未提供可运行的作者评测仓库入口。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [论文与核对记录](../../sources/papers/cadet-capability-diagnosis-arxiv.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2609.38851)
