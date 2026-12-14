---
type: entity
project_id: osreward
arxiv: "2607.28609"
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-14
summary: "用多阶段人工标注给电脑操作轨迹作参照，再分别度量完成判定、困难样本、效率及指令对齐。"
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
sources:
  - ../../sources/papers/osreward-arxiv.md
original:
  - ../../sources/papers/osreward-arxiv.md
---

# 跨平台电脑操作裁判评测 | OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models

## 一句话定义

用多阶段人工标注给电脑操作轨迹作参照，再分别度量完成判定、困难样本、效率及指令对齐。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| CUA | Computer-Using Agent | 执行图形界面任务的智能体 |

## 为什么重要

实际使用时分别看假阳性和假阴性，按平台和任务分层复核，不要只相信单个总准确率。

## 核心机制

用多阶段人工标注给电脑操作轨迹作参照，再分别度量完成判定、困难样本、效率及指令对齐。

```mermaid
flowchart LR
  question["跨平台电脑操作裁判评测"] --> method["用多阶段人工标注给电脑操作轨迹作参照，再分别度量完成判定、困难样本、效率及指令对齐"]
  method --> evidence["检查对应实验或理论假设"]
  evidence --> scope["明确哪些结论不能外推"]
```

## 实验与评测

论文发现部分视觉语言裁判倾向把失败判成成功，发布 OS-Shepherd-100K 与 9B/35B 奖励模型；30–60 倍是特定比较中的费用口径，不是推理倍速。

## 与其他方法对比

论文发现部分视觉语言裁判倾向把失败判成成功，发布 OS-Shepherd-100K 与 9B/35B 奖励模型；30–60 倍是特定比较中的费用口径，不是推理倍速。

## 工程实践与局限

实际使用时分别看假阳性和假阴性，按平台和任务分层复核，不要只相信单个总准确率。 核对原文摘要与直接支撑条目的方法、评测或理论证据；附录及其余实验尚未逐项核对。

## 结论

论文发现部分视觉语言裁判倾向把失败判成成功，发布 OS-Shepherd-100K 与 9B/35B 奖励模型；30–60 倍是特定比较中的费用口径，不是推理倍速。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [论文与核对记录](../../sources/papers/osreward-arxiv.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2607.28609)
