---
type: entity
project_id: openai-gpt-6-2-chatgpt-system-card
title: "GPT-6.2 ChatGPT 系统卡 | GPT-6.2 in ChatGPT System Card"
project: https://deploymentsafety.openai.com/gpt-6-2-chatgpt
tags: [system-card, openai, evaluation, alignment]
status: complete
updated: 2026-12-06
summary: "记录 11 月 23 日 ChatGPT 聊天版本的风险评估、防护和行为测试，明确模型能力和部署后的受约束行为是两类证据。"
original: ../../sources/sites/openai-gpt-6-2-chatgpt-system-card.md
sources:
  - ../../sources/sites/openai-gpt-6-2-chatgpt-system-card.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
  - ./openai-how-we-measure-alignment.md
  - ./paper-openai-deployment-simulation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# GPT-6.2 ChatGPT 系统卡 | GPT-6.2 in ChatGPT System Card

## 一句话定义

记录 11 月 23 日 ChatGPT 聊天版本的风险评估、防护和行为测试，明确模型能力和部署后的受约束行为是两类证据。

## 英文缩写速查

API（Application Programming Interface，应用程序编程接口）；此卡片针对 ChatGPT 聊天版本，不等同 API 产品评估。

## 为什么重要

系统卡是特定模型快照与产品设置的发布资料，不是跨产品或模型版本的通用保证。

## 核心机制

1. 先单独读能力评估和防护说明；能力评级是风险框架的分类，不能当成实际事故发生率。
2. 再看行为测试的输入、工具与判分。定向用例和对话重放在选样、观察方式及评价目标上不同。
3. 把同类测试的前序聊天版本作为对照，保留各指标方向，而不是以一个安全总分覆盖不同权衡。

下图概括资料的证据流程，不代表开源实现。

```mermaid
flowchart LR
    A["确定聊天版本与部署范围"] --> B["分别审查能力评估和防护"] --> C["阅读行为与可监测性结果"] --> D["记录对照版本和外推限制"]
```

## 评测与证据

卡片 §5.1.1.1 页报告：定向合规通过率由 GPT-6 Sol（10 月 7 日）的 76.6% 变为 GPT-6.2（11 月 23 日）的 78.1%；可操控性测试则由 60.6% 降至 48.6%。参与测试的模型使用聊天指令，但没有生产工具访问。 同一系统卡对话重放是另一套样本和标准，报告 75.5/100 对 73.5/100，不可与定向测试通过率拼成同一指标。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

阅读机器人代理的供应商系统卡时，先记录模型版本、指令、工具和产品限制，再决定哪些行为需要在自己的控制链路单独验收。

## 局限与风险

这些结果不能外推成机器人安全率、API 版本表现或生产中工具使用结果。系统卡没有随本文提供公开可复跑的完整评测工件。

## 结论

系统卡是特定模型快照与产品设置的发布资料，不是跨产品或模型版本的通用保证。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [OpenAI 如何衡量模型对齐](./openai-how-we-measure-alignment.md)
- [用部署模拟在发布前评估模型安全行为](./paper-openai-deployment-simulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照离线能力评估与部署环境约束验证边界。

## 参考来源

- [官方全文归档](../../sources/sites/openai-gpt-6-2-chatgpt-system-card.md) · [OpenAI 原文](https://deploymentsafety.openai.com/gpt-6-2-chatgpt)。

## 推荐继续阅读

- [OpenAI 如何衡量模型对齐](./openai-how-we-measure-alignment.md)
