---
type: entity
project_id: openai-how-we-measure-alignment
title: "OpenAI 如何衡量模型对齐 | How we measure alignment"
project: https://openai.com/index/how-we-measure-alignment/
tags: [blog, openai, evaluation, alignment]
status: complete
updated: 2026-12-06
summary: "把已知风险的可重复测试、接近部署的行为观察和主动寻找未知失效组合成发布证据。"
original: ../../sources/blogs/openai-how-we-measure-alignment.md
sources:
  - ../../sources/blogs/openai-how-we-measure-alignment.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
  - ./openai-gpt-6-2-chatgpt-system-card.md
  - ./paper-openai-eval-production-behavior-gap.md
  - ./openai-model-misalignment-reporting-framework.md
  - ./paper-openai-deployment-simulation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# OpenAI 如何衡量模型对齐 | How we measure alignment

## 一句话定义

把已知风险的可重复测试、接近部署的行为观察和主动寻找未知失效组合成发布证据。

## 英文缩写速查

LLM（Large Language Model，大语言模型）；评测的外部效度指实验中的观察能否推及实际部署。

## 为什么重要

同一个分数不能同时回答已知行为是否回归、用户会遇到多少问题、以及有没有尚未发现的高影响行为。

## 核心机制

1. 以固定任务和评分标准建立已知行为基线，可比较版本并复测缓解措施。
2. 用训练监测和内部部署监测补充静态集。用近真实任务和工具环境检查外部效度，发布前可以复放脱敏上下文。
3. 把对抗审计发现当成风险存在的证据，不把它当生产发生率；验证后把可重复的失效转为回归测试。

下图概括资料的证据流程，不代表开源实现。

```mermaid
flowchart LR
    A["固定任务：监测已知风险"] --> B["部署观察或模拟：校准外部效度"] --> C["受控审计：发现未覆盖失效"] --> D["综合证据并补充回归用例"]
```

## 评测与证据

原文对照表给的是方法适用问题及限制，不是数字排行榜。静态测试可能受评测目标推断影响；生产流量会变化，防护拦截也会影响可观测的频率。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

为机器人代理的上线报告分别写固定回归集、代表性任务回放和受控异常测试的抽样规则、工具权限、判分和复核结果。

## 局限与风险

没有穷尽行为的保证，也没有可公开复跑的统一工具、原始监测记录或评测环境。一个环境中的命中结果不能替代部署覆盖。

## 结论

同一个分数不能同时回答已知行为是否回归、用户会遇到多少问题、以及有没有尚未发现的高影响行为。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [GPT-6.2 ChatGPT 系统卡](./openai-gpt-6-2-chatgpt-system-card.md)
- [智能体安全的评测与生产行为差距](./paper-openai-eval-production-behavior-gap.md)
- [OpenAI 模型不对齐事件披露框架](./openai-model-misalignment-reporting-framework.md)
- [用部署模拟在发布前评估模型安全行为](./paper-openai-deployment-simulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照静态回归评测、外部效度校准与部署审计层次。

## 参考来源

- [官方全文归档](../../sources/blogs/openai-how-we-measure-alignment.md) · [OpenAI 原文](https://openai.com/index/how-we-measure-alignment/)。

## 推荐继续阅读

- [GPT-6.2 ChatGPT 系统卡](./openai-gpt-6-2-chatgpt-system-card.md)
