---
type: entity
project_id: agent-lake
project: https://www.langchain.com/blog/the-agent-lake
tags: [agent-engineering, langsmith, observability]
status: complete
updated: 2026-11-30
summary: "把智能体轨迹及可验证业务结果存成可共用的数据，再用搜索、评测和训练改进智能体。"
sources:
  - ../../sources/blogs/langsmith-agent-lake-official.md
original: ../../sources/blogs/langsmith-agent-lake-official.md
related:
  - ./langsmith.md
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/agent-planning-feedback.md
---

# The Agent Lake · 智能体轨迹数据湖

## 一句话定义

把智能体轨迹及可验证业务结果存成可共用的数据，再用搜索、评测和训练改进智能体。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| LLM | Large Language Model | 智能体调用或评估所用的语言模型 |
| SDK | Software Development Kit | 记录、访问或处理轨迹的开发接口 |
| PII | Personally Identifiable Information | 在日志中需要最小化或脱敏的个人信息 |

## 为什么重要

单条轨迹只能帮助排查一次问题；将轨迹和真实结果关联，才能找出重复问题并衡量改动是否有用。

## 核心原理

轨迹按运行和会话归集，结果包括用户反馈、外部系统结果、人工标注和评审模型代理信号。结果和会话可多对多，例如代码任务与合并 PR。SmithDB 保存记录，AI Search 找个案，Insights 看趋势，Engine 形成改进候选，SmithTune 对筛出来的好示范做后训练。

```mermaid
flowchart LR
  A["Trace、thread 与外部结果"] --> S["SmithDB 共享轨迹"] --> B["搜索、趋势与评测"] --> C["修复或筛选训练样本"] --> D["回归与上线后结果"] --> A
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

优先记录业务事件和分母；给评审模型留人工校准集，不把点赞或合并率当作唯一成功指标。先复核失败与修订效果，再决定是否把样本用于训练。

图示是官方资料层面的数据流，不是托管后端的已验证源码调用时序。

## 局限与风险

Agent Lake 是架构概念，不是单独开源数据库或第三方验证结果。原文的处理规模与内部评测均来自厂商。

## 关联页面

- [LangSmith 平台](./langsmith.md)
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)
- [smithdb](./smithdb.md)
- [langsmith-ai-search](./langsmith-ai-search.md)
- [langsmith-insights](./langsmith-insights.md)
- [langsmith-engine](./langsmith-engine.md)
- [smithtune](./smithtune.md)
- [typesafe-jev](./typesafe-jev.md)

## 参考来源

- [原文归档](../../sources/blogs/langsmith-agent-lake-official.md)

## 推荐继续阅读

- [官方原文](https://www.langchain.com/blog/the-agent-lake)
