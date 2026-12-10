---
type: entity
project_id: langsmith-insights
project: https://docs.langchain.com/langsmith/insights
tags: [agent-engineering, langsmith, observability]
status: complete
updated: 2026-11-30
summary: "从抽样的历史轨迹建立分类，对抽样到的新对话持续归类并做趋势汇总。"
sources:
  - ../../sources/sites/langsmith-langsmith-insights-official.md
original: ../../sources/sites/langsmith-langsmith-insights-official.md
related:
  - ./langsmith.md
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/agent-planning-feedback.md
---

# LangSmith Insights · 持续追踪使用趋势与失败类型

## 一句话定义

从抽样的历史轨迹建立分类，对抽样到的新对话持续归类并做趋势汇总。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| LLM | Large Language Model | 智能体调用或评估所用的语言模型 |
| SDK | Software Development Kit | 记录、访问或处理轨迹的开发接口 |
| PII | Personally Identifiable Information | 在日志中需要最小化或脱敏的个人信息 |

## 为什么重要

个案搜索和监测趋势是两件事；同一个分类在不同时间的样本占比可以提示问题正在变多。

## 核心原理

默认从近 7 天取最多 500 条建立初始类别；抽样的新对话进入分类，线程默认空闲 10 分钟后处理。刷新分类不会给已有记录重打标签。

```mermaid
flowchart LR
  A["近期轨迹样本"] --> B["生成分类"] --> C["新对话抽样归类"] --> D["按类别趋势与原轨迹复核"]
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

监测时把采样率、筛选条件和分类版本写进图表备注。自托管持续模式文档要求 v0.18+ 与 SmithDB；其他版本按文档使用批量报告。

图示是官方资料层面的数据流，不是托管后端的已验证源码调用时序。

## 局限与风险

抽样计数不是总流量；分类刷新后类别口径可能改变，跨版本比较宜加标记。未验证不同订阅与区域部署。

## 关联页面

- [LangSmith 平台](./langsmith.md)
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)
- [agent-lake](./agent-lake.md)

## 参考来源

- [原文归档](../../sources/sites/langsmith-langsmith-insights-official.md)

## 推荐继续阅读

- [官方原文](https://docs.langchain.com/langsmith/insights)
