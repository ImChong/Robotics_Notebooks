---
type: entity
project_id: langsmith-ai-search
project: https://www.langchain.com/blog/agent-traces-ai-search-langsmith
tags: [agent-engineering, langsmith, observability]
status: complete
updated: 2026-11-30
summary: "用结构化条件先缩小轨迹候选，再用决策模型逐条判断是否发生了指定行为。"
sources:
  - ../../sources/blogs/langsmith-langsmith-ai-search-official.md
original: ../../sources/blogs/langsmith-langsmith-ai-search-official.md
related:
  - ./langsmith.md
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/agent-planning-feedback.md
---

# LangSmith AI Search · 按行为搜索轨迹

## 一句话定义

用结构化条件先缩小轨迹候选，再用决策模型逐条判断是否发生了指定行为。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| LLM | Large Language Model | 智能体调用或评估所用的语言模型 |
| SDK | Software Development Kit | 记录、访问或处理轨迹的开发接口 |
| PII | Personally Identifiable Information | 在日志中需要最小化或脱敏的个人信息 |

## 为什么重要

向量距离能找到相似主题，却不一定能区分“说完成了”和“工具实际完成了”。

## 核心原理

SmithDB 将不同 SDK 的跟踪归一成去重 trajectory。结构化筛选候选，决策模型并行判别并流式返回。官方描述使用 8K token 预算，优先保留用户和助手的对话，保留项按原始顺序发送。

```mermaid
flowchart LR
  A["轨迹归一与去重"] --> B["结构化候选筛选"] --> C["按预算组装轨迹"] --> D["决策模型逐条判断"] --> E["流式证据候选"]
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

优先筛项目、时间和失败标签，再用自然语言追查现象。判断是否忽略工具错误时要回看原始工具输出，不能直接依赖语义搜索。

图示是官方资料层面的数据流，不是托管后端的已验证源码调用时序。

## 局限与风险

特别长的轨迹会截断；未命中不证明事件不存在。官方说明采用决策模型，没有在发布文确认服务内部固定用 Jev，不应把网关示例当作内部依赖。

## 关联页面

- [LangSmith 平台](./langsmith.md)
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)
- [agent-lake](./agent-lake.md)

## 参考来源

- [原文归档](../../sources/blogs/langsmith-langsmith-ai-search-official.md)

## 推荐继续阅读

- [官方原文](https://www.langchain.com/blog/agent-traces-ai-search-langsmith)
