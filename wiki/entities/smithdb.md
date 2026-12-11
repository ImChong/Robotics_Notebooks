---
type: entity
project_id: smithdb
project: https://www.langchain.com/blog/introducing-smithdb
tags: [agent-engineering, langsmith, observability]
status: complete
updated: 2026-11-30
summary: "用对象存储支撑分布式轨迹写入、树查询、筛选和全文搜索。"
sources:
  - ../../sources/blogs/langsmith-smithdb-official.md
original:
  - ../../sources/blogs/langsmith-smithdb-official.md
related:
  - ./langsmith.md
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/agent-planning-feedback.md
---

# SmithDB · 面向智能体轨迹的数据库

## 一句话定义

用对象存储支撑分布式轨迹写入、树查询、筛选和全文搜索。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| LLM | Large Language Model | 智能体调用或评估所用的语言模型 |
| SDK | Software Development Kit | 记录、访问或处理轨迹的开发接口 |
| PII | Personally Identifiable Information | 在日志中需要最小化或脱敏的个人信息 |

## 为什么重要

长时间运行的 span 会分批产生事件，回复、图片和工具结果又比常见应用日志更大。

## 核心原理

按租户分区和时间桶缓冲写入，写成不可变 LSM 段；元存储记录段边界和更新/删除向量；查询按时间窗口渐进扫描，合并事件，按需取大字段；时间分层 compaction 处理段合并和过期数据。

```mermaid
flowchart LR
  A["分批到达的 span 事件"] --> B["不可变 LSM 数据段"] --> C["对象存储和元存储"] --> D["查询、缓存与延迟取大字段"]
  C --> E["分层 compaction"]
```

## 工程实践

官方发布文给出 P50：轨迹树 92 ms、全文搜索 400 ms、运行过滤 82 ms。自测时另记录 P95/P99、吞吐量、查询范围以及冷热缓存，勿把发布数字当 SLA。

图示是官方资料层面的数据流，不是托管后端的已验证源码调用时序。

### 源码运行时序图

**不适用**：LangSmith SmithDB 官方技术博客介绍闭源托管数据库架构，未开放服务端源码。

## 局限与风险

数据库源码未在发布文找到；对象持久存储不代表所有区或自托管版本配置相同。逻辑删除与底层段重写也不是同一时点。

## 关联页面

- [LangSmith 平台](./langsmith.md)
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)
- [agent-lake](./agent-lake.md)

## 参考来源

- [原文归档](../../sources/blogs/langsmith-smithdb-official.md)

## 推荐继续阅读

- [官方原文](https://www.langchain.com/blog/introducing-smithdb)
