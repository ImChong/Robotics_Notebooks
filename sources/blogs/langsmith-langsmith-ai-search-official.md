# LangSmith AI Search · 按行为搜索轨迹 · 官方资料

- **发布方：** LangChain
- **原文：** [LangSmith AI Search · 按行为搜索轨迹](https://www.langchain.com/blog/agent-traces-ai-search-langsmith)
- **核对：** 2026-11-30，正文及功能/限制说明。
- **通读：** 已完成

SmithDB 将不同 SDK 的跟踪归一成去重 trajectory。结构化筛选候选，决策模型并行判别并流式返回。官方描述使用 8K token 预算，优先保留用户和助手的对话，保留项按原始顺序发送。

特别长的轨迹会截断；未命中不证明事件不存在。官方说明采用决策模型，没有在发布文确认服务内部固定用 Jev，不应把网关示例当作内部依赖。

- **Wiki：** [节点](../../wiki/entities/langsmith-ai-search.md)
