# SmithTune · 从智能体轨迹到监督微调 · 官方资料

- **发布方：** LangChain
- **原文：** [SmithTune · 从智能体轨迹到监督微调](https://www.langchain.com/blog/langsmith-fine-tuning)
- **核对：** 2026-11-30，正文及功能/限制说明。
- **通读：** 已完成
- **源码快照：** [MIT，96ed441](https://github.com/langchain-ai/smithtune/tree/96ed4411534772ac6a62b3f8986b612580be99be)

导出 trajectory，检查工具上下文、数据权利和长度，分开训练与留出数据；评估基座和微调模型重放同一上下文。官方发布支持 Fireworks 与 Baseten；CLI 编排任务，不在本地完成 GPU 训练。

回放拟合不等同于真实任务成功；训练与评测都可能触发第三方费用，保留人工确认。未运行外部训练或上传数据。

- **Wiki：** [节点](../../wiki/entities/smithtune.md)
