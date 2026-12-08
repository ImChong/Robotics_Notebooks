---
type: entity
tags: [entity, langchain-ai, org, llm-agents, open-source]
status: complete
updated: 2026-12-07
summary: "langchain-ai 是 LangChain 公司官方 GitHub 组织：维护 LangChain、LangGraph、Deep Agents 等 OSS 主线及大量集成外迁仓库。"
related:
  - ./langchain.md
  - ./langgraph.md
  - ./langsmith.md
  - ./deep-agents.md
sources:
  - ../../sources/repos/langchain-ai-org.md
  - ../../sources/sites/langchain-com-ecosystem.md
  - ../../sources/repos/langchain-overview.md
original:
  - ../../sources/repos/langchain-overview.md
---

# langchain-ai（GitHub 组织）

**[langchain-ai](https://github.com/langchain-ai)** 是 LangChain 公司的官方 GitHub 组织，托管 **agent 工程栈 OSS 主线** 与众多 **`langchain-*` 集成仓库**（Google/AWS 等 provider 集成多已 **外迁** 至组织内独立 repo）。

## 一句话定义

**LangChain 公司产品（langchain.com）背后的开源发布主体与集成仓库集合。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LC | LangChain | 组织 flagship 框架仓 |
| LG | LangGraph | 有状态编排仓 |
| OSS | Open Source Software | 主线框架 MIT 开源 |
| SaaS | Software as a Service | LangSmith 等为商业层 |

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["模型与工具集成"]
    N1["LangChain"]
    N2["LangGraph 状态编排"]
    N3["Deep Agents"]
    N4["Agent 执行"]
    N5["LangSmith tracing 与评测"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N2
```

## 本知识库已入库主线

| 实体页 | 仓库 |
|--------|------|
| [LangChain](./langchain.md) | [langchain-ai/langchain](https://github.com/langchain-ai/langchain) |
| [LangGraph](./langgraph.md) | [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) |
| [Deep Agents](./deep-agents.md) | [deepagents](https://github.com/langchain-ai/deepagents) · [deepagentsjs](https://github.com/langchain-ai/deepagentsjs) |
| [LangSmith](./langsmith.md) | 商业产品（无单一 OSS 主仓） |

教程：[deep-agents-from-scratch](https://github.com/langchain-ai/deep-agents-from-scratch) 见 [Deep Agents](./deep-agents.md) 参考来源。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 应用
  participant F as create_agent
  participant G as 编译后的状态图
  participant M as 模型节点
  participant T as 工具节点
  U->>F: 传入模型、工具与中间件
  F->>G: 组装并编译状态图
  U->>G: 调用图并提供消息
  G->>M: 得到模型消息
  G->>T: 存在工具调用时按路由执行
  T->>G: 追加结果等待下一模型轮
```

图选用生态中的 LangChain v1 create_agent 入口，说明模型与工具之间的调度边界。

> 核对依据（2026-12-07）：[`langchain-ai/langchain@e33e22fd`](https://github.com/langchain-ai/langchain/tree/e33e22fd9fb5c12db39b26fe85f05e7539e16fff) 的 [`libs/langchain_v1/langchain/agents/factory.py`](https://github.com/langchain-ai/langchain/blob/e33e22fd9fb5c12db39b26fe85f05e7539e16fff/libs/langchain_v1/langchain/agents/factory.py)。

## 为什么重要

分开选择模型和工具接口、状态编排及追踪组件，可以单独验证机器人任务的决策与执行边界。

## 工程实践

根据项目所需接口分别锁定 LangChain、LangGraph 和 LangSmith 的版本。

## 局限

组织级入口覆盖多个实现，接口和持久化语义应以对应项目的文档为准。

## 关联页面

- [LangChain](./langchain.md)
- [LangGraph](./langgraph.md)
- [Deep Agents](./deep-agents.md)
- [LangSmith](./langsmith.md)
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：对应组织主线框架（如 LangGraph）用于构建智能体任务分解与状态反馈循环的核心范式。
- [Agent Tool-use Interface · 智能体工具调用接口](../methods/agent-tool-use-interface.md)：对应其大量 `langchain-*` 集成仓库所围绕的模型外部工具调用与接口标准化机制。

## 参考来源

- [官方仓库原始资料](../../sources/repos/langchain-overview.md)

- [`sources/repos/langchain-ai-org.md`](../../sources/repos/langchain-ai-org.md)
- [`sources/sites/langchain-com-ecosystem.md`](../../sources/sites/langchain-com-ecosystem.md)

## 推荐继续阅读

- [GitHub: langchain-ai](https://github.com/langchain-ai)
- [langchain.com](https://www.langchain.com/)
