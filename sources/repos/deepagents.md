# Deep Agents（langchain-ai/deepagents，Python）

> 来源归档（2026-09-29）

- **标题：** Deep Agents（Python）
- **类型：** repo
- **代码：** <https://github.com/langchain-ai/deepagents>
- **产品页：** <https://www.langchain.com/deep-agents>
- **文档：** <https://docs.langchain.com/oss/python/deepagents/overview>
- **许可：** MIT
- **入库日期：** 2026-09-29
- **通读：** 已完成
- **核对范围：** 已核查 `langchain-ai/deepagents@019342e8` 中 `libs/deepagents/deepagents/graph.py`（`create_deep_agent`）与多包目录。
- **一句话说明：** *The batteries-included agent harness* — 基于 **LangGraph** 的开箱 agent：子 agent、可插拔文件系统、上下文摘要、shell、持久 memory、HITL、Skills、MCP/自定义工具。

## 开源边界

| 已发布 | 备注 |
|--------|------|
| Python 包 `deepagents` | **已开源** |
| LangSmith tracing/eval | **可选商业**；README 称 first-class 集成 |

## README 原则与特性（归纳）

- Opinionated / Extensible / Model-agnostic / Production-ready（LangGraph + LangSmith 叙事）
- Sub-agents · Filesystem backends · Context management · Shell · Persistent memory · HITL · Skills · Tools/MCP

## 对 wiki 的映射

- [`wiki/entities/deep-agents.md`](../../wiki/entities/deep-agents.md)
- JS 对照 [`deepagentsjs.md`](deepagentsjs.md) · 教程 [`deep-agents-from-scratch.md`](deep-agents-from-scratch.md)
