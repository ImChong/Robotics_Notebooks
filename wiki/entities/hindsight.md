---
type: entity
tags:
  - llm-agents
  - memory
  - rag
  - open-source
  - mcp
status: complete
updated: 2026-12-10
related:
  - ./ecc.md
  - ./hermes-agent.md
  - ./deep-agents.md
  - ./agent-reach.md
  - ../concepts/ai-agent-evaluation.md
  - ../../schema/ingest-workflow.md
sources:
  - ../../sources/repos/hindsight.md
  - ../../sources/sites/hindsight-vectorize.md
summary: "Hindsight（vectorize-io/hindsight）是 MIT 开源的 Agent 记忆系统：强调 learn 而非只 remember，提供 retain/recall/reflect、memory banks 与 LongMemEval 基准叙事；Docker 自托管、LLM wrapper 与 MCP，2026-10 Trendshift 约 +20.6k/月。"
original:
  - ../../sources/repos/hindsight.md
  - ../../sources/sites/hindsight-vectorize.md
---

# Hindsight

**Hindsight**（[vectorize-io/hindsight](https://github.com/vectorize-io/hindsight)，文档 [hindsight.vectorize.io](https://hindsight.vectorize.io/)）是 **Agent 长期记忆与学习** 的开源栈（MIT）：相对「把聊天记录塞进 RAG」，它强调 **从经验中更新行为** — 通过 **retain / recall / reflect** 与 **observations、mental models、memory banks** 等概念组织记忆。

## 一句话定义

给 Agent 接一层 **会随使用变聪明的记忆服务**，用 **结构化 retain–recall–reflect** 替代纯向量检索对话历史。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RAG | Retrieval-Augmented Generation | 传统对话检索增强；Hindsight 自称超越其局限 |
| MCP | Model Context Protocol | 官方 MCP Server 集成路径 |
| API | Application Programming Interface | 自托管默认 8888；UI 9999 |
| LLM | Large Language Model | wrapper 可两行接入现有 Agent |

## 核心原理与流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["新经验"]
    N1["retain"]
    N2["Memory bank"]
    N3["任务查询"]
    N4["recall"]
    N5["Agent 执行"]
    N6["reflect 与归纳"]
    N0 --> N1
    N1 --> N2
    N3 --> N4
    N2 --> N4
    N4 --> N5
    N5 --> N0
    N2 --> N6
    N6 --> N2
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 论文 | [arXiv:2512.12818](https://arxiv.org/abs/2512.12818) |
| 开源状态 | **已开源** — Docker / PyPI / NPM clients |
| Stars（2026-10-01） | ~44.0k（Trendshift 约 +20.6k/月） |
| 基准 | [benchmarks.hindsight.vectorize.io](https://benchmarks.hindsight.vectorize.io/)（LongMemEval 等） |

## 为什么重要（对本知识库读者）

- **LLM Wiki 维护：** 多次 ingest 的 **教训、lint 踩坑、选型结论** 适合 ** retain 到 memory bank** 而非只留在 chat；与 [Karpathy 模式](../concepts/llm-wiki-karpathy.md)「写回 wiki」互补 — wiki 是 canonical，Hindsight 是 **会话间 Agent 私有经验**。
- **运行时对照：** [Hermes Agent](hermes-agent.md) 自带记忆/技能；[Deep Agents](deep-agents.md) 偏文件系统；Hindsight 是 **独立 memory 微服务**。
- **编码 Agent：** `npx skills add ... --skill hindsight-docs` 供 Cursor/Claude 边写边查文档。

## 核心操作（概念）

| 操作 | 含义 |
|------|------|
| **retain** | 写入新经验/事实到 memory bank |
| **recall** | 按任务检索相关记忆 |
| **reflect** | 对记忆做归纳/更新 mental model |

## 源码运行时序图

依据 `vectorize-io/hindsight` `hindsight-all-npm/src/index.ts` 与 `hindsight-all-npm/src/server.ts`（`HindsightServer`），展示嵌入式守护进程配置、启动健康检查及客户端调用 `retain/recall/reflect` 的流程。

```mermaid
sequenceDiagram
  autonumber
  participant Host as "Node / Agent 宿主"
  participant Srv as "HindsightServer (hindsight-all-npm/src/server.ts)"
  participant Embed as "hindsight-embed (uvx / daemon)"
  participant Client as "hindsight-client (HTTP :8888)"
  Host->>Srv: new HindsightServer(opts).start()
  Srv->>Embed: 执行 profile create <name> --merge --port <port>
  Srv->>Embed: 执行 daemon --profile <name> start
  loop 轮询 /health 至 readyTimeoutMs (默认30s)
    Srv->>Embed: GET http://host:port/health -> 200 OK
  end
  Host->>Client: 调用 retain / recall / reflect 读写记忆库
  Host->>Srv: 结束时调用 stop() 停止守护进程
```

## 工程实践

- **本地无云自托管：** 可直接使用 Docker `ghcr.io/vectorize-io/hindsight:latest`（API `:8888` / UI `:9999`）或 Python/NPM 嵌入式包装器在本地运行；与业务代码解耦，客户端通过 `getBaseUrl()` 访问。
- **权限与配置边界：** 生产集成时建议显式固定 `profile` 名称与环境变量传入，避免多 Agent 并发写同一本地存储目录引发锁竞争。

## 局限

- 自托管需 **Postgres 卷** 与 LLM API key；生产拓扑见官方 docs。
- 基准分数字段随时间更新，选型以 **live benchmark 站点 + 自家任务** 为准。
- 与 wiki **源文件真相** 冲突时，以 git 中 markdown 为准。

## 关联页面

- [ECC](ecc.md) — harness 内 continuous learning
- [Hermes Agent](hermes-agent.md) — 一体化 Agent OS
- [Deep Agents](deep-agents.md) — LangChain 系 harness 记忆
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：通过 retain–recall–reflect 机制将历史执行经验转化为可检索记忆以持续改进后续规划。
- [Agent Tool-use Interface · 智能体工具调用接口](../methods/agent-tool-use-interface.md)：提供标准 MCP Server 与 API 接口，使各类智能体可在多会话间持久化读写结构化记忆。

## 参考来源

- [Hindsight 仓库归档](../../sources/repos/hindsight.md)
- [hindsight.vectorize.io 站点归档](../../sources/sites/hindsight-vectorize.md)
- [vectorize-io/hindsight（GitHub）](https://github.com/vectorize-io/hindsight)

## 推荐继续阅读

- 上游 [Quick Start](https://github.com/vectorize-io/hindsight#quick-start)（Docker）
- [Hindsight Cookbook](https://hindsight.vectorize.io/cookbook)
