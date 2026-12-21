---
type: entity
tags:
  - llm-agents
  - memory
  - rag
  - open-source
  - mcp
status: complete
updated: 2026-12-21
repository_owner: hindsightai
code: https://github.com/hindsightai/hindsight
related:
  - ./ecc.md
  - ./hermes-agent.md
  - ./deep-agents.md
  - ./agent-reach.md
  - ../concepts/ai-agent-evaluation.md
  - ../../schema/ingest-workflow.md
sources:
  - ../../sources/papers/hindsight-arxiv-2512-12818.md
  - ../../sources/repos/hindsight.md
  - ../../sources/sites/hindsight-vectorize.md
summary: "MIT 开源的智能体记忆服务，把交互转换为带时间和实体的记录，通过多路检索与模型综合为后续任务提供上下文；不更新底座权重。"
original:
  - ../../sources/papers/hindsight-arxiv-2512-12818.md
  - ../../sources/repos/hindsight.md
  - ../../sources/sites/hindsight-vectorize.md
---

# Hindsight：智能体的结构化长期记忆 | Hindsight: Structured Long-Term Agent Memory

[官方仓库](https://github.com/hindsightai/hindsight) · [文档](https://hindsight.ai/oss/) · [技术报告](https://arxiv.org/abs/2512.12818v1) · [官方评测](https://benchmarks.hindsight.ai/)

原仓库 `vectorize-io/hindsight` 跳转至 `hindsightai/hindsight`，不是两个项目。

## 一句话定义

智能体用独立的记忆库留存经授权的事实、经历和纠正，在后续任务中检索证据或综合答案；这里的学习主要是记忆状态变化，不是训练底座权重。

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
| GitHub 快照（2026-12-21） | 75,499 星，9,278 forks（热度，不是实测质量） |
| 基准 | [Hindsight Benchmarks](https://benchmarks.hindsight.ai/)（LongMemEval 等） |

## 为什么重要（对本知识库读者）

- **LLM Wiki 维护：** 多次 ingest 的 **教训、lint 踩坑、选型结论** 适合 ** retain 到 memory bank** 而非只留在 chat；与 [Karpathy 模式](../concepts/llm-wiki-karpathy.md)「写回 wiki」互补 — wiki 是 canonical，Hindsight 是 **会话间 Agent 私有经验**。
- **运行时对照：** [Hermes Agent](hermes-agent.md) 自带记忆/技能；[Deep Agents](deep-agents.md) 偏文件系统；Hindsight 是 **独立 memory 微服务**。
- **编码 Agent：** `npx skills add ... --skill hindsight-docs` 供 Cursor/Claude 边写边查文档。

## 核心操作（概念）

| 操作 | 含义 |
|------|------|
| **retain** | 把接入端明确提交的对话、工具反馈等抽取成事实和经历，带时间与实体索引写入指定 bank；服务不会自动读取任意应用日志 |
| **recall** | 结合向量、关键词、实体图与时间检索，用倒数排名融合与可配置重排筛选，再按 token 预算返回 |
| **reflect** | 在检索证据上用模型综合回答；当前产品的后台 observations 归并与 mental models/pages 刷新不要等同于每次 Reflect 都写回数据 |

## 评测与证据边界

| 来源 | LongMemEval-S | LoCoMo | 口径 |
| --- | --- | --- | --- |
| 2025 年 v1 论文，表 3–4 | 91.4% | 89.61% | Gemini-3 Pro 作为最终答案生成器，不是整个记忆栈都用 Gemini；裁判使用 GPT-OSS-120B |
| 作者团队 2026 年 3 月 [AMB 更新](https://github.com/hindsightai/hindsight/blob/main/hindsight-docs/blog/2026-03-23-agent-memory-benchmark.mdx) | 94.6% | 92.0% | 后续作者报告，不是原论文数字，也不是当前排名保证；[LoCoMo 官方说明](https://hindsight.ai/articles/locomo-benchmark-explained) 对应 v0.4.19 单查询模式 |

README 把复测归于 Virginia Tech 与 The Washington Post 的研究合作者；两家机构都出现在论文作者署名中。没有查到与项目无关的团队在相同条件下复现 94.6% / 92.0% 的独立报告，也不把服务支持 Groq 模型等同于 Groq 或 NVIDIA 团队确认部署。

官方 [FAQ](https://hindsight.ai/oss/faq) 的典型 **Recall** 是不重排 50–100 ms、重排 200–500 ms；不是端到端问答，也不是 Reflect 或后台写入的延迟承诺。

## 源码运行时序图

依据固定提交 [f84c89b4 的 Node 入口](https://github.com/hindsightai/hindsight/blob/f84c89b455a0fb0a030ecbdb8c5f77eef4df6af2/hindsight-all-npm/src/server.ts) 与同提交 `src/index.ts`，静态核对；未运行服务。启动包装器与 API 客户端是不同包。

```mermaid
sequenceDiagram
  autonumber
  participant Host as "Node / Agent 宿主"
  participant Srv as "HindsightServer (hindsight-all-npm/src/server.ts)"
  participant Embed as "hindsight-embed (uvx / daemon)"
  participant Client as "@vectorize-io/hindsight-client"
  Host->>Srv: new HindsightServer(opts).start()
  Srv->>Embed: 执行 profile create <name> --merge --port <port>
  Srv->>Embed: 执行 daemon --profile <name> start
  loop 轮询 /health 至 readyTimeoutMs (默认30s)
    Srv->>Embed: GET /health，等待 HTTP 成功
  end
  Host->>Client: 通过 getBaseUrl 创建独立 HTTP 客户端
  Client->>Embed: 按 bank 调用 retain、recall 或 reflect
  Host->>Srv: 结束时调用 stop() 停止守护进程
```

## 工程实践

- **本地无云自托管：** 可用 Docker `images.hindsight.ai/hindsight:latest`（API `:8888` / UI `:9999`）或 Python/NPM 嵌入式包装器在本地运行；与业务代码解耦，客户端通过 `getBaseUrl()` 访问。
- **权限与配置边界：** 生产集成时建议显式固定 `profile` 名称与环境变量传入，避免多 Agent 并发写同一本地存储目录引发锁竞争。

## 局限

- 自托管与选用本地模型是两件事。保留数据库卷，按部署选择本地模型或托管模型；外部服务可能单独收费，也可能接收写入内容。换模型不必丢库，但更换向量模型应检查重建索引要求；效果不保证不变。
- [编码 Agent 集成](https://hindsight.ai/oss/sdks/integrations/coding-agents) 可把项目历史或会话写入对应 bank；[OpenClaw](https://hindsight.ai/oss/sdks/integrations/openclaw) 有单独插件，[MCP](https://hindsight.ai/oss/developer/mcp-server) 是另一个接入接口。不要把安装文档 Skill、启用记忆 hooks 和配置 MCP 混成同一操作。
- 基准分数字段随时间更新，选型以 **live benchmark 站点 + 自家任务** 为准。
- 与 wiki **源文件真相** 冲突时，以 git 中 markdown 为准。

## 关联页面

- [Agent Memory and Dreaming](../concepts/agent-memory-and-dreaming.md) — 区分前台召回和后台整理。
- [ECC](ecc.md) — harness 内 continuous learning
- [Hermes Agent](hermes-agent.md) — 一体化 Agent OS
- [Deep Agents](deep-agents.md) — LangChain 系 harness 记忆
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：通过 retain–recall–reflect 机制将历史执行经验转化为可检索记忆以持续改进后续规划。
- [Agent Tool-use Interface · 智能体工具调用接口](../methods/agent-tool-use-interface.md)：提供标准 MCP Server 与 API 接口，使各类智能体可在多会话间持久化读写结构化记忆。

## 参考来源

- [论文原文归档](../../sources/papers/hindsight-arxiv-2512-12818.md)
- [Hindsight 仓库归档](../../sources/repos/hindsight.md)
- [hindsight.vectorize.io 站点归档](../../sources/sites/hindsight-vectorize.md)
- [vectorize-io/hindsight（GitHub）](https://github.com/vectorize-io/hindsight)

## 推荐继续阅读

- 上游 [Quick Start](https://github.com/vectorize-io/hindsight#quick-start)（Docker）
- [Hindsight Cookbook](https://hindsight.vectorize.io/cookbook)
