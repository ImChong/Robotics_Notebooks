---
type: entity
project_id: gbrain
project: https://gbrain.io/
code: https://github.com/garrytan/gbrain
repository_owner: garrytan
status: complete
updated: 2026-12-26
tags: [repo, llm-agents, agent-memory, knowledge-graph, rag, mcp, agent-infrastructure]
summary: "GBrain（MIT）以 Markdown、类型图及 PostgreSQL/PGLite 索引为基础，通过 MCP/CLI 共享 Agent 外部记忆；免费本地词法/图检索，可选向量和重排，合成基准显示规模及错误记忆仍有限制。"
original: ../../sources/repos/gbrain.md
sources:
  - ../../sources/repos/gbrain.md
related:
  - ../concepts/agent-memory-and-dreaming.md
  - ../concepts/model-context-protocol.md
  - ../concepts/llm-wiki-karpathy.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-tool-use-interface.md
  - ./hermes-agent.md
  - ./openclaw.md
  - ./openviking-context-database.md
  - ./paper-cognition-on-graph.md
---

# GBrain：跨 Agent 的可追溯 Markdown 记忆层

## 一句话定义

在 Agent 外部维护可读写、可索引、可引用的 Markdown 知识库，用关键词、可选语义向量和类型化图关系检索跨会话经验，再通过 CLI 或 MCP 把证据交给不同 Agent。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCP | Model Context Protocol | 为多个智能体暴露工具及资源接口 |
| RAG | Retrieval-Augmented Generation | 从外部资料取证再生成 |
| RRF | Reciprocal Rank Fusion | 融合不同召回路径排名 |
| FTS | Full-Text Search | 文本索引及关键字查询 |
| HNSW | Hierarchical Navigable Small World | 向量近邻检索索引 |
| ACL | Access Control List | 用户及资料可见性约束 |

## 为什么重要

一个机器人研发智能体如果能在下次会话查到实机标定决策、固件改版、动作策略失败条件及对应实验日志，就不必反复试错。GBrain 提供的是这种**跨 Agent、可引用的外部文字记忆基础设施**；与 [Hermes Agent](./hermes-agent.md) / [OpenClaw](./openclaw.md) 作为执行框架互补，和 [OpenViking](./openviking-context-database.md) 的上下文数据库均需单独评估实际检索正确性。它不是可运行的机器人策略、3D 地图或控制器。

## 核心原理

1. **存储和索引分开：** Markdown、frontmatter 与双链可作为版本化的原始记录；每个 brain 是一个数据库，每个 source 是库内命名资料集合，slug 按 source 区分。DB-only 内容及版本记录不是 Markdown 自动备份的范围。
2. **确定性抽取：** `importFile` 解析文本、构建 chunk、写页和索引；`extractImportLinks` 在后置阶段从 wikilinks 与前置元数据抽取类型边。外部输入不能自动等价为用户授权，页写入成功也不表示图已更新。
3. **多路检索：** 词法（SQL 全文/标题）、关系检索，配置 provider 后可加入向量召回；按页融合 RRF（不同 source 的同名页隔离），结构扩展、去重及可选交叉编码重排。无 embedding provider 时有 keyword-only 路径。排序分不是事实正确性概率。
4. **纠正及访问边界：** 保留来源、旧记录与修订关系，查询根据访问权限和可见性筛选，Agent 可判断证据缺口。权限、有效时间、来源可信度必须单独验证；旧结论不会仅因被引用而变正确。

## 流程总览

```mermaid
flowchart LR
  A["Markdown / 实验记录 / 会话"] --> B["解析、哈希与分块"]
  B --> C["PGLite 或 PostgreSQL 页面索引"]
  B --> D["后置类型图抽取"]
  D --> C
  B --> E["可选 embedding"]
  E --> C
  F["跨会话 Agent / CLI / MCP"] --> G["权限与查询范围"]
  G --> H["词法、关系及可选向量召回"]
  C --> H
  H --> I["RRF 融合、去重、可选重排"]
  I --> J["来源、片段与证据缺口"]
  J --> F
```

## 源码运行时序图

固定版本 `61dc3806`：读取链来自 `src/mcp/server.ts`、`dispatch.ts`、`core/ops/search.ts` 与 `core/search/hybrid.ts`，并核对 `import.ts`、`import-file.ts` 和 `import-links.ts`。

```mermaid
sequenceDiagram
  autonumber
  participant A as Agent / MCP client
  participant M as MCP server / dispatchToolCall
  participant O as query operation
  participant H as hybridSearchCached / hybridSearch
  participant E as BrainEngine
  A->>M: query 与 source 参数
  M->>M: 验证调用身份与读取权限
  M->>O: 受限的查询上下文
  O->>H: 词法查询、类型/日期/权限范围
  H->>E: 关键词、标题和关系候选
  opt 配置了向量 provider
    H->>E: 向量近邻候选
  end
  E-->>H: 多路候选
  H->>H: 融合、结构扩展、去重、可选重排
  H-->>O: 检索片段与元数据
  O-->>M: 受限结果
  M-->>A: 引用的证据，由 Agent 综合
```

`hybridSearchCached` 是公开包装入口，当前源码明确语义结果缓存复用暂停；上方没有把任何远程内容直接当指令。写入路径的索引和关系抽取可能异步，应该查验投影完成而非只检查写入回执。

## 工程实践

| 选择 | 建议与边界 |
|---|---|
| 单人验证 | macOS/Linux + Bun 1.4.4+，本地 PGLite 默认无密钥词法与图检索；可用官方虚构公司样本。不需要导入任何私人会话。 |
| 多人共享 | PostgreSQL + pgvector，MCP HTTP 与成员访问范围；验证不同 source、角色及私有页读取。PGLite 单写者，不能直接当多机共享数据库。 |
| 带模型检索 | 可选 embedding 和 reranker 服务；需核对数据出域、费用、模型版本与查询预算。CLI 生成式综合还需聊天模型，或由接入 Agent 进行综合。 |
| 文件保全 | strict Git 源适合受 review 的知识笔记；只读镜像可避免越权修改；仍需 DB 备份以保全 DB-only 数据及索引之外的历史状态。 |
| 机器人研发 | 建议记录机器人/固件/策略版本、实验环境、时间、成功/失败条件与原始日志链接；检索出的实验结论不能覆盖现场传感器或硬件安全互锁。 |

官方 repo MIT 自托管（GitHub 安装，不是同名 npm 包）；托管 gbrain.io 另行授权、收费。Rust 旧 addon 实验性且默认关，rust-next 尚在开发。未安装至本机或连接账户；仓库示例与代码完整性不代表部署成功。

### 评测与对比

12 月 14 日正式版本 v0.60.844.0 的作者报告（PostgreSQL 16 + pgvector、三模型、共 1,728 次、10 万合成记录时每模型 36 题，其中一半为拒答）：

| 检索条件 | 每模型总分 | 历史依赖题 |
|---|---:|---:|
| 无记忆 / keyword search | 18/36 (50.0%) | 0/18 |
| keyless query | 24/36 (66.7%) | 6/18 |
| Voyage embedding + rerank query | 25/36 (69.4%) | 7/18 |
| 隔离原型（非正式产品） | 34/36 (94.4%) | 16/18 |

正式版付费路径相对无密钥仅多 1/36，Holm 校正 p=1.000。三模型汇总 33/33 历史依赖错误属于检索没有找到证据；独立时间截止回归还出现未来 supersedes 边影响旧记录的排名（3→9），不能以冻结数据集的零泄漏抵消失败。**94.4% 并非产品得分。**

12 月 23–24 日 v0.60.883.0 的合成虚假声明评测：默认安装工具配置**加付费 embedding 与 rerank**后，4 模型共 200 个回答复述错误信息 22/200 对比 plain Postgres 39/200（少 8.5pp），Opus 5.6 均为 6/50；每正确回答成本为 2.2–4.2 倍（未含 GBrain embedding/rerank）。双方的检索和写入工具并不相同，合成数据无真事实更改，不能归因某单一信任组件，更不是安全证明。两项报告均为项目方实验，不是固定 master 0.60.889.0 的复测。

## 局限与风险

- 大库候选预算、向量近邻拥挤、关联过期、时间截断、错误证据都可能让模型答错。直接索引用在新版本或不同语料需要重新测试。
- 私人会话、连接器与凭据的捕获必须明确授权，去敏不是完备识别；`get_page` 全文读取和搜索输出并非同一保护。更重要的是，使用外部模型时片段可能离开本地。
- 本次独立测试仅为实际 RRF 合成函数及公开 benchmark 汇总数字核对，不是完整 Bun/MCP、Postgres/PGLite 或安全测试，更无真机任务结果。

## 关联页面

- [Agent 记忆与 dreaming](../concepts/agent-memory-and-dreaming.md) / [LLM Wiki](../concepts/llm-wiki-karpathy.md)
- [MCP](../concepts/model-context-protocol.md) / [智能体工具接口](../methods/agent-tool-use-interface.md)
- [Robot Agent Harness](../methods/robot-agent-harness.md) / [具身 Agent 纵深 Stage 3](../../roadmap/depth-agentic-robotics.md)
- [Hermes Agent](./hermes-agent.md) / [OpenClaw](./openclaw.md) / [OpenViking](./openviking-context-database.md)
- [Cognition on Graph](./paper-cognition-on-graph.md)：图文问答检索，而非同一产品。

## 参考来源

- [GBrain 官方原文与固定版本核对](../../sources/repos/gbrain.md)
- [公开实测报告：规模、历史事实与时间隔离](https://github.com/garrytan/gbrain-evals/blob/940998cf820cca76f79690ee47a75c6240f3e68c/docs/benchmarks/2026-12-14-gbreal-279732.md)
- [公开实测报告：虚假声明复测](https://github.com/garrytan/gbrain-evals/blob/cedaa33dbbf4f11f5a02f20ece75e07c4ff12650/docs/benchmarks/2026-12-23-newest-models-memory-trust.md)

## 推荐继续阅读

- [项目主页](https://gbrain.io/) / [官方仓库](https://github.com/garrytan/gbrain)
- [检索设计原文](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/docs/architecture/RETRIEVAL.md)
