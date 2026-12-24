---
type: entity
project_id: nvidia-auto-ontology
repository_owner: NVIDIA
title_en: "NVIDIA Auto Ontology"
code: https://github.com/NVIDIA/auto-ontology
tags: [nvidia, repo, llm-agents, ontology, database, mcp, text-to-sql]
status: complete
updated: 2026-12-24
summary: "从数据库元数据与可用查询历史生成可审核的业务语义层，以可检索的概念、字段映射、连接和指标定义约束 Agent 的 SQL 生成，并用结果对照检验整套流程。"
original:
  - ../../sources/repos/nvidia-auto-ontology.md
  - ../../sources/repos/nvidia-auto-ontology-eval.md
  - ../../sources/blogs/nvidia-auto-ontology-2026-12-17.md
sources:
  - ../../sources/repos/nvidia-auto-ontology.md
  - ../../sources/repos/nvidia-auto-ontology-eval.md
  - ../../sources/blogs/nvidia-auto-ontology-2026-12-17.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/ai-benchmark-evaluation.md
  - ../concepts/retrieval-augmented-generation.md
  - ./google-mcp-toolbox-for-databases.md
  - ./ontology-fde.md
---

# NVIDIA Auto Ontology：自动生成业务语义层

## 一句话定义

将数据库的物理结构编译成可以审核、检索、交换的业务本体，使智能体先理解指标含义，再生成并执行 SQL，而不是每次看到表名就猜计算口径。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SQL | Structured Query Language | 查询关系数据库的表达语言 |
| MCP | Model Context Protocol | 对外提供受限的本体查询工具 |
| REST | Representational State Transfer | Web 网关的 HTTP API |
| CLI | Command-Line Interface | 编译、评测或部署的命令行入口 |
| FK | Foreign Key | 外键，定位潜在关联及连接键 |
| SSE | Server-Sent Events | 流式回传查询事件 |
| PII | Personally Identifiable Information | 需保护的个人身份信息 |
| RBAC | Role-Based Access Control | 按角色授权 |

## 核心信息

| 项目 | 核对内容 |
|---|---|
| 机构 | 英伟达（NVIDIA） |
| 官方代码 | [NVIDIA/auto-ontology](https://github.com/NVIDIA/auto-ontology) |
| 官方发布 | [2026-12-17 技术博客](https://developer.nvidia.com/blog/ground-agents-in-business-context-with-nvidia-auto-ontology/) |
| 核对版本 | [70e75e5b](https://github.com/NVIDIA/auto-ontology/tree/70e75e5b3ea1ee206a9c6e32518574e14f301016)，backend 与 MCP 包版本均 1.5.0 |
| 许可 | Apache-2.0；模型服务、数据库、第三方依赖不继承此许可 |
| 工具包 | Build、Answer、Evaluate、Exchange |
| 目标 | 结构化企业数据分析；并非机器人动作策略、实时控制器或通用自动决策系统 |

## 为什么重要

SQL 能成功执行，仍可能回答错问题：比如按照订单明细行而非完成的唯一订单计数，或把含税、未税收入混在一起。数据表是存储契约，本体则记录业务定义与映射，并允许专家在一处修订定义，让不同 Agent 复用。对于机器人舰队运维，可以把“任务完成率”“故障停机时间”“策略版本”与遥测、回合、告警、部署记录建立语义映射；这是工程迁移设想，官方没有机器人数据上的实验。

## 核心机制

| 要素 | 具体表示与边界 |
|---|---|
| 概念 | Term，名称、别名、描述 |
| 映射 | ColumnAttribute，把概念关联表与物理列 |
| 关系 | 申明的 FK、语义 FK、桥表与连接路径 |
| 指标 | SqlAttribute，存储可复用 SQL 表达式；业务粒度和单位仍需人确认 |
| 血缘 | 术语/属性到原表和列，加上生成 SQL；不等于完整时序版本血缘或形式化证明 |
| 认证 | 人工校核、标为已审阅；标签不是正确性的数学保证 |

**Build 两段：**

1. Catalog ingest 读取表、列、键、视图、可取得的 SQL 历史；更新应用 PostgreSQL 和 pgvector（仅变动文本重建 embedding），PII 自动检测默认关闭。
2. 语义编译逐表采样（通常最多 1,000 行，95% 采样值互异的启发式并非全表唯一性证明），规则加模型提出 FK、描述、术语和映射；跨表处理同族表/扩展表、语义 FK、桥表与查询历史的 SQL 属性，再逐项描述。默认语义 FK 数据检查开启，推断的连接用值验证和实际 join 探测，不能由此推导业务关系必然正确。历史 SQL 每个 Term 最多前 10 个表达式，不是热度排序。逐表新增处理不覆盖已存在 Term；fallback Term 需人工修复或重编译，默认 join 选择仍可能重算。
3. 人工测试、改写并认证，再保存/重建 embedding。认证定义在 (retrieve) 输出中优先呈现但不能保证模型采用正确口径。可通过 Ossie YAML 导入、导出模型定义；并不随之复制业务数据。

**Answer：** ReAct 推理循环先从语义向量与名称等检索、必要时补查物理 catalog 的未覆盖列，给出字段、来源、存储值和 join 路径；然后检查 SQL 引用真实、已展示的表列及只读语句，执行探查或提交最终 SQL。校验失败返回模型修复；推理结束可能输出无法回答、无 SQL 的信息性结果，或（可选）Kumo 预测。实际路由寻找包含所需表的单个 connector，多个数据源接入不代表支持任意跨引擎联邦 join。

### 方法与流程总览

```mermaid
flowchart TD
  src["数据库 schema、外键、可用查询历史"] --> ingest["SQL 抽取目录与增量 embedding"]
  ingest --> pertable["逐表统计与 LLM 术语、外键候选"]
  pertable --> cross["跨表语义关系验证与 SQL 属性"]
  cross --> onto[("PostgreSQL 语义层与 pgvector")]
  onto --> review["业务专家验证、改写、认证"]
  review --> onto
  onto <--> exchange["Ossie YAML 交换"]
  q["自然语言问题"] --> agent["ReAct Agent"]
  onto --> retrieval["检索概念、口径、字段与连接"]
  agent --> retrieval --> agent
  agent --> sqlcheck{"检查 SQL 与源库路由"}
  sqlcheck -->|通过| source["执行只读查询"]
  source --> result["返回 SQL、行、答案与步骤"]
  sqlcheck -->|错误与可重试| agent
  agent -->|无可接受查询| refuse["无法回答或信息性说明"]
  result --> evaluate["黄金 SQL 执行结果对照与修订"]
  evaluate --> review
```

四个模型角色是 REASONING（编译、ReAct、可选 PII）、NON_REASONING（追问改写、图表与可选预测/答案生成）、EMBED（索引和查询）、RERANK（桥表 SQL 属性归属，不是每次问答都重排）。默认 REASONING 与 NON_REASONING 为 Nemotron 3.5 Lightning 30B-A3B，EMBED 为 Nemotron 3.5 Embed 1B，RERANK 为 Nemotron 3.5 Rerank 8B；支持指定 OpenAI-compatible/NIM 端点，不是项目内置全部模型权重。

### 实际接口

| 层 | 入口与输入 | 输出/注意事项 |
|---|---|---|
| 编译 CLI | `python -m auto_ontology.semantic --database-name <name>` | 已配置数据源的编译结果；不是通用对话 CLI |
| MCP | 独立 FastMCP HTTP 服务 :3003 | 只读 8 工具：6 个 GET 映射 + ask_question、check_readiness |
| REST | Next.js :3000 `POST /api/chat/completions`，question，任选 conversation_id、evidence | SSE step/sql/result/error/charts（charts 条件性），[DONE]；有 conversation_id 才持久化，重叠运行返回 409 |
| 内部服务 | FastAPI :3001，Ingestion :3002 | 仅内网；共享 AUTH_SECRET，调用者经 Web 网关认证 |
| 储存 | PostgreSQL 17 + pgvector :5432 | Prisma frontend schema 与 Alembic public schema 分离 |

MCP 工具包括 search_terms、get_term、get_term_columns、get_term_sql_attributes、get_sql_attribute、describe_table、ask_question、check_readiness。当前 OpenAPI 有 127 个 HTTP operation，但 MCP 不全量开放；check_readiness 汇总语义层、连接、目录，可能因权限未验证部分事实，不验证 reasoning 模型一定可用。ask_question 返回 answer、sql、rows、row_count、truncated 与步骤摘要；MCP 层最多传 100 行，row_count 是它收到的载荷行数，不能当作未受后端截断的源表行数。服务一般为数十秒量级（官方文档描述，未独立计时）。

## 源码运行时序图

依据 [锁定的 MCP server/tools/chat 源码](../../sources/repos/nvidia-auto-ontology.md) 及 Gateway、FastAPI、ReAct 实现，展示已有语义层的一次问答：

```mermaid
sequenceDiagram
  autonumber
  participant H as MCP 客户端
  participant M as main.py / server.build_server
  participant N as Next.js chat route.ts
  participant B as FastAPI chat router
  participant R as ReactSQLAgent / run_episode
  participant P as PostgreSQL pgvector
  participant D as SQL connector
  H->>M: ask_question(question)
  M->>N: CallerAuth 带当前用户 token, POST /api/chat/completions
  N->>N: chat use 权限校验
  N->>B: SSE 请求与内部身份
  B->>B: 检查语义层、会话及 worker
  B->>R: pipeline.run_steps
  loop 有限工具调用
    R->>P: catalog.retrieve 检索语义与表字段
    P-->>R: 定义、来源、连接路径
    R->>D: check_query 后 run_sql 或 submit
    D-->>R: 查询行或错误，供下一轮修订
  end
  R-->>B: 查询/信息/拒答结果
  B-->>N: step / result / error / DONE
  N-->>M: SSE 转发
  M-->>H: chat._build_answer 结构化输出
```

MCP CLI `auto-ontology-mcp` 对应 `mcp/auto_ontology_mcp/__main__.py:main`，`FastMCP.from_openapi` 只生成白名单工具，再单独注册 streaming chat 和 readiness。编译入口走 `ingestion_service/ingest.py:run_ingest` 与 `semantic/compile.py:run_semantic_compilation`，不是每次问答重建。ReAct 默认 24 次工具调用、10 次探索 SQL（不含 submit）、单次检索新增最多 6 张表、单张宽表最多展示 25 列；最后提交可复用上次 run_sql，已无执行预算或外部判分时可能接收尚未执行的 SQL。默认关闭的 answer synthesis 可在执行后基于结果重写文字，故 SQL 正确也不能直接证明文字答案正确。

## 实验与评测

| 来源及条件 | 官方报告 / 核对 |
|---|---|
| WWI 官方文档示例 | 指定产品、州、时间的收入来自三条发票明细，合计 588.80 美元；没有广告支出则不可计算 ROAS |
| BIRD-Interact，agentic stress + follow-ups，Claude Opus 5.5 | 2026-12-10 榜单快照 #2，24.9% SR；评测代码仅 a-Interact query 类任务，非全 CRUD 管理任务 |
| BEAVER Setting 0，Claude Opus 5.5 | 同日快照 #1，14.1% execution accuracy |
| 本地源码核对 | 603 个 Python 文件 AST 解析、OpenAPI 两份 JSON 与六条白名单路由核验通过；抽取实际解析函数用合成数据验证 SSE 与 105 行裁剪为 100 行。无真实问答或模型推理测试 |

榜单是全系统、不同模型与协议的比较，不是本体本身的消融。独立 [Auto Ontology Eval](https://github.com/NVIDIA/auto-ontology-eval) 以相同模型、数据库与题目对比 schema-only 单次输出和 ontology 多轮工具系统；同一确定性执行结果判分器运行预测与 gold SQL，记录准确率及每题改善/退化。BIRD 以无序结果集合为主，BEAVER 把值字符串化、去空白再比较，空 gold 的匹配可能掩盖失败，需要额外查看非空 gold；缺失任务、超过 5% 无模型输出或未知错误时汇总默认拒绝。不能把这种全栈差值只归因于本体，也不能声称 token 效率已评估。BIRD-Interact 的多轮评测另走专用脚本，不属于这套单轮双臂。

## 工程实践

- **开放状态：** 已公开主源码、Compose、Helm 配置、MCP、REST spec 和独立评测代码；无必须下载的机器人权重。自身版本与评测仓库固定依赖不同，复现需锁定版本。
- README 给出 13 种数据源：PostgreSQL、MySQL、Oracle、Databricks、Snowflake、ClickHouse、Trino、BigQuery、Kyuubi、HeavyDB、Microsoft Fabric、DuckDB、SQLite；实际锁定的 connector registry 有 15 个 URI scheme、14 个 connector class，另含可选通用 ODBC（不同驱动支持不一、无 SQL 历史；不能当所有数据源均完成验证）。
- 本地启动前需要 Docker Compose v2、配置 .env 中模型服务、AUTH_SECRET、新密码、只读数据源及管理员；官方 WWI 例先用评测 repo seed DB，再 `docker compose up -d --build`，登录 :3000 开启 Semantic Compilation，等待就绪。MCP 不随 Compose 启动：额外运行 `AUTO_ONTOLOGY_API_URL=http://localhost:3000 uvx --from "git+https://github.com/NVIDIA/auto-ontology.git#subdirectory=mcp" auto-ontology-mcp`，生产应固定 revision，并从客户端 OAuth 登录。Agent Skills 提供 setup、management、query 三个工作流。
- 机器人运维最小试验（建议而非官方成绩）：用隔离的回放数据库建立 episode、policy_version、robot_id、termination_reason 及检验过的成功率定义；固定数据库和题集，比较 schema-only 与 ontology，逐题查 SQL 的时间窗、单位、数据粒度、错误归因与缺数拒答，不接机器人动作接口。

## 局限与风险

- 只自动生成第一版本体，不知道企业未表达的业务规则；SQL 可运行、FK 能连接、指标已认证都不保证定义正确。
- 多库共享语义和路由不意味着任意跨库 JOIN 或写回。MCP 只读，REST 写入本体另需权限；源库自身应使用最小权限只读角色，SQL 解析、readiness 或认证标签不能替代数据权限。
- UI 连接凭证无 Vault 时可能明文存于应用 PostgreSQL；源码中采样、历史 SQL 和模型 prompt 都可能涉及敏感内容，PII 标记是附加防护。Compose 默认发布内部端口，生产需隔离、授权、审计，审慎选择模型端点。关闭未来 history ingest 不会移除既有历史。
- 语义采样、模型调用与对话都不满足硬实时控制，未涉及物理执行、训练机器人策略或独立验证机器人业务指标。没有 Docker/模型 API 的完整端到端复现，不把结构测试称作生产验收。

## 关联页面

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：只读白名单、身份与可核查 SQL/行输出属于工具契约。
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：同题、同模型、同库的配对评测，报告故障率与每题变化。
- [RAG](../concepts/retrieval-augmented-generation.md)：从语义层检索上下文，与普通文档检索的差异在可执行定义和关系映射。
- [MCP Toolbox for Databases](./google-mcp-toolbox-for-databases.md)：已定义数据库工具的服务层，与自动语义编译及内置 ReAct 问答的分工不同。
- [企业本体论配套 FDE](./ontology-fde.md)：对照业务对象语义与授权动作、审批审计，本项目以读取分析为主。
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)：可选数据语义接口类比，非物理技能执行。

## 参考来源

- [官方源码与部署文档归档](../../sources/repos/nvidia-auto-ontology.md)
- [官方评测工具归档](../../sources/repos/nvidia-auto-ontology-eval.md)
- [英伟达技术博客发布与榜单快照](../../sources/blogs/nvidia-auto-ontology-2026-12-17.md)

## 推荐继续阅读

- [官方架构与编译、回答流程](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/docs/architecture.md)
- [MCP 接入与 readiness 边界](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/docs/mcp.md)
- [Apache Ossie](https://ossie.apache.org/)；[BIRD-Interact](https://bird-interact.github.io/)；[BEAVER](https://beaverbench.github.io/#leaderboard)
