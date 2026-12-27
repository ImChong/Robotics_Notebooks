---
type: entity
project_id: context-mode
project: https://contextmode.ai/engine
code: https://github.com/mksglu/context-mode
repository_owner: mksglu
status: complete
updated: 2026-12-27
tags: [repo, coding-agents, agent-infrastructure, context-engineering, mcp, agent-skills]
summary: "Context Mode 是 ELv2 源码可见的本地插件，经 hooks 与 9 个 MCP 工具将大输出转为 SQLite FTS5 可检索证据，支持 Claude Code/Codex 等；压缩字节不等于整体 Token 或成本下降。"
original: ../../sources/repos/context-mode.md
sources:
  - ../../sources/repos/context-mode.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/model-context-protocol.md
  - ../concepts/agent-memory-and-dreaming.md
  - ./gbrain.md
  - ./openviking-context-database.md
  - ./claude-code-best-practice.md
---

# Context Mode Engine：把工具大输出移出智能体上下文

## 一句话定义

让 Agent 的长命令输出先由本地执行、存储或程序处理，再按问题返回短结果与检索指针，而非每轮模型都读取全部日志。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MCP | Model Context Protocol | 向编码 Agent 提供可调用的工具 |
| FTS5 | Full-Text Search 5 | SQLite 全文搜索引擎 |
| BM25 | Best Matching 25 | 词法匹配查询相关性排序 |
| RRF | Reciprocal Rank Fusion | 融合不同召回列表排名 |
| WAL | Write-Ahead Logging | SQLite 的预写日志方式 |
| CLI | Command-Line Interface | 命令行执行与维护入口 |

## 为什么重要

修一项机器人部署 CI 或 Isaac Lab 训练故障，日志可能有数万行，但需要回答的也许只有「有哪些测试失败、哪项异常的堆栈是什么」。将无关原始输出直接放进上下文，会挤占对任务要求、源码、错误证据和历史决策的预算。

Context Mode 的核心是把**数据处理与模型阅读分开**。它不是改变策略模型权重或扩大模型窗口，也不同于 [GBrain](./gbrain.md) 维护长期可引用的知识。它侧重当前工程会话的工具输出与回溯。

## 核心原理

1. **Hooks 控制宿主工具：** 前置检测整文件读取等调用并提供 ctx_* 入口；后台实际执行或宿主结果已发生后，对符合条件的长文本归档并短表示。小结果、限定行范围读取、skill 指令等路径可能不替换。
2. **Code Mode 用代码处理数据：** Agent 传一个脚本，本地子进程执行，只有其打印的内容进入结果层；程序内部读取的原始数据不保证归档。`ctx_batch` 和 `ctx_index` 可以主动保存/检索。不是隐藏工具执行本身，也不是只靠 prompt 约束语言。
3. **原文索引与检索：** 分块保留结构，SQLite FTS5 词干及 trigram 搜索、BM25/RRF（k=60），默认 worktree scope，也支持 session/project；必要时按源句柄逐页读回。避免把摘要当成原始全部证据。
4. **连续任务：** 事件日志记录提示、工具错误、命令等；模型窗口压缩时可借 `ctx_resume` 找回状态，再按问题查原文，不能保证所有细节都进入短恢复块。

## 流程总览

```mermaid
flowchart TD
 A["Agent 提出工具调用"] --> B["PreToolUse 检查"]
 B --> C["宿主工具执行"]
 B --> D["ctx_execute 或 ctx_batch 本地子进程"]
 C --> E["PostToolUse 处理输出"]
 D --> F["MCP 工具结果处理"]
 E --> G["长输出分块及 SQLite FTS5"]
 F --> G
 E --> H["短输出或检索指针"]
 F --> H
 G --> I["ctx_search 按需查回"]
 I --> H
 H --> J["Agent 继续分析"]
```

## 源码运行时序图

依据固定版本 `8733ce4b` 的 `core/hooks/dispatch.ts`、`core/tools/execute.ts`、`core/sandbox/spawn.ts`、`core/index/text.ts` 与 `core/store/fts.ts`；示意 ctx_execute 长输出路径。

```mermaid
sequenceDiagram
 autonumber
 participant A as Agent
 participant M as MCP ctx_execute
 participant P as runProcess
 participant I as indexText
 participant DB as SQLite FTS5
 A->>M: language code intent
 M->>P: runtime argv cwd timeout
 P-->>M: stdout stderr exit code
 alt 输出超过预算
  M->>I: 归档完整工具打印结果
  I->>DB: 分块和索引
  DB-->>M: source 句柄
  M-->>A: 短预览和查回入口
  A->>DB: 经 ctx_search 查询
  DB-->>A: 匹配片段
 else 小输出
  M-->>A: 直接结果
 end
```

## 工程实践

| 功能 | 固定源码接口或条件 |
|---|---|
| ctx_execute | `language/code/intent` 等，执行最大 600 s；正常回复上限 16,384 B，长输出预览目标 4,096 B |
| PostToolUse 替换 | host output >4,096 B，索引后短预览（基础选段预算 96 B，指针及结构信息另计） |
| ctx_index / ctx_batch | 主动索引文本/文件/URL，或批量执行再查询 |
| ctx_search | session/worktree/project 默认 worktree，文本排名与时间排序；5个 hit/页，通常每片段最多800 B |
| ctx_resume | 压缩后的状态块最多2,048 B；长内容使用日志指针 |
| ctx_stats / ctx_doctor | 统计与安装确认；升级/删除有单独管理工具 |

Node ≥24.15.0；Linux、macOS、Windows（Windows 按安装文档使用 Git Bash）。Claude Code / Codex 可用官方插件或 `context-mode setup`，但要确认 hook 信任和 MCP 生效；版本更新后重新信任。**不应自动安装到使用者的个人环境或改变权限配置。** `doctor` 与小日志合成测试用于验证安装，保存失败堆栈及原始测试报告，不能拿裁剪后的输出代替测试报告。

| 本地 Engine | 托管 Gateway |
|---|---|
| SQLite 按项目，工具数据本地处理，ELv2 源码公开，免费使用 | 独立收费服务，跨 Agent 会话管理，需要网络路由与授权；成本评测另有口径 |
| 子进程仍以当前 OS 用户运行，保留宿主安全权限 | 请求经过服务端，数据边界不同 |

### 评测与对比

作者历史 2.0.0-next.23+dev（2026-11-01，Apple M1 Pro，每案5次）筛出36条 raw output≥10KiB 的记录，公开 JSON 重算中位数节省 **99.355% 字节**（约99.4%）。

| 案例组 | 例数 | 中位字节减少 |
|---|---:|---:|
| Sandbox | 19 | 99.51% |
| Retrieval | 3 | 77.25% |
| Batch | 2 | 93.11% |
| Externalize | 4 | 98.33% |
| Hook redirect | 7 | 99.80% |
| Scripted session total | 1 | 98.84% |

完整 scripted session 281,261 B→3,266 B；案例选择倾向大输出，统计不包含完整模型 API 上下文、调用成本或任务完成质量；低输出任务有固定 prompt 和检索开销，不能假定普遍获益。固定仓版本 2.2.25 实测的是隔离源码模块：UTF-8、分块、实际 SQLite 索引和检索及本地 subprocess；24,027 B 仿真日志尾端合成错误成功查回，并隔离另一会话同名错误。未重跑历史 Agent benchmark。

## 局限与风险

- **上下文 sandbox 不是 OS 安全沙盒**：执行过程有用户权限和网络，hook 出错还会回退 allow；禁止把它当作越权执行保护。敏感数据不应随意入库，留意日志与索引的磁盘生命周期。
- 直接脚本只返回打印结果，若需要后续追查，明确保存原始日志或索引；摘要/检索结果会遗漏不相关但重要的失败，验收应查源文件、exit status 及测试报告。
- ELv2 是 source-available，允许一般本地使用但限制提供实质功能的第三方托管服务等，不能当作无条件开源许可；未测试最新宿主的全套 Hook 联动，不宣称费用降低 99%。
- 与 MCP 工具 schema 按需暴露（例如 [mcp2cli](https://github.com/knowsuchagency/mcp2cli)）区分；前者主要减少大 tool result，后者主要节省调用定义。

## 关联页面

- [Agent 工具调用接口](../methods/agent-tool-use-interface.md) / [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [MCP](../concepts/model-context-protocol.md) / [Agent 记忆与 Dreaming](../concepts/agent-memory-and-dreaming.md)
- [GBrain](./gbrain.md) / [OpenViking](./openviking-context-database.md) / [Claude Code Best Practice](./claude-code-best-practice.md)

## 参考来源

- [官方原文、固定版本及实测归档](../../sources/repos/context-mode.md)
- [公开 benchmark 结果](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/bench/results/2026-11-01-darwin-arm64.json)

## 推荐继续阅读

- [项目主页](https://contextmode.ai/engine) / [官方仓库](https://github.com/mksglu/context-mode)
- [工具详细文档](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/docs/tools.md)
