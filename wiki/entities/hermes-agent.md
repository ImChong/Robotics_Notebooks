---

type: entity
tags:
  - llm-agents
  - coding-agents
  - agent-infrastructure
  - skills
  - mcp
  - persistent-memory
  - messaging-gateway
status: complete
updated: 2026-12-11
related:
  - ./linger-simplexai.md
  - ./ankole.md
  - ./magpie.md
  - ./deepseek-harness.md
  - ./ponytail.md
  - ./caveman.md
  - ./superpowers-obra.md
  - ./sensenova-skills.md
  - ./agent-reach.md
  - ./kensaku.md
  - ./openviking-context-database.md
  - ./cli-anything.md
  - ./deeptutor.md
  - ./philia.md
  - ./sciencediscovery.md
  - ./openjiuwen.md
  - ./copilotkit-openmuse.md
  - ../concepts/model-context-protocol.md
  - ../concepts/llm-wiki-karpathy.md
  - ../../schema/ingest-workflow.md
  - ../concepts/ai-auto-research.md
sources:
  - ../../sources/repos/nousresearch_hermes_agent.md
  - ../../sources/sites/hermes-agent-nousresearch-docs.md
  - ../../sources/sites/modelcontextprotocol-io.md
original:
  - ../../sources/repos/hermes_agent_reading_readme_arch_h1.md
summary: "Hermes Agent（NousResearch）是 MIT 开源的常驻自主代理运行时：单一 AIAgent 服务 CLI、20+ 消息网关与 ACP；SQLite+FTS5 会话、记忆/技能自举闭环与 Honcho 用户建模；70+ 工具、七类终端沙箱与 MCP 扩展；内置 cron 与子代理委托，并支持 ShareGPT 轨迹导出与 Atropos RL 研究管线。"
---

# Hermes Agent（Nous Research）

**Hermes Agent** 是 [Nous Research](https://nousresearch.com/) 维护的开源自主代理栈（[NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)）：强调 **跨会话成长**（记忆、技能创建与改进、用户模型），而非 IDE 内嵌的 coding copilot 或单模型聊天前端。用户通过 CLI、Telegram / Discord / Slack 等 **Messaging Gateway**，或 VS Code / Zed / JetBrains 的 **ACP** 与同一 `AIAgent` 核心交互。

## 一句话定义

用 **平台无关的 AIAgent 环 + 持久会话/记忆/技能 + 多后端沙箱工具链 + 统一消息网关**，把「长期驻留、可调度、可扩展」的代理能力从笔记本 IDE 解耦到任意服务器或无服务器环境。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| LLM | Large Language Model | 大语言模型，常作高层任务/语言接口 |
| API | Application Programming Interface | 应用程序编程接口 |

## 为什么重要（对本知识库读者）

- **与 Karpathy LLM Wiki 同构轴、不同落点：** [LLM Wiki（Karpathy 模式）](../concepts/llm-wiki-karpathy.md) 把 **知识** 编译进 `wiki/`；Hermes 把 **行为与程序性记忆** 编译进 **技能、MEMORY.md、USER.md、SOUL.md** 与 SQLite 会话。维护本仓库的 agent 可对照两者：**结构化 markdown 知识库** vs **可执行代理运行时**。
- **与 Superpowers / Agent Reach / CLI-Anything 的互补：** [Superpowers（obra）](superpowers-obra.md) 提供 **TDD / worktree / 子代理评审** 等 **交付流程技能**；[Agent Reach](agent-reach.md) 聚合 **外网读搜上游 CLI**；[CLI-Anything](cli-anything.md) 为任意专业软件生成 **agent-native CLI + SKILL**（仓内含 Hermes skill 路径）；Hermes 自带 web/browser/MCP/终端，并覆盖 **网关、cron、沙箱、轨迹导出**，更接近 **agent OS**。真机 **Robot Gateway + 物理安全闸门** 路线见 Astribot [Philia](philia.md)。
- **研究侧接口：** 文档与代码路径支持 **批处理、ShareGPT 轨迹、Atropos RL**，对需要 **从代理交互生成训练数据** 的机器人学习管线有参照价值（与仿真 RL 栈正交，但共享「轨迹 → 策略」思维）。

## 核心结构

| 层次 | 内容 |
|------|------|
| **入口** | `cli.py`（HermesCLI）、`gateway/run.py`（GatewayRunner + 20 平台 adapter）、`acp_adapter/`、batch / API server |
| **Agent 环** | `run_agent.py` 中 `AIAgent`：prompt 组装、provider 解析（chat_completions / codex_responses / anthropic_messages）、工具循环、压缩与缓存 |
| **工具** | `tools/registry.py` 自注册，70+ 工具、~28 toolsets；终端 7 后端、浏览器 5 后端、MCP 动态接入、`delegate_tool` 子代理 |
| **状态** | `hermes_state.py`：SQLite + FTS5；gateway `session.py` 按平台隔离会话 |
| **记忆 / 技能** | Memory provider 插件（单选）；技能兼容 agentskills.io；Honcho  dialectic 用户建模（文档叙述） |
| **调度** | `cron/`：自然语言 cron，任务为 **agent 任务**（非裸 shell），可附技能并向任意平台投递 |
| **配置** | `hermes_cli/config.py`、`HERMES_HOME`；**Profile**（`hermes -p`）隔离配置、记忆、会话与 gateway PID |

### 流程总览（概念级）

```mermaid
flowchart TB
  subgraph entry [入口]
    CLI[CLI]
    GW[Messaging Gateway\n20+ 平台]
    ACP[ACP / IDE]
    CRON[Cron Scheduler]
  end
  subgraph core [AIAgent 核心]
    PB[Prompt Builder\nSOUL / MEMORY / skills / AGENTS.md]
    PR[Provider Resolution]
    TD[Tool Dispatch\n70+ tools]
    CC[Context Compression / Caching]
  end
  subgraph persist [持久层]
    DB[(SQLite + FTS5\n会话与召回)]
    SK[Skills / Memory 插件]
  end
  subgraph backends [执行后端]
    TERM[Terminal\nlocal / Docker / SSH / Modal / ...]
    WEB[Web / Browser]
    MCP[MCP Servers]
    SUB[Subagent delegate]
  end
  CLI --> core
  GW --> core
  ACP --> core
  CRON --> core
  core --> persist
  TD --> backends
  core --> DB
```

### 与「IDE Copilot」的边界（文档叙事）

| 维度 | IDE tethered copilot（典型） | Hermes Agent（文档定位） |
|------|------------------------------|---------------------------|
| **驻留** | 编辑器会话内 | 服务器 / 无服务器实例，多通道接入 |
| **记忆** | 常限于当前工作区上下文 | 跨会话 FTS5 + 技能/记忆文件 + 用户模型 |
| **触达** | 单 IDE | CLI + 即时通讯 + 邮件等网关 |
| **自动化** | 少见一等 cron | 内置 cron，可向聊天平台投递 |
| **沙箱** | 依赖 IDE/扩展 | 多后端容器/SSH/Modal 等可配置 |

## 核心原理

依据官方 README 与 Architecture 页的设计原则归纳：

- **Prompt 稳定：** 会话中不改 system prompt（用户显式 `/model` 等除外），以保护前缀缓存；系统提示按「稳定 → 上下文 → 易变」分层组装。
- **平台无关核心：** 同一 `AIAgent` 服务 CLI、Gateway、ACP、Batch、API Server，差异只在入口。
- **自注册与松耦合：** 工具文件 import 时 `registry.register()` 自注册；MCP、插件、记忆提供者、RL 环境经 registry 与 `check_fn` 门控接入，非硬依赖。
- **学习闭环：** 记忆策展 + 周期 nudge + 复杂任务后自主建技能 + 技能自改进 + FTS5 召回与摘要。
- **可观测与可中断：** 每次工具调用经回调可见，API 调用与工具执行可中途取消；Cron 任务每次用无历史的新 `AIAgent`。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as Python 调用方
  participant A as AIAgent
  participant L as 对话后端
  U->>A: 构造实例，配置模型和服务地址
  U->>A: run_conversation 传入用户问题
  A->>L: 提交组装后的对话请求
  L->>A: 返回助手消息
  A->>U: 交付本轮结果
```

以官方 README 支持的 Python 接口为例，图定位到一次普通对话。命令行的 hermes 另由 pyproject 注册到 hermes_cli.main。

> 核对依据（2026-12-07，静态阅读）：[`NousResearch/hermes-agent@84028f9c`](https://github.com/NousResearch/hermes-agent/tree/84028f9c0e367cd83ae5d5bc0552bf58dfff5ee5) 的 [`pyproject.toml`](https://github.com/NousResearch/hermes-agent/blob/84028f9c0e367cd83ae5d5bc0552bf58dfff5ee5/pyproject.toml)、[`hermes_cli/main.py`](https://github.com/NousResearch/hermes-agent/blob/84028f9c0e367cd83ae5d5bc0552bf58dfff5ee5/hermes_cli/main.py)、[`run_agent.py`](https://github.com/NousResearch/hermes-agent/blob/84028f9c0e367cd83ae5d5bc0552bf58dfff5ee5/run_agent.py)。

## 工程实践

- **部署：** 一行脚本安装；`hermes` 进入 CLI，`hermes gateway` 启动消息网关，`hermes setup` / `hermes doctor` 配置与诊断；可选 Nous Portal 统一密钥。
- **隔离：** 用 `hermes -p <name>` 的 Profile 隔离配置、记忆、会话与 gateway PID；终端后端可选 Docker / SSH / Modal / Daytona 等，Serverless 后端空闲休眠。
- **迁移与扩展：** `hermes import-agent` 从 OpenClaw / Claude Code / Codex / Cursor 导入记忆与技能；插件三类发现源，记忆提供者与上下文引擎各单选。
- **版本漂移：** 上游文档已写 25+ 平台适配器、六个内置终端后端；本页其他处的 20+ / 7 后端等数字以复核当日的官方文档为准。

## 常见误区或局限

- **误区：等价于「再装一个 ChatGPT 壳」。** 实质是 **工具环 + 网关 + 持久状态**；模型可通过 Nous Portal、OpenRouter、OpenAI 等接入，但价值在 **长期运行与技能闭环**，不在单一聊天 UI。
- **误区：可替代本仓库 `schema/ingest`。** 本知识库规约面向 **机器人 wiki 与派生导出**；Hermes 的 `AGENTS.md` / `.hermes.md` 是 **项目上下文文件**，二者可并存但 **检查项与产物不同**。
- **局限：** 平台适配器、提供商列表与安装脚本变更频繁；本页不固化命令行。安全模型（命令 approval、DM pairing）需按 [官方 Security 文档](https://hermes-agent.nousresearch.com/docs/user-guide/security) 自行评估后再接生产网关。

## 关联页面

- [Linger（SimplexAI）](./linger-simplexai.md) — 个人电脑本地/混合模型、Personal Wiki 与主动任务 Agent；对照 Hermes 的消息网关和技能闭环。

- [Ankole](./ankole.md) — 企业 Pod、Company Brain、权限审批与独立 Worker；与 Hermes 的个人常驻 Agent / 网关路线对照

- [Magpie](./magpie.md) — 跨 Claude Code / Codex 的本地多模型网关；对照 Hermes 的 Agent 执行层

- [OpenMuse](./copilotkit-openmuse.md) — 带有移动/Web 客户端、持久任务、浏览器和可选 Linux computer 的个人 agent 应用，可与 Hermes 的常驻运行时设计对照。

- [DeepSeek Harness](deepseek-harness.md) — DeepSeek 官方插件化运行时（Cordis + Web/SDK）；对照「单体 AIAgent vs 一切皆插件」
- [ScienceDiscovery](sciencediscovery.md) — 本地科研工作台（Node native-agent + MCP 文献 + bwrap）
- [openJiuwen](openjiuwen.md) — 上述工作台所在开源 Agent 平台
- [SenseNova-Skills](sensenova-skills.md) — **办公生产力** Agent Skills（PPT/Excel/深度研究）；推荐安装至 `~/.hermes/skills/`
- [Ponytail](ponytail.md) — **少写代码** 必要性阶梯（Hermes 可 `plugins install`）
- [Superpowers（obra）](superpowers-obra.md) — 编码代理 **软件工程流程** 技能库
- [SkillCorpus](paper-skillcorpus.md) — 社区技能策展语料；可与 Hermes 技能目录对照「精品库 vs 生态语料」
- [Agent Reach](agent-reach.md) — 编码代理 **外网读搜** 脚手架
- [Kensaku](kensaku.md) — 本地文件名/全文/OCR/语义搜索，经 MCP 提供只读检索，与 Hermes 的 Agent 工具环互补
- [OpenViking 上下文数据库](./openviking-context-database.md) — 将 Agent 的资源、记忆与技能组织为可浏览和检索的独立上下文库
- [CLI-Anything（HKUDS）](cli-anything.md) — 专业软件 → agent-native CLI / Hub / SKILL（可装入 Hermes）
- [DeepTutor（HKUDS）](deeptutor.md) — 辅导工作区；My Agents 可 live consult Hermes
- [Model Context Protocol（MCP）](../concepts/model-context-protocol.md) — Hermes 工具扩展所依的开放协议
- [LLM Wiki（Karpathy 模式）](../concepts/llm-wiki-karpathy.md) — **持久 wiki 知识编译** 范式
- [Ingest Workflow](../../schema/ingest-workflow.md) — 本仓库维护操作规范

- [强化学习](../methods/reinforcement-learning.md)：了解奖励驱动的策略学习。
- [策略优化](../methods/policy-optimization.md)：了解策略更新的目标与方法。

## 参考来源

- [Hermes Agent 仓库源归档（本站）](../../sources/repos/nousresearch_hermes_agent.md)
- [Hermes Agent 官方站点与文档归档（本站）](../../sources/sites/hermes-agent-nousresearch-docs.md)
- [NousResearch/hermes-agent（GitHub）](https://github.com/NousResearch/hermes-agent)
- [Hermes Agent 文档](https://hermes-agent.nousresearch.com/docs)
- [Architecture（开发者指南）](https://hermes-agent.nousresearch.com/docs/developer-guide/architecture)
- [MCP 官方文档归档](../../sources/sites/modelcontextprotocol-io.md)

## 推荐继续阅读

- [Hermes Agent 文档：Memory System](https://hermes-agent.nousresearch.com/docs/user-guide/features/memory) — 跨会话记忆与 nudge 机制
- [Hermes Agent 文档：Skills System](https://hermes-agent.nousresearch.com/docs/user-guide/features/skills) — 程序性记忆与 agentskills.io 互操作
- [Hermes Agent 文档：Messaging Gateway](https://hermes-agent.nousresearch.com/docs/user-guide/messaging) — 多平台网关与授权模型
- [llms.txt 索引](https://hermes-agent.nousresearch.com/docs/llms.txt) — 机器可读的全文档目录（适合增量 ingest）
