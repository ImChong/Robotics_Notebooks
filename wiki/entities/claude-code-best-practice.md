---
type: entity
project_id: claude-code-best-practice
code: "https://github.com/shanraisshan/claude-code-best-practice"
tags: [software-engineering, coding-agents, llm-agents, agent-orchestration, skills, workflow, human-in-the-loop]
status: complete
updated: 2026-12-25
summary: "Shayan Rais 维护的社区 Claude Code 实践手册，通过 Command、Subagent、Skill、Hooks、配置与 MCP 示例展示研发工作流，并提供 RPI 与 Claude/Codex 交叉评审的参考配方；不是独立 agent 宿主或实时机器人控制器。"
original: ../../sources/repos/claude-code-best-practice.md
sources:
  - ../../sources/repos/claude-code-best-practice.md
related:
  - ../methods/agent-skill-packaging.md
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/agentic-coding-software-fundamentals.md
  - ../comparisons/agent-skill-packaging-vs-mcp-cli-tool-interfaces.md
---

# Claude Code Best Practice（shanraisshan）

## 一句话定义

社区维护的 Claude Code 工程实践参考库，以可阅读的模块定义、配置与小型编排示例帮助开发者从临时对话转向可复用、可验证的研发流程。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RPI | Research, Plan, Implement | 调研、计划、分阶段实现 |
| MCP | Model Context Protocol | 外部工具和数据接口协议 |
| CLI | Command-Line Interface | 命令行宿主或工具 |
| CI | Continuous Integration | 自动构建、测试和检查 |
| E2E | End-to-End | 真实入口到最终产物的端到端验收 |

## 为什么重要

工程 Agent 的瓶颈往往不是生成代码，而是找到正确文件、限制权限、定义完成条件并给出可复验的结果。该仓把这些责任拆到不同模块，为机器人研发中的数据转换、仿真评测、部署前检查和 PR 审阅提供数字侧流程参考。它不提供任何控制周期保证，也不替代机器人急停、安全包络、控制器与真机验收。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | 独立维护者 Shayan Rais |
| 原始仓库 | [GitHub](https://github.com/shanraisshan/claude-code-best-practice) |
| 核验版本 | `82e4896eadffe4c72841c68def3e1b72cd68f3e3`（2026-12-25） |
| 许可 | MIT；第三方资源和宿主服务另行核对 |
| 类型 | 社区策展、原始实践与可组合配置示例 |
| 运行边界 | 需要 Claude Code 宿主；跨模型手工流程另需 Codex；无独立训练模型、控制策略或统一性能基准 |

## 核心原理

| 模块 | 实际载体 | 责任 |
|---|---|---|
| Command | .claude/commands 下 Markdown | 人发起的工作流入口、参数确认、编排 |
| Subagent | .claude/agents 下 Markdown | 独立上下文专职任务；回传有用结论 |
| Skill | .claude/skills 下 SKILL.md 与配套资源 | 领域操作指引、参考模板、触发或预加载 |
| Hook | .claude/settings.json、hooks/ | 工具与会话生命周期的程序触发；能力需实码审查 |
| MCP | .mcp.json | 外部工具接入，不能等同于流程规范 |
| Memory / Rules | CLAUDE.md、rules、agent memory | 持久项目约束与知识；不等同于强制权限门禁 |

仓库把多种社区流程归纳为研究、规划、执行、复核、交付的共同阶段；README 中外部仓库的星标、功能数量和效率经验只是策展快照，不是对同任务、同模型的性能对照。

## 流程总览

```mermaid
flowchart LR
  A["具体开发目标"] --> B["研究和验收规格"]
  B --> C["Command 编排阶段"]
  C --> D["Subagent 专项任务"]
  D --> E["Skill 及工具调用"]
  E --> F["代码或数据产物"]
  F --> G["实际运行和独立评审"]
  G -->|不通过| C
  G -->|通过| H["PR 和 CI 证据"]
  I["权限策略与 hooks"] -.-> C
  I -.-> D
```

图为本文归纳的工程模式，不是一个内置确定性调度程序。

## 源码运行时序图

下图对齐固定版本的 `weather-orchestrator.md`、`weather-agent.md`、两个 `SKILL.md` 及渲染模板。入口为在审查配置后的隔离目录启动 Claude Code，调用 `/weather-orchestrator`；不代表本次实际运行。

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户
  participant C as weather-orchestrator
  participant A as weather-agent
  participant S as weather-fetcher
  participant W as Open-Meteo
  participant R as weather-svg-creator
  participant F as 输出文件
  U->>C: 请求天气卡片
  C->>U: 询问摄氏或华氏
  U-->>C: 选择单位
  C->>A: Agent 调用并传递单位
  Note over A,S: agent 配置同时声明技能预加载
  A->>S: 实际 agent 文本要求显式 Skill 调用
  S->>W: 请求 Dubai 温度
  W-->>S: JSON current.temperature_2m 和单位
  S-->>A: 数值与单位
  A-->>C: 返回温度与单位
  alt 数值与单位有效
    C->>R: Skill 调用并复用已有数据
    R->>F: 写入 weather.svg 和 output.md
    C-->>U: 产物路径及摘要
  else 数据缺失
    C-->>U: 报错并停止
  end
```

**代码与说明不一致处：** 工作流说明称预加载后不另调用 fetcher，实际 agent 文本要求必须另行调用；宿主官方规则确认预加载和执行时调用是两种不同机制。示例用 `allowedTools`，当前官方子代理文档规定 `tools` / `disallowedTools`；因此不能由其配置声称已形成有效的网络工具隔离。Skill 的 `allowed-tools` 只是预批准字段，不是唯一可访问工具列表。

## 工程实践

| 配方 | 具体过程 | 可审查工件 |
|---|---|---|
| RPI | 需求归档 → 研究与 GO/NO-GO → 产品、工程、UX 计划 → 每阶段实施与审查 | REQUEST.md、RESEARCH.md、PLAN.md、IMPLEMENT.md |
| Cross-model | Claude 制定带验收门禁的计划 → 独立 Codex 会话核查并补充发现 → 新 Claude 会话实施 → 新 Codex 会话核验 | 共享计划文件、代码 diff、测试结果；并非自动双模型互调 |
| 机器人仿真工程（本文应用建议） | 固定仿真版本、策略、随机种子 → 审查观测/动作索引与单位 → 执行 smoke 和基准回归 → 独立核对日志、指标和视频 | checkpoint SHA、配置、seed、episode 记录、失败原因、PR CI |

新项目先选一条纵向可验证任务；不要直接引入几十个 agent。高频重复流程才抽成 Skill，不以模型口头通过取代真实入口执行；实机阶段必须单独经过硬件验收。

## 局限与风险

- README 和示例是社区经验，不保证跨模型、宿主版本或代码库的效果。没有统一 benchmark 或受控对照；固定版本的提交文件仅证明示例产物存在。
- 实际 `.claude/settings.json` 包含宽泛 Bash、编辑、网络授权和自动批准项目 MCP 的配置；`.mcp.json` 配置 Playwright、Context7、DeepWiki 的 npx 启动。不要直接复制到有凭据、生产环境或真机权限的工作区；先做最小授权、网络隔离及人工确认。
- Hook 为本地可执行脚本，应审查才启用；Markdown 文本不是操作系统防护。不可从配置字段或图示推断所有边界都有效。
- 本次未运行 Claude、Codex、MCP 或 hooks；原始示例之外的第三方链接/视频、独立报告未逐项复核。参考 [官方工具权限文档](https://code.claude.com/docs/en/permissions)。

## 关联页面

- [Agent Skill 封装](../methods/agent-skill-packaging.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [Agentic Coding 工程基础](../concepts/agentic-coding-software-fundamentals.md)
- [Skill vs MCP vs CLI](../comparisons/agent-skill-packaging-vs-mcp-cli-tool-interfaces.md)
- [Agentic Robotics 纵深路线 Stage 1](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [原始项目固定版本、源码核查与证据边界](../../sources/repos/claude-code-best-practice.md)

## 推荐继续阅读

- [原始社区仓库](https://github.com/shanraisshan/claude-code-best-practice)
- [Anthropic 官方 Skills](https://code.claude.com/docs/en/skills)
- [Anthropic 官方 Subagents](https://code.claude.com/docs/en/sub-agents)
