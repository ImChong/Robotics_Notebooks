---
type: entity
project_id: prompthub
code: https://github.com/legeling/PromptHub
repository_owner: legeling
tags: [repo, agent, skills, mcp, coding-agents, tooling]
status: complete
updated: 2026-12-27
summary: "PromptHub 是本地优先的 Prompt、Skill、Rules、MCP 与 Plugin 资产工作台，支持多端分发、版本、备份、模板渲染以及 v0.7.3 的只读 MCP 检索接口。"
original:
  - ../../sources/repos/prompthub.md
sources:
  - ../../sources/repos/prompthub.md
related:
  - ../methods/agent-skill-packaging.md
  - ../methods/agent-tool-use-interface.md
  - ./context-mode.md
  - ./gbrain.md
  - ./claude-code-best-practice.md
---

# PromptHub：跨 Agent 的本地提示词与技能资产工作台

## 一句话定义

将 Prompt 模板、SKILL.md 目录包、Rules、MCP 和 Plugin 纳入统一的本地工作区，管理来源、版本、分发和可恢复备份，让工程 Agent 按需复用资产，而不是重复复制说明和配置。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCP | Model Context Protocol | 智能体按需访问工具或提示词的协议 |
| CLI | Command-Line Interface | 批量管理与脚本化入口 |
| FTS | Full-Text Search | SQLite 全文检索 |
| RPC | Remote Procedure Call | 请求与响应协议 |
| AGPL | GNU Affero General Public License | 源代码 copyleft 许可证 |

## 核心信息

| 项目 | 说明 |
|---|---|
| 维护者 | legeling / 开源贡献者 |
| 官方代码 | [GitHub](https://github.com/legeling/PromptHub) |
| 核对版本 | [v0.7.3](https://github.com/legeling/PromptHub/releases/tag/v0.7.3)，2026-12-24，提交 9cb351ea |
| 许可 | AGPL-3.0；第三方技能单独检查许可 |
| 运行方式 | Linux、Windows、macOS 桌面端；独立 CLI；自托管 Web |
| 源码状态 | 官方代码与构建入口公开，未独立运行完整应用 |

## 为什么重要

机器人研发经常需要在 Codex、Claude Code 等工具间重复维护实验验收规则、URDF 检查、控制延迟分析和 CI 诊断技能。PromptHub 把这些数字侧工作资产的版本和安装目标分开，避免多个副本不知不觉漂移；并非控制器、真机技能执行器或安全门控本身。

## 核心机制

| 模块 | 功能与边界 |
|---|---|
| Prompt | 文件夹、标签、SQLite FTS5、变量填槽、历史差异/回滚；可配置模型并行对比，但需外部模型服务时会有数据与费用边界 |
| Skill / Plugin | 托管完整目录包及来源指纹、版本；扫描本地、Git 和商店；copy 独立副本，symlink 共用托管内容，某些平台只支持复制 |
| Rules / Agent | 维护不同客户端的原生规则与配置；项目级目录不必污染全局库，不能将配置分发误作执行权限授予 |
| MCP | 管理外部 MCP 配置；v0.7.3 又提供独立的 PromptHub 本地只读 MCP Server，两个功能不要混淆 |
| 同步与恢复 | WebDAV/S3 单活动同步端；自托管 Web 可保存只上传备份快照，由用户显式恢复，并与桌面版本匹配 |

## 流程总览

```mermaid
flowchart TD
 U["本地资产或 Git / 商店"] --> V["导入、包校验、来源指纹"]
 V --> L["本地工作区：SQLite 与文件目录"]
 L --> H["版本差异及快照"]
 L --> D["显式分发 copy 或 symlink"]
 D --> A["各 Agent 原生技能与规则目录"]
 L --> M["只读 MCP 搜索、获取、模板渲染"]
 M --> A
 L --> B["选配同步或独立备份"]
 B --> R["显式恢复与当地安全点"]
```

## 源码运行时序图

依据稳定版 `apps/cli/src/index.ts`、`packages/core/src/cli/run.ts`、`serve-mcp-command.ts`、`serve-mcp-protocol.ts`、`serve-mcp-store.ts`，以 `prompthub serve-mcp` 的 render_prompt 请求为例。

```mermaid
sequenceDiagram
 autonumber
 participant A as MCP Client
 participant C as runCli / serve-mcp
 participant D as createServeMcpDispatcher
 participant S as createReadOnlyMcpStore
 participant DB as SQLite readOnly
 participant R as Prompt variable engine
 A->>C: stdio initialize / tools list
 C->>D: NDJSON parse and dispatch
 D-->>A: protocol and four tool schemas
 A->>C: tools call render_prompt with variables
 C->>D: validate arguments and route
 D->>S: renderPrompt id or title
 S->>DB: open and query folders and prompts
 S->>S: exclude private subtree and resolve identity
 alt accessible prompt and required variables
  S->>R: validate and render template
  R-->>S: rendered text
 else absent or missing required variables
  S->>S: structured error
 end
 S->>DB: close connection
 S-->>D: result or error
 D-->>A: JSON-RPC response
```

MCP 默认检索20条且上限50，原生 `prompts/list` 上限200，批次上限100项，输入行1 MiB；这是接口上限，不是模型 token 预算或安全保证。分发则通过 `skill distribute` 映射至 `install-md`，调用 `installSkillMd` 校验受管目录，再按目标平台调用复制或软链逻辑。

## 工程实践与验证

- 例如机器人研发团队维护一份仿真回归 Skill：锁定上游版本，记录输入、命令、失败断言，把依赖脚本同时纳入版本控制，再向项目级客户端目录分发。安装后用固定模拟日志测试，人工确认是否真的触发、结果格式是否一致。
- CLI 默认使用独立安装的 `prompthub`，Node >=24；源码使用 pnpm 9。`skill list` / `skill scan` 用于盘点，确认目录与内容再显式分发；不应自动覆盖既有配置。
- 本次执行固定源码协议模块6项独立断言，均通过（四工具清单、非法 JSON、空/超限批次、版本协商/回退）。未完整运行应用、真实 SQLite stdio 会话或平台安装，不构成安全评估或性能 benchmark。

## 局限与风险

- `isPrivate` 目录及其子树在只读 MCP 的查询逻辑中排除。`hideInAll` 仅限制默认浏览：精确 ID 或标题、显式目录检索仍可能读到非私密隐藏内容。私密文件夹也不等于磁盘加密，切勿将密钥放入可送模型的 Prompt；使用 AI 测试、同步、分享前核对数据目的地。
- 安装安全扫描、指纹和路径保护不能保证技能脚本的行为安全，更不能代替机器人动作权限、独立物理检查、急停及 CI。symlink 共享会传播编辑，团队部署宜锁定版本并做独立回归。
- [Context Mode](./context-mode.md) 管长工具输出和查回；[GBrain](./gbrain.md) 管长期知识检索；PromptHub 主要管便携的可复用提示词、技能及配置。三者互补，但本项目未提供等价的上下文压缩或机器人任务成功率证据。
- AGPL-3.0 并非 MIT/Apache；修改后网络提供服务或分发应核对许可证义务。

## 关联页面

- [Agent Skill 封装](../methods/agent-skill-packaging.md)：目录化指引与可执行脚本。
- [Agent 工具调用接口](../methods/agent-tool-use-interface.md)：工具契约和权限分层。
- [Claude Code Best Practice](./claude-code-best-practice.md)：客户端执行与验证工作流。
- [Context Mode](./context-mode.md)、[GBrain](./gbrain.md)：上下文与持久记忆的不同职责。
- [智能体机器人纵深 Stage 1](../../roadmap/depth-agentic-robotics.md)：数字侧辅助资产管理，不替代真实机器人控制接口。

## 参考来源

- [PromptHub v0.7.3 仓库与源码核对](../../sources/repos/prompthub.md)

## 推荐继续阅读

- [官方仓库](https://github.com/legeling/PromptHub) · [发布版本](https://github.com/legeling/PromptHub/releases/tag/v0.7.3) · [CLI 子系统文档](https://github.com/legeling/PromptHub/blob/v0.7.3/docs/subsystems/cli.md)
