# OpenClaw（代码仓库）

> 来源归档

- **标题：** OpenClaw — Your own personal AI assistant
- **类型：** repo
- **组织：** openclaw
- **链接：** <https://github.com/openclaw/openclaw>
- **官网：** <https://openclaw.ai/>
- **版本 / 提交：** `v2026.12.3`（`package.json`），commit `927fb5a5f6a439a400655cb3888b88dcd53fb113`
- **入库日期：** 2026-08-04
- **核对范围：** 仓库 `README.md`、`VISION.md`、`LICENSE`、`package.json`，官方文档 `docs/start/why-openclaw.md`、`docs/concepts/architecture.md`、`docs/concepts/agent-loop.md`、`docs/concepts/agent-runtimes.md`、`docs/concepts/memory-architecture.md`、`docs/tools/skills.md`、`docs/gateway/index.md`、`docs/gateway/sandboxing.md`，以及核心入口与调用链源码 `src/entry.ts`、`src/cli/gateway-cli/run.ts`、`src/gateway/server-start.ts`、`src/auto-reply/dispatch.ts`、`src/agents/embedded-agent-runner/run-orchestrator.ts`、`src/skills/runtime/embedded-run-entries.ts`
- **通读：** 已完成
- **一句话说明：** 开源个人 AI 助手 / agent harness：本地技能、多通道消息、持久记忆；可被机器人网关（如 Philia）扩展为物理控制平面。
- **沉淀到 wiki：** [`wiki/entities/openclaw.md`](../../wiki/entities/openclaw.md)

## 开源状态

**已开源（MIT License）**：完整 TypeScript/pnpm monorepo 助手运行时仓库（Node 24.16+/26.1+）；技能约定包括工作区 `<workspace>/skills`、兼容根目录 `~/.agents/skills` 与托管目录 `~/.openclaw/skills/`（与 AgentSkills 规范兼容）。

## 核心技术摘录（官方源码与文档核对）

1. **单机 Gateway 控制平面（`docs/concepts/architecture.md`、`docs/gateway/index.md`、`src/gateway/server-start.ts`）：**
   - 单一常驻 Gateway 进程多路复用同一端口（默认 `127.0.0.1:18789`，容器内自动退化为 `0.0.0.0`），承载 WebSocket 控制/RPC（`connect` 握手强制校验、TypeBox → JSON Schema → Swift codegen 协议）、OpenAI 兼容 HTTP 端点（`/v1/models`、`/v1/embeddings`、`/v1/chat/completions`、`/v1/responses`，默认关闭需显式开启）、Control UI 与 Canvas（`/__openclaw__/canvas/`）。
   - 控制面客户端（CLI、Web/桌面端）与伴侣设备节点（`role: node`，暴露 `camera.*`、`screen.record`、`location.get` 等能力）均通过设备身份 + `connect.challenge` v3 签名与配对审批接入。
2. **串行 Agent Loop 与可插拔 Runtime（`docs/concepts/agent-loop.md`、`docs/concepts/agent-runtimes.md`、`src/auto-reply/dispatch.ts`、`src/agents/embedded-agent-runner/run-orchestrator.ts`）：**
   - 架构严格区分四层：Provider（鉴权与模型目录）→ Model → Agent Runtime/Harness（`openclaw` 内置 loop、`codex`、`copilot` 等插件或 ACP/CLI backend）→ Channel（20+ 消息通道）。
   - 每条会话由 Session Controller 在全局容量准入前串行化，采用 `activeWriterRunId` 事务围栏保证 SQLite/transcript 写入不被并发覆盖；支持 `steer` / `followup` / `collect` / `interrupt` 队列模式及两套进程内 Hook（`HOOK.md` 内部钩子 + typed Plugin Hooks `api.on(...)`）。
3. **技能与插件体系（`docs/tools/skills.md`、`VISION.md`）：**
   - `SKILL.md` 声明式技能按 7 级优先级加载（`<workspace>/skills` > `<workspace>/.agents/skills` > `~/.agents/skills` > `<state-dir>/skills` > workshop > bundled > extraDirs/插件技能），并基于环境、配置与二进制存在性过滤；共享 Gateway 下还支持带版本不可变修订的个人技能库（`state/openclaw.sqlite`）。
   - 核心保持精简，能力扩展优先通过 Bundle/Code 插件（约 150 个公共 Plugin SDK 入口，受 CI 导入边界守卫约束）与 ClawHub 注册表分发；同时原生支持 MCP client/server 与 Linux Foundation A2A 1.0。
4. **分层记忆与溯源安全（`docs/concepts/memory-architecture.md`）：**
   - Memory Core 采用纯文本文件 + SQLite 索引（可选 PostgreSQL 存储后端），分为 Instructions（`AGENTS.md`）、Curated Core（`MEMORY.md` / `USER.md`）、Episodic（`memory/YYYY-MM-DD.md` 与会话记录）、Prospective（Standing Intents / Cron）和 Review（`DREAMS.md`）五层。
   - 写路径即安全边界：每条记忆携带 `owner` / `agent` / `untrusted` / `system` 溯源类与网络工具 taint 传播标记；后台 Dreaming（Light / REM / Deep）整合晋升时在构建提示词前结构性排除 `untrusted` 和 `system` 条目，且仅交互式会话具备晋升资格。
5. **安全模型与默认边界（`docs/start/why-openclaw.md`、`docs/gateway/sandboxing.md`）：**
   - **默认面向单人可信操作者**：沙箱与 `exec` 审批**默认关闭**；需通过 `agents.defaults.sandbox` 显式启用 Docker、Podman、SSH、OpenShell 或 Crabbox 沙箱。
   - **一个 Gateway 即一个信任域**：多租户互不信任时必须隔离独立 Gateway（独立 OS 用户或主机）；原生代码插件在进程内运行且不受沙箱隔离。

## 与仓库内实体的关系

| 关联 | 说明 |
|------|------|
| [openclaw](../../wiki/entities/openclaw.md) | 实体页 |
| [philia](../../wiki/entities/philia.md) | OpenClaw 控制平面 + Robot Gateway |
| [hermes-agent](../../wiki/entities/hermes-agent.md) | 对照 agent OS |
| [sensenova-skills](../../wiki/entities/sensenova-skills.md) | 可装入 OpenClaw 的技能库 |
| [humanoid-voice-interaction-pipeline](../../wiki/queries/humanoid-voice-interaction-pipeline.md) | 语音→技能/VLN 工程流水线 |
| [rosclaw](../../wiki/entities/rosclaw.md) | OpenClaw 扩展：IM → ROS2 工具集 |
| [roboclaw](../../wiki/entities/roboclaw.md) | SJTU MINT 具身助手（对照） |
