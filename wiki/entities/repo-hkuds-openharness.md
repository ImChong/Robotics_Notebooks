---
type: entity
status: complete
project_id: repo-hkuds-openharness
updated: '2026-12-10'
tags:
- repo
- github
summary: HKUDS/OpenHarness 的独立仓库级详情；轻量可扩展的 Python 开源 Agent Harness，涵盖工具调用循环、MCP、权限钩子、React/Ink TUI 及内置个人助手 ohmo。
code: https://github.com/HKUDS/OpenHarness
repository_owner: HKUDS
original:
- ../../sources/repos/repo-hkuds-openharness.md
sources:
- ../../sources/repos/repo-hkuds-openharness.md
related:
- ../methods/agent-tool-use-interface.md
- ../methods/coding-agent-verification-loops.md
---

# OpenHarness 仓库详情 | HKUDS/OpenHarness

## 一句话定义

`HKUDS/OpenHarness` 是轻量可扩展的开源 Python Agent Harness 基础设施，集成了流式 Agent Loop、权限治理、MCP 协议、多智能体协同、React/Ink 终端界面以及基于其构建的个人助手 `ohmo`。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MCP | Model Context Protocol | 模型上下文协议，由 `McpClientManager` 管理 stdio 与流式 HTTP 工具/资源连接 |
| TUI | Text-based User Interface | 终端用户界面，OpenHarness 基于 Node/React/Ink 构建交互面板并通过 Python 后端宿主驱动 |
| CLI | Command-Line Interface | 命令行入口，由 `typer` 暴露 `oh`/`openharness`/`openh` 与 `ohmo` 命令 |
| IM | Instant Messaging | 即时通讯渠道，`ohmo` 网关支持接入 Telegram、Slack、Discord 与飞书（Feishu） |

## 为什么重要

在构建编程智能体与个人代理时，决定系统可靠性与安全性的往往不是单次模型调用，而是上下文管理、权限审批、会话恢复、MCP 外部工具沙箱以及多智能体协调机制。`HKUDS/OpenHarness` 将这些 Harness 核心能力解耦为清晰可审计的 Python 模块，并额外提供了 `oh --dry-run` 配置就绪度预检与完整的个人助手应用示例 `ohmo`，适合作为 Agent 工程架构参考与二次开发基座。

## 核心机制与资料入口

- **多模式运行时入口（`src/openharness/cli.py` & `src/openharness/ui/app.py`）**：`pyproject.toml` 注册 `oh` / `openharness` / `openh` 指向 `openharness.cli:app`。交互模式下，`run_repl()` 启动 `frontend/terminal` 下的 React/Ink TUI 并拉起 Python 后端进程（`--backend-only` 对应 `run_backend_host`）；非交互模式 `run_print_mode()` 支持 `text` 与 `stream-json` 输出；针对多智能体子进程队友，另提供无 TTY 的 `run_task_worker()` 逐行读取 stdin 并执行单次任务循环。
- **Dry-run 预检与 Provider 抽象（`src/openharness/api/client.py` & `README.zh-CN.md`）**：`oh setup` 将模型接入收敛为 `workflow + profile`（支持 Anthropic-Compatible、Claude Subscription、OpenAI-Compatible、Codex Subscription、GitHub Copilot），可按 profile 绑定凭据。`AnthropicApiClient` 基于 `AsyncAnthropic` 实现流式输出与指数退避重试（针对 `429/500/502/503/529` 最多重试 3 次）。`oh --dry-run` 在不请求模型、不执行工具、不连接 MCP 的前提下解析认证、skills、commands 与 MCP 配置健康度，输出 `ready` / `warning` / `blocked`。
- **MCP 接入与 `ohmo` 个人代理（`src/openharness/mcp/client.py` & `ohmo/runtime.py`）**：`McpClientManager` 通过 `AsyncExitStack` 管理 `stdio` 与 `streamable_http` 会话，统一暴露 `list_tools()` / `call_tool()` / `read_resource()`。`ohmo` 复用共享后端（`run_ohmo_backend`）和 React TUI（`launch_ohmo_react_tui`），但使用 `~/.ohmo` 独立目录维护 `soul.md`、`identity.md`、`user.md`、`memory/` 与 `gateway.json`（支持 Telegram、Slack、Discord、Feishu 长驻网关）。

### 项目流程

```mermaid
flowchart LR
  CLI["CLI 入口 (oh / ohmo)"] --> MODE{"运行模式分流"}
  MODE -->|"--dry-run"| DRY["静态解析设置/Auth/Skills/MCP<br/>输出 ready / warning / blocked"]
  MODE -->|"交互模式"| TUI["启动 React/Ink TUI<br/>+ run_backend_host"]
  MODE -->|"--print / task-worker"| HEADLESS["run_print_mode / run_task_worker<br/>非交互或子进程执行"]
  TUI --> LOOP["build_runtime + handle_line<br/>流式推理、权限审批与 MCP 工具调用"]
  HEADLESS --> LOOP
  LOOP --> MEM["Session / MEMORY.md / auto-compact 持久化"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant User as "用户 CLI (oh / ohmo)"
  participant App as "src/openharness/ui/app.py"
  participant Runtime as "openharness/ui/runtime.py"
  participant API as "AnthropicApiClient (api/client.py)"
  participant MCP as "McpClientManager (mcp/client.py)"
  User->>App: "启动 run_print_mode 或 run_repl"
  App->>Runtime: "build_runtime() 装配权限、工具与会话"
  App->>Runtime: "start_runtime() 初始化连接"
  Runtime->>MCP: "connect_all() 连接 stdio / HTTP MCP 服务"
  App->>Runtime: "handle_line(bundle, prompt)"
  Runtime->>API: "stream_message(ApiMessageRequest)"
  API-->>Runtime: "流式返回 ApiTextDeltaEvent / CompleteEvent"
  opt "模型请求调用 MCP 工具"
    Runtime->>MCP: "call_tool(server_name, tool_name, args)"
    MCP-->>Runtime: "返回工具执行文本结果"
  end
  Runtime-->>User: "输出回复并 close_runtime()"
```

*图依据：基于 `src/openharness/cli.py`、`src/openharness/ui/app.py`、`src/openharness/api/client.py`、`src/openharness/mcp/client.py` 与 `ohmo/runtime.py` 源码整理。*

## 工程实践

- **构建与前端依赖**：`pyproject.toml`（MIT 许可）要求 Python `>=3.10`，使用 `hatchling` 构建并在打包时强包含 `frontend/terminal`；`launch_ohmo_react_tui` 等启动逻辑会在缺失 `node_modules` 时自动调用 `npm install --no-fund --no-audit`，并通过 `tsx src/index.tsx` 拉起前端。
- **权限与安全测试**：交互与非交互模式在权限回调上行为不同（`run_print_mode` 与 `run_task_worker` 默认 `_noop_permission` 放行工具，自动化集成前务必确认工作目录与权限策略）。仓库 `README.zh-CN.md` 列出 `uv sync --extra dev`、`uv run pytest -q` 及 `scripts/test_harness_features.py` 等验证命令。

## 局限

- 本页是对提交 `6007fcc3` 的静态源码核对，未执行 `uv run pytest`、未实际连接模型 API 或配置 `ohmo` 网关进行运行测试。
- TUI 交互路径依赖本地 Node.js / npm 环境运行 React/Ink 前端；无 Node 环境时需使用 `-p`（print 模式）或 `--backend-only` 模式。

## 关联页面

- [agent-tool-use-interface](../methods/agent-tool-use-interface.md)
- [coding-agent-verification-loops](../methods/coding-agent-verification-loops.md)

## 参考来源

- [上游 GitHub](https://github.com/HKUDS/OpenHarness)
- [核对的 README](https://github.com/HKUDS/OpenHarness/blob/6007fcc371541e3d37fc617965378b532e194698/README.md)
- [中文说明 README.zh-CN.md](https://github.com/HKUDS/OpenHarness/blob/6007fcc371541e3d37fc617965378b532e194698/README.zh-CN.md)
- [主应用入口 src/openharness/ui/app.py](https://github.com/HKUDS/OpenHarness/blob/6007fcc371541e3d37fc617965378b532e194698/src/openharness/ui/app.py)
- [MCP 客户端 mcp/client.py](https://github.com/HKUDS/OpenHarness/blob/6007fcc371541e3d37fc617965378b532e194698/src/openharness/mcp/client.py)
- [档案与版本信息](../../sources/repos/repo-hkuds-openharness.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
