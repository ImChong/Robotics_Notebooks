# HKUDS/OpenHarness：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HKUDS/OpenHarness
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `6007fcc3` 核对 `README.md`、`README.zh-CN.md`、`LICENSE`、`pyproject.toml`、`ohmo/cli.py`、`ohmo/runtime.py`、`src/openharness/cli.py`、`src/openharness/api/client.py`、`src/openharness/mcp/client.py`、`src/openharness/state/app_state.py` 与 `src/openharness/ui/app.py`
- **通读：** 已完成
- **核对的提交：** `6007fcc371541e3d37fc617965378b532e194698`
- **README：** https://github.com/HKUDS/OpenHarness/blob/6007fcc371541e3d37fc617965378b532e194698/README.md
- **维护方短描述：** "OpenHarness: Open Agent Harness with a Built-in Personal Agent--Ohmo!"
- **文档段落：** 入门指引
- **核对结论：** 该仓库（包名 `openharness-ai`，版本 `0.1.9`，MIT 许可）是一个开源 Python Agent Harness 基础设施，同时内置基于其构建的个人助手应用 `ohmo`。核心由 `src/openharness/`（Typer CLI 入口 `oh` / `openharness`、`AnthropicApiClient` 与多 Provider workflow/profile 鉴权、`McpClientManager` stdio/HTTP MCP 接入、React/Ink 前端后端宿主 `run_backend_host`、非交互模式 `run_print_mode` 与无头后台工作流 `run_task_worker`）和 `ohmo/`（以 `~/.ohmo` 为独立工作区、支持 Telegram/Slack/Discord/Feishu 网关及持久记忆）两部分组成，还提供不调用模型与工具的 `oh --dry-run` 安全预检模式。项目要求 Python `>=3.10`，使用 `hatchling` 打包，依赖 `anthropic`、`openai`、`mcp`、`typer`、`pydantic`、`httpx` 与各 IM SDK。
- [README.md](https://github.com/HKUDS/OpenHarness/blob/6007fcc371541e3d37fc617965378b532e194698/README.md)
- [pyproject.toml](https://github.com/HKUDS/OpenHarness/blob/6007fcc371541e3d37fc617965378b532e194698/pyproject.toml)
- [src/openharness/ui/app.py](https://github.com/HKUDS/OpenHarness/blob/6007fcc371541e3d37fc617965378b532e194698/src/openharness/ui/app.py)
- [ohmo/runtime.py](https://github.com/HKUDS/OpenHarness/blob/6007fcc371541e3d37fc617965378b532e194698/ohmo/runtime.py)
