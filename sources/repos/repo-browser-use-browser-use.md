# browser-use/browser-use：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/browser-use/browser-use
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`AGENTS.md`、`MIGRATING.md`、`pyproject.toml`、`Dockerfile`、`browser_use/__init__.py`、`browser_use/cli.py`、`browser_use/mcp/cli_mcp.py`、`browser_use/agent/service.py`（提交 `8e6a1c11b8f869f066a8331f6c53975480946aee`）。
- **通读：** 已完成
- **核对的提交：** `8e6a1c11b8f869f066a8331f6c53975480946aee`
- **README：** https://github.com/browser-use/browser-use/blob/8e6a1c11b8f869f066a8331f6c53975480946aee/README.md
- **维护方短描述：** Stealth browser infrastructure for AI agents. 90.5% through bot walls on Stealth Bench V2, #1 of 7.
- **文档段落：** 产品形态（Cloud / CLI / Python Library）、Quickstart、1.0 架构与迁移说明、安全与隐私模型、MCP 服务
- **核对结论：** 该仓库在 `1.0.12` 版本重构为基于 `pydantic-ai-slim` 与持久 Python REPL 的浏览器智能体引擎：模型不再逐帧从 DOM 快照挑选单个动作，而是在持久子进程 REPL 中编写 Python 代码调用 `browser-harness` 辅助函数与原生 Chrome DevTools Protocol（CDP）驱动本地 Chromium/Chrome 或 Browser Use Cloud 浏览器。仓库对外提供 Python 库（`Agent` / `Browser` / `Tools`）、CLI（`browser-use` / `browseruse`）及 MCP Server（`browser-use --mcp`，向外部智能体暴露 `browser_exec` 等工具）。开源库本身采用 MIT 许可证（`LICENSE`、`pyproject.toml`），但默认模型 `bu-4.0` 与默认 `Browser()` 指向商业托管网关与云端浏览器，使用本地无密钥方案需显式配置 `Browser('chromium')` 与外部/本地模型。
- [README.md](https://github.com/browser-use/browser-use/blob/8e6a1c11b8f869f066a8331f6c53975480946aee/README.md)
- [AGENTS.md](https://github.com/browser-use/browser-use/blob/8e6a1c11b8f869f066a8331f6c53975480946aee/AGENTS.md)
- [browser_use/agent/service.py](https://github.com/browser-use/browser-use/blob/8e6a1c11b8f869f066a8331f6c53975480946aee/browser_use/agent/service.py)
- [browser_use/mcp/cli_mcp.py](https://github.com/browser-use/browser-use/blob/8e6a1c11b8f869f066a8331f6c53975480946aee/browser_use/mcp/cli_mcp.py)
