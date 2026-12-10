# HKUDS/DeepCode：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HKUDS/DeepCode
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `9e327050cd7baab228b69ef82a0bb15fc3b8bf4d` 下的 `README.md`、`setup.py`、`pyproject.toml`、`requirements.txt`、`deepcode.py`、`app_server/__main__.py`、`app_server/service.py`、`app_server/runtime_probe.py`、`cli/approvals_cli.py` 与 `cli/tui/app.py`。
- **通读：** 已完成
- **核对的提交：** `9e327050cd7baab228b69ef82a0bb15fc3b8bf4d`
- **README：** https://github.com/HKUDS/DeepCode/blob/9e327050cd7baab228b69ef82a0bb15fc3b8bf4d/README.md
- **维护方短描述：** "DeepCode: Open Agentic Coding (Agent Harness & Loop Engineering & Multi-Agent Orchestration)"
- **核对结论：** 该仓库为开源多智能体编码系统 `deepcode-hku`（MIT 许可，Python >= 3.12），将 TUI、Desktop、Web 与无头 CLI（`exec` / `loop` / `schedule` / `automation`）统一挂载在本地共享后台服务与 SQLite 持久化内核之上。命令行主入口为 `deepcode.py`（默认拉起 `cli.tui.app`），本地服务入口为 `app_server.__main__:main` 及回环 HTTP/WebSocket 服务 `app_server/service.py`，核心包包括 `core/`（应用域 `DeepCodeApplication`、MCP 客户端与内置 Skills）、`workflows/`（`agent_orchestration_engine`）、`tools/` 与 `prompts/`。支持 Anthropic、OpenAI 兼容接口及 `google-genai` 等模型提供方；本次核对仅基于静态源码与打包清单阅读，未安装依赖、连接外部模型 API 或运行自动化测试。
- [README.md](https://github.com/HKUDS/DeepCode/blob/9e327050cd7baab228b69ef82a0bb15fc3b8bf4d/README.md)
- [setup.py](https://github.com/HKUDS/DeepCode/blob/9e327050cd7baab228b69ef82a0bb15fc3b8bf4d/setup.py)
- [deepcode.py](https://github.com/HKUDS/DeepCode/blob/9e327050cd7baab228b69ef82a0bb15fc3b8bf4d/deepcode.py)
- [app_server/service.py](https://github.com/HKUDS/DeepCode/blob/9e327050cd7baab228b69ef82a0bb15fc3b8bf4d/app_server/service.py)
