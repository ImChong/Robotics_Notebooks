# farion1231/cc-switch：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/farion1231/cc-switch
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `32607bfbbb60bbb87b4e1b519e4080c6d23c3f20` 下的 `README.md`、`README_ZH.md`、`LICENSE`、`package.json`、`src-tauri/Cargo.toml`、`src-tauri/src/main.rs` 与 `src-tauri/src/lib.rs`。
- **通读：** 已完成
- **核对的提交：** `32607bfbbb60bbb87b4e1b519e4080c6d23c3f20`
- **README：** https://github.com/farion1231/cc-switch/blob/32607bfbbb60bbb87b4e1b519e4080c6d23c3f20/README.md
- **维护方短描述：** A cross-platform desktop All-in-One assistant for Claude Code, Codex, OpenCode,DeepSeek Harness and more. Only official website: ccswitch.io
- **核对结论：** CC Switch（v4.0.52，MIT 协议）是一款基于 Tauri 2（Rust 后端 + React 18/TypeScript/Vite 前端）构建的跨平台桌面端 AI 编程工具统一配置与代理助手，支持 Windows、macOS 与 Linux。其面向 Claude Code、Claude Desktop、Codex、Gemini CLI、Grok Build、OpenCode、OpenClaw 等 12 款客户端，提供一键切换 API 供应商（仅替换连接端点/密钥/模型而不破坏既有钩子与注释）、本地代理路由与多源模型聚合，以及 MCP 服务、Skills、Prompts、会话日志阅读与用量统计管理。Rust 核心入口为 `src-tauri/src/main.rs` 调用 `cc_switch_lib::run()`，在 `src-tauri/src/lib.rs` 中初始化托盘、单实例与深链接等 Tauri 插件，并通过 `tauri::generate_handler!` 向前端暴露 `ProviderService`、`McpService`、`SkillService`、`PromptService` 与 `ConfigService` 命令接口。

## 已核对的关键文件

- [package.json](https://github.com/farion1231/cc-switch/blob/32607bfbbb60bbb87b4e1b519e4080c6d23c3f20/package.json)
- [src-tauri/Cargo.toml](https://github.com/farion1231/cc-switch/blob/32607bfbbb60bbb87b4e1b519e4080c6d23c3f20/src-tauri/Cargo.toml)
- [src-tauri/src/main.rs](https://github.com/farion1231/cc-switch/blob/32607bfbbb60bbb87b4e1b519e4080c6d23c3f20/src-tauri/src/main.rs)
- [src-tauri/src/lib.rs](https://github.com/farion1231/cc-switch/blob/32607bfbbb60bbb87b4e1b519e4080c6d23c3f20/src-tauri/src/lib.rs)
