# larksuite/cli：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/larksuite/cli
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `8c3fe096675f7acf8faa8638be10e6527e9ab2e8` 提交下的 `README.md`、`README.zh.md`、`AGENTS.md`、`Makefile`、`package.json`、`go.mod`、`main.go`、`cmd/root.go`、`cmd/bootstrap.go`、`affordance/README.md` 与业务域 affordance 示例。
- **通读：** 已完成
- **核对的提交：** `8c3fe096675f7acf8faa8638be10e6527e9ab2e8`
- **README：** https://github.com/larksuite/cli/blob/8c3fe096675f7acf8faa8638be10e6527e9ab2e8/README.md
- **维护方短描述：** The official Lark/飞书 CLI tool, maintained by the larksuite team — built for humans and AI Agents. Covers core business domains including Messenger, Docs, Base, Sheets, Calendar, Mail, Tasks, Meetings, and more, with 200+ commands and 20+ AI Agent Skills.
- **文档段落：** Why lark-cli、Features、Installation & Quick Start、Three-Layer Command System、Enterprise Embedding
- **核对结论：** 该仓库（MIT 许可）是飞书/Lark 官方面向人类开发者与 AI Agent 设计的命令行工具 `lark-cli`（Go `>=1.23` 实现并附带 npm 包 `@larksuite/cli` v1.0.100 分发封装）。入口 `main.go` 调用 `cmd.Execute()`，经 `BootstrapInvocationContext()` 解析配置档案与环境变量后构建三层命令树：业务快捷命令（`shortcuts/<domain>/`）、内嵌 OpenAPI 目录快照（`internal/registry/catalog/` + `cmd/service/`）与通用原始 API 调用（`cmd/api/`），并在 `--help` 与 `schema` 输出中按需延迟加载 `affordance/*.md` 提示文本。同时提供操作系统密钥链凭证存储、`extension/` 企业宿主扩展包与 26 个 AI Agent Skills（`skills/`）。
- [README.md](https://github.com/larksuite/cli/blob/8c3fe096675f7acf8faa8638be10e6527e9ab2e8/README.md)
- [main.go](https://github.com/larksuite/cli/blob/8c3fe096675f7acf8faa8638be10e6527e9ab2e8/main.go)
- [cmd/root.go](https://github.com/larksuite/cli/blob/8c3fe096675f7acf8faa8638be10e6527e9ab2e8/cmd/root.go)
- [affordance/README.md](https://github.com/larksuite/cli/blob/8c3fe096675f7acf8faa8638be10e6527e9ab2e8/affordance/README.md)
