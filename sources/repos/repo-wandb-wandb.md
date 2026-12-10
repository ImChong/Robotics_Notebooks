# wandb/wandb：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/wandb/wandb
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `1e946e0f54d27ebe83f0139998b9a537c0c2d6b9` 提交下的 `README.md`、`pyproject.toml`、`wandb/__init__.py`、`wandb/sdk/wandb_init.py`、`wandb/cli/cli.py` 与 `core/cmd/wandb-core/main.go`。
- **通读：** 已完成
- **核对的提交：** `1e946e0f54d27ebe83f0139998b9a537c0c2d6b9`
- **README：** https://github.com/wandb/wandb/blob/1e946e0f54d27ebe83f0139998b9a537c0c2d6b9/README.md
- **维护方短描述：** The AI developer platform. Use Weights & Biases to train and fine-tune models, and manage models from experimentation to production.
- **文档段落：** Documentation、Quickstart (Install / API key / wandb.init)
- **核对结论：** 该仓库（MIT 许可）是机器学习实验追踪、产物管理与超参调优平台 Weights & Biases 的官方开源客户端与核心服务仓库。仓库以 Hatchling 打包 Python SDK 与 Click CLI（入口 `wandb.cli.cli:cli`，别名 `wandb` 与 `wb`，核心运行接口 `wandb.init()` / `Run.log()` / `Artifact`），同时内嵌 Go 编写的高性能后台服务 `core/cmd/wandb-core/main.go`（负责 Protobuf 数据流、GraphQL API 通信、S3/GCS/Azure 文件传输、OpenTelemetry 与终端 TUI `leet`）及 Rust Parquet 封装模块。使用云端托管实验记录需注册 W&B API Key 或配置自托管/离线模式。
- [README.md](https://github.com/wandb/wandb/blob/1e946e0f54d27ebe83f0139998b9a537c0c2d6b9/README.md)
- [pyproject.toml](https://github.com/wandb/wandb/blob/1e946e0f54d27ebe83f0139998b9a537c0c2d6b9/pyproject.toml)
- [wandb/__init__.py](https://github.com/wandb/wandb/blob/1e946e0f54d27ebe83f0139998b9a537c0c2d6b9/wandb/__init__.py)
- [core/cmd/wandb-core/main.go](https://github.com/wandb/wandb/blob/1e946e0f54d27ebe83f0139998b9a537c0c2d6b9/core/cmd/wandb-core/main.go)
