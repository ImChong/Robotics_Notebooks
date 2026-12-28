# X-Square-Robot/xr-harness

- **仓库：** https://github.com/X-Square-Robot/xr-harness
- **论文：** [arXiv:2612.26417](https://arxiv.org/abs/2612.26417)（[本地归档](../papers/xr-harness-arxiv-2612-26417.md)）
- **项目页：** [xr-harness.md](../sites/xr-harness.md)
- **许可证：** MIT（自变量自研代码；`xr-brain/` 保留 DeepSeek Harness MIT 声明及第三方许可）
- **核查日期：** 2026-12-28（`pushed_at`: 2026-12-25，136 stars）
- **核心目录与入口（已核实 README 与目录结构）：**
  - `./xr-harness` — 统一 CLI（`verify` / `configure` / `install` / `doctor` / `start` / `stop` / `open`）。
  - `xr-brain/` — System 2 XR Brain 与 `xr-skills`（含 `xr-scene-memory`、`xr-task-instructions`）。
  - `xr-cerebellum/` — System 1 XR Cerebellum（VLA 后端如 WALL-OSS-1.0 MaaS、Watcher、Monitor、Platform MCP、Run API、Web 工作台）。
  - `rap-runtime/` — System 0 RAP v3 运行时（`Describe`/`Read`/`Write` gRPC 服务与 RoboDojo/RoboTwin/X2Real/Unitree G1/MicroDuck/`mock` 适配器）。
  - `deploy/robodojo/` — RoboDojo 评测部署入口。
- **开源状态：** **已开源（可运行）**。本地可用 `mock` RAP 适配器测试；接入 LLM / WALL X MaaS 需相应 API 凭据。
