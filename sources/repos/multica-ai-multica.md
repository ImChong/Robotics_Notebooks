# Multica 官方仓库与运行手册

- **类型：** repo（团队任务看板与编码 agent 调度）
- **仓库：** https://github.com/multica-ai/multica
- **核对版本：** [cdd784a（2026-11-30）](https://github.com/multica-ai/multica/tree/cdd784abad7ceb1bd26be07998358fb58266fb4a)
- **核对范围：** 通读固定版本的 README，交叉核对 CLI/Daemon 手册、自托管指南、根许可证附加条款，以及任务领取与结果完成入口；不包括所有第三方 provider 适配器或托管服务实测。
- **通读：** 已完成
- **开放范围：** 可查看源码并内部自托管。根 Multica License 是 Apache 2.0 正文附带限制，不应标成单独 Apache-2.0；服务商托管、商业嵌入、界面标识和非界面归属须按原文核查，两个 EE 目录另行授权。
- **映射：** [Multica 实体页](../../wiki/entities/multica.md)

## 固定版本一手资料

- [README](https://github.com/multica-ai/multica/blob/cdd784abad7ceb1bd26be07998358fb58266fb4a/README.md)：平台与运行机分离；Web、桌面、移动端的功能和发布范围不同。
- [CLI_AND_DAEMON.md](https://github.com/multica-ai/multica/blob/cdd784abad7ceb1bd26be07998358fb58266fb4a/CLI_AND_DAEMON.md)：agent CLI 发现、WebSocket 唤醒、轮询补偿和任务执行。
- [SELF_HOSTING.md](https://github.com/multica-ai/multica/blob/cdd784abad7ceb1bd26be07998358fb58266fb4a/SELF_HOSTING.md)：后端、Web、PostgreSQL 与可选协同编辑；默认启用部署级遥测，后端可用 `DO_NOT_TRACK` 关闭。
- [根许可证](https://github.com/multica-ai/multica/blob/cdd784abad7ceb1bd26be07998358fb58266fb4a/LICENSE)：Part I + Part II，以及 `server/ee` 和 `packages/ee` 的例外。
- [Daemon 领取策略](https://github.com/multica-ai/multica/blob/cdd784abad7ceb1bd26be07998358fb58266fb4a/server/internal/daemon/wsrpc.go)、[任务处理服务](https://github.com/multica-ai/multica/blob/cdd784abad7ceb1bd26be07998358fb58266fb4a/server/internal/handler/daemon.go)、[Daemon 执行入口](https://github.com/multica-ai/multica/blob/cdd784abad7ceb1bd26be07998358fb58266fb4a/server/internal/daemon/daemon.go)、[结果提交客户端](https://github.com/multica-ai/multica/blob/cdd784abad7ceb1bd26be07998358fb58266fb4a/server/internal/daemon/client.go)：用于约束执行图；不把工作目录隔离当成系统级沙箱。

本次仅静态核读上游实现，未安装或登录第三方 CLI、未启动服务器或 daemon，不声称跑通端到端。
