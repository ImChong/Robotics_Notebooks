# Beszel · 官方仓库与部署文档

- **类型：** repo（开源基础设施监测工具）
- **机构：** 独立维护者（henrygd）
- **链接：** <https://github.com/henrygd/beszel>
- **项目：** <https://beszel.dev/>
- **许可证：** [MIT](https://github.com/henrygd/beszel/blob/9305992e7c1fde03942f1a7992c61a6011b5e812/LICENSE)。
- **核查版本：** 2026-11-30 对照官方文档标示的 0.21.2、[v0.21.2 发布页](https://github.com/henrygd/beszel/releases/tag/v0.21.2) 与截图所示主线提交 `9305992e7c1fde03942f1a7992c61a6011b5e812`；标签与主线提交不同，不把主线旁支特性当作发布版承诺。
- **核对范围：** 通读固定提交 README、官方概览与快速开始；核对 Hub/Agent 安装、安全连接、持久化与备份章节，并逐步追踪 Go 代码中的连接、采集、落库、聚合路径。未审阅整个仓库，也未部署服务、连接真实主机或发送告警。
- **通读：** 已完成

## 一手入口

- [概览](https://beszel.dev/guide/what-is-beszel) · [快速开始](https://beszel.dev/guide/getting-started)
- [Hub 安装与备份](https://beszel.dev/guide/hub-installation) · [Agent 安装与采集权限](https://beszel.dev/guide/agent-installation)
- [通信和信任边界](https://beszel.dev/guide/security) · [环境变量](https://beszel.dev/guide/environment-variables)
- 源码路径：[Hub 注册 Agent](https://github.com/henrygd/beszel/blob/9305992e7c1fde03942f1a7992c61a6011b5e812/internal/hub/agent_connect.go) · [Hub 周期刷新和写入](https://github.com/henrygd/beszel/blob/9305992e7c1fde03942f1a7992c61a6011b5e812/internal/hub/systems/system.go) · [Agent 指标请求](https://github.com/henrygd/beszel/blob/9305992e7c1fde03942f1a7992c61a6011b5e812/agent/handlers.go) · [Agent 缓存采集](https://github.com/henrygd/beszel/blob/9305992e7c1fde03942f1a7992c61a6011b5e812/agent/agent.go) · [历史聚合](https://github.com/henrygd/beszel/blob/9305992e7c1fde03942f1a7992c61a6011b5e812/internal/records/records.go)。

## 核对摘记

- Hub 基于 PocketBase；Agent 采集主机和可见的运行时指标。WebSocket 由 Agent 发起连接，但普通历史指标刷新仍由 Hub 请求，不是 Agent 固定推送。
- Hub 的历史路径将系统统计和可用的容器统计写成 `1m` 记录，之后再按较长窗口聚合。前端实时订阅另有请求路径。
- SSH 是受信网络内的另一路径，由 Hub 发起，不提供交互式终端。跨不受信网络优先选 HTTPS 上的 WebSocket；部署时保护注册 token，按必要范围赋予 Agent 宿主权限。
- **对 wiki 的映射：** [Beszel 详情](../../wiki/entities/beszel.md)。
