# Paseo 官方仓库

- **原文：** https://github.com/getpaseo/paseo/tree/b9bd2a2b057b07449826f910183c20fe065e3461
- **核对范围：** 2026-12-01 通读固定提交的 README，核对根 LICENSE、架构与 relay 文档，以及 CLI 的工作区和会话创建路径。未运行代理或远程配对。
- **通读：** 已完成
- **许可：** Apache-2.0；第三方组件保留各自许可。
- **文档：** [官方文档](https://paseo.sh/docs)；[并行工作区](https://paseo.sh/docs/parallel-development)；[连接方式](https://paseo.sh/docs/connectivity)。

## 可确认的边界

宿主机 daemon 管理工作区和代理，桌面、移动、Web、CLI 作为客户端连接。固定版本 README 宣称自身无遥测和强制登录，但上游代理需另行配置帐号或凭据。可选 relay 与直接连接是不同路径；新旧端兼容和安全策略以版本与设置为准。仓库有源码，未实测各客户端、提供商连接或外网传输。

## 实现入口

- [CLI run](https://github.com/getpaseo/paseo/blob/b9bd2a2b057b07449826f910183c20fe065e3461/packages/cli/src/commands/agent/run.ts)：连接 daemon、解析现有工作区或创建工作区、提交初始提示并按模式等待结果。
- [连接保护说明](https://github.com/getpaseo/paseo/blob/b9bd2a2b057b07449826f910183c20fe065e3461/docs/relay-endpoint-security.md)：解释兼容模式与 protected 模式，不能将 relay 的保障外推到直接连接或第三方模型调用。

## 对 wiki 的映射

- [Paseo 详情](../../wiki/entities/paseo-agent-workspace.md)
