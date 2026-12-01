# Herdr 官方源码与使用文档

- **源码：** [herdrdev/herdr 固定提交 e8d7d97](https://github.com/herdrdev/herdr/tree/e8d7d9705a7a2c89cef4dd42079379f05685af87)；Cargo 包标注 0.9.5，不代指各渠道的安装版本。
- **官网：** [Herdr](https://herdr.dev/) · [使用概念](https://herdr.dev/docs/concepts/) · [会话状态](https://herdr.dev/docs/session-state/) · [保存的 SSH 主机](https://herdr.dev/docs/connecting-machines/)。
- **许可：** 根目录 LICENSE 为 Apache-2.0；不涵盖第三方模型、商用服务或订阅。
- **核对日期：** 2026-12-01
- **核对范围：** 固定提交 README、LICENSE、Cargo.toml，0.9.5 版 concepts、session-state、connecting-machines 与 socket-api 关键接口，及本地启动、客户端握手与服务端渲染源码。仅静态核查，未安装 Herdr 或验证实际连接。
- **通读：** 已完成

## 核查要点

- [入口探测](https://github.com/herdrdev/herdr/blob/e8d7d9705a7a2c89cef4dd42079379f05685af87/src/server/autodetect.rs)：检查终端和现有客户端套接字，没有服务端才启动 daemon 并等待连接，然后运行薄客户端。
- [握手](https://github.com/herdrdev/herdr/blob/e8d7d9705a7a2c89cef4dd42079379f05685af87/src/client/handshake.rs) 与 [headless 服务端](https://github.com/herdrdev/herdr/blob/e8d7d9705a7a2c89cef4dd42079379f05685af87/src/server/headless.rs)：终端握手携带客户端几何与能力，服务端管理 PTY 和会话状态、接收输入、渲染并发送帧。
- 会话可分离与重连；服务端重启后通常恢复的是布局、工作目录等快照，不是旧进程。支持的客户端可通过原生会话引用续接；某些环境的实验性 live handoff 是另一条路径。
- 保存的远程配置依赖 OpenSSH 验证；局部会话 API 具备操作权限，不把连接能力等同于跨服务器共享状态。
- **映射：** [Herdr Wiki 节点](../../wiki/entities/herdr.md)。
