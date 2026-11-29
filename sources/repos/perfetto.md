# Perfetto 官方仓库与追踪技术文档

- **类型：** 官方仓库与技术文档
- **机构：** 谷歌（Google）
- **代码：** https://github.com/google/perfetto
- **项目：** https://perfetto.dev/
- **许可证：** Apache-2.0
- **版本：** SDK 示例与发布包为 [v59.1](https://github.com/google/perfetto/releases/tag/v59.1)，源码提交 `1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d`。架构与 Linux 文档用 [官方文档快照](https://github.com/google/perfetto/tree/6ff067a989b7609a5887e26e966217db0f2d689a/docs) 交叉核对。页面不假设文档主线的每项功能都已进入旧版本。
- **核对范围：** 官方 README 的录制、查询和组件；Service Model、Buffers and Dataflow、In-App Tracing、Linux Cookbook、Trace Analysis Overview 的技术路径；发布版 `examples/sdk/example.cc`、`trace_categories.cc`、`example_system_wide.cc` 与 SDK 初始化、会话和缓冲区调用。非整仓代码审阅。
- **通读：** 已完成

## 一手入口

- [官方项目 README](https://github.com/google/perfetto/blob/6ff067a989b7609a5887e26e966217db0f2d689a/README.md)
- [Service Model](https://perfetto.dev/docs/concepts/service-model) · [Buffers and Dataflow](https://perfetto.dev/docs/concepts/buffers)
- [Recording In-App Traces](https://perfetto.dev/docs/getting-started/in-app-tracing) · [Tracing on Linux](https://perfetto.dev/docs/getting-started/linux-cookbook)
- [Trace Analysis Overview](https://perfetto.dev/docs/analysis/getting-started) · [Perfetto UI](https://ui.perfetto.dev/)
- [发布版进程内录制示例](https://github.com/google/perfetto/blob/v59.1/examples/sdk/example.cc) · [系统级录制示例](https://github.com/google/perfetto/blob/v59.1/examples/sdk/example_system_wide.cc)

## 核对摘记

- 会话配置来自 consumer；producer 注册数据源，服务负责启动、缓冲和读回。多进程快路径先写 producer 共享内存，再提交给服务集中缓冲；Linux `ftrace` 还有独立内核缓冲。
- 进程内示例只启用 `track_event` 的 `rendering` 分类，停止后把会话读回，实际输出文件名以代码的 `example.pftrace` 为准。
- 解析后的 `slice` 提供事件时间与时长；内核调度、应用切片、采样剖析和数据丢失诊断是不同信号。分析前须确认对应数据源确实采到。
- **对 wiki 的映射：** [Perfetto 工具详情](../../wiki/entities/perfetto.md)
