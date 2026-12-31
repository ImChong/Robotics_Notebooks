# @mossai/mosslive：MOSS-Live 实时交互配套 SDK（非 Mossdive 核心）

- **类型：** repo（公开 npm 分发源码）
- **发布包：** [npm](https://www.npmjs.com/package/@mossai/mosslive/v/0.2.0) · [版本元数据](https://registry.npmjs.org/@mossai%2fmosslive/0.2.0) · [tarball](https://registry.npmjs.org/@mossai/mosslive/-/mosslive-0.2.0.tgz)
- **官方入口：** [场景指南](https://platform.moss.cn/docs/scenarios/moss-live) · [模型归档](../sites/moss-live-1-1-api.md)
- **许可：** 包内 LICENSE 和 package.json 均为 MIT；第三方依赖独立许可。不是 Mossdive 商业产品的许可。
- **版本：** 2026-12-31 读取 npm latest = 0.2.0；63 份文件，tarball SHA-1 `a219b0bbec571506c5f78c4dfb4c47fee97e2d3f`（匹配 npm 元数据），SHA-256 `ef69d346b0f03ded7b4a4ae33f7cf10b6ba42fbe379aa049ce044c1600e8b34a`。指南的部分命令仍指 0.1.0；该版本无 WebRTC 导出，与 0.2.0 区分。
- **核对范围：** 下载两版实际 tgz，核读 README、LICENSE、package.json、docs/sdk.md、Agent 适配指南、sdk/index.mjs、sdk/testing.mjs、模板执行器与测试，以及 CLI 入口；对照 v0.2.0 的 WebRTC 导出、README 与 PublicRTCCall 入口。未通读全部 WebRTC 实现与第三方依赖，未执行 Pi、浏览器通话或真实硬件控制。此配套 SDK 应与 Mossdive 尚未公开的桌面核心分开。
- **通读：** 未完成

## 主要运行入口

- `bin/moss-live.mjs` 的 `init-adapter` 复制独立模板与说明，默认不覆盖现有目录。Node.js ≥22.19 macOS/Linux arm64 与 x64，0.2.0 包新增 `@mossai/mosslive/webrtc`，浏览器使用 `PublicRTCCall`，不依赖 Pi 模块。
- `sdk/index.mjs`：`connectLive` 建立 WSS 并 attach 客户端委派；或通过 `attachDelegation` 复用已有 Node ws 连接。处理 `session.delegation.created`，基于委派 ID 去重与排队，调用 `run(task,{signal,reportProgress,limits})`；结果通过 `session.commentary.append` 回传并等待相应回执。拒绝/失去回执/发送失败会停止新任务，不自动重发。取消通过 AbortController 通知执行器。
- `sdk/testing.mjs` 提供适配契约：检查非空结果、取消后停止被拥有的工作、会话隔离；可选进度检查。默认并发 1、队列 8、执行超时 600 s、取消宽限 5 s、回执超时 15 s，公开进度单条 600 UTF-8 字节、最终 2000 Unicode 字符。这些是 SDK 默认，不是 Mossdive 桌面任务延迟或机器人停机制约。

## 本次验证

Node v24.24.0，分别从官方 0.1.0、0.2.0 的实际包运行 `node package/bin/moss-live.mjs init-adapter --directory <新临时目录>`，将生成模板的 `node_modules/@mossai/mosslive` 指向原包，并运行 `node --test adapter.test.mjs`。每版 3/3 通过（非空结果、演示取消、独立 fixture）；使用的是官方示例适配器，不是实用工具执行器。未安装所有第三方依赖；没有网络模型、Pi、WebRTC、GUI 或机器人动作实验。模板中的取消只停止其模拟任务；物理执行需要接实际停止接口并确认停稳。

- [Mossdive 实体](../../wiki/entities/mossdive.md)
