# Agnes Harness（AgnesAI-Labs/agnes-harness）

- **标题：** Agnes Harness（AGH）
- **类型：** repo
- **来源：** AgnesAI-Labs
- **代码：** <https://github.com/AgnesAI-Labs/agnes-harness>
- **文档：** 仓库 README 与 `docs/`（含架构、安装、安全、MHS 设备指南）
- **许可：** 项目自有代码 Apache-2.0；第三方组件及部分改编文件按 `NOTICE` 与各自许可执行
- **入库日期：** 2026-10-11
- **复核日期：** 2026-12-30
- **一句话说明：** 面向 Forward Deployed Engineering（FDE）的 TypeScript agent harness，整合 Web、CLI 与 SDK 会话、工具/Skills/MCP 插件、审批和执行记录，并可通过自有 MHS 协议将设备接入任务流。
- **沉淀到 wiki：** 是 → [`wiki/entities/agnes-harness.md`](../../wiki/entities/agnes-harness.md)

## 开源状态核查（2026-10-11）

| 项 | 值 |
|----|-----|
| **开放程度** | **已开源（源码构建）** — 公开 TypeScript monorepo、examples、文档和 Apache-2.0 LICENSE |
| 发布阶段 | Developer preview / pre-alpha；尚无公开包发行、安装器或升级承诺 |
| 仓库结构 | `packages/`、`examples/`、`docs/`、`tools/`、`patches/`、`third-party/` |
| 构建环境 | 官方 README 要求 Node.js 24.10+、pnpm 10.34.5 与平台原生构建工具 |
| 运行入口 | README 给出 `mise trust` → `mise install` → `mise exec -- node tools/toolchain/run.mjs install --frozen-lockfile` → `mise exec -- node tools/toolchain/run.mjs --filter @agnes/cli build:local` → `mise exec -- node agnes.mjs serve` |
| 设备接入 | AgnesHub 是可选插件；AGH 的 MHS 设备协议通过 WebSocket 注册设备状态、工具与数据源 |
| 平台验证 | README 当前标注 macOS、Linux 持续维护检查；Windows 尚未完成端到端验证 |
| 外部贡献 | README 说明代码和文档 PR 目前限受邀内部开发者；Issues 可用于问题与用例反馈 |

历史核查依据是当时的 README、LICENSE、NOTICE 与运行/安全文档；本次已找到独立官方项目站与桌面 Release，见下节。项目自有代码公开不等于已达到生产可用性，也不等于第三方目录内全部文件都采用 Apache-2.0。

- **核对范围：** 已通读官方完整 README.zh-CN.md（含 FDE 用例、架构、插件、安装、限制与许可证），并核对 README.md 主要原文及 docs/develop/architecture.md、source-map.md、quickstart.md、judgment.md、根 agnes.mjs；不声称执行整套代码或真实机器人工况。
- **通读：** 已完成

## 2026-11 复核与报告

- 已核对官方 README、docs/develop/architecture.md、docs/develop/source-map.md、docs/guide/quickstart.md、docs/guide/judgment.md 与根 agnes.mjs；**本次未执行构建或真机测试**。
- [AGH 系统/RSI 技术报告](../papers/agnes_harness_technical_report_nov_2026.md) 与 [Sys1 1.0 模型报告](../papers/agnes_sys1_decision_model_technical_report_2026.md) 已分别归档；已核对 AGH 原始 PDF 21 页、Sys1 原始 PDF 5 页与各自 REPORT.md，但未独立复现实验。
- 相关两份技术报告不能等价于项目全部软件/模型组件的实际发布状态。

## 核心架构（README / 架构指南）

- **共享入口：** Web workbench、CLI、终端 UI 与 SDK 使用同一后端会话，任务可跨 Web 与终端续接。
- **Agent Loop：** 管理模型/工具执行、任务状态、事件记录、中断处理与恢复；当前默认循环为 @agnes/loop-default 插件；Sys1 需安装并启用 judgment 插件，Jev 仍为探索性集成。
- **扩展面：** backend plugins、Web panels、Skills、hooks 和 MCP；Cordis 与包治理用于组织插件生命周期，示例覆盖工具、面板及 full-stack plugin。
- **可审计执行：** 命令默认先请求用户批准；Trace 记录模型调用、工具调用与审批。插件包安装/启用会显示来源、版本、完整性摘要、能力 hash 与许可证。
- **物理设备：** 可选 AgnesHub 插件让 agent 调用设备声明的工具；MOS（Model Observation Standard）描述相机图像、地图、地点等观测数据。

## 重要边界

- 普通 backend plugin 在进程内以可信代码运行；命令审批与 sandbox 只覆盖支持的执行路径，**不会隔离任意插件代码**。
- Agnes 的 **MHS（Model Hardware Standard）是本项目自己的设备协议**。它与 Anthropic / HHMI Janelia 的同名 Model Hardware Standard 独立定义，不能因缩写相同而当成兼容实现。
- MHS conformance suite 不代表设备安全认证。AGH 负责高层设备任务编排；实时控制、互锁与急停仍由设备控制器承担。取消 agent 任务也不证明设备已经安全停止。
- 项目仍是 pre-alpha；接口和配置可能变动，无生产承诺。最新桌面发布、候选升级路径及 npm 包区别见下节。

## 对 wiki 的映射

- [AGH 系统技术报告](../../wiki/entities/paper-agnes-harness-rsi-technical-report.md)
- [Sys1 模型技术报告](../../wiki/entities/paper-agnes-sys1-decision-model-technical-report.md)

- [Agnes Harness 实体页](../../wiki/entities/agnes-harness.md)
- [Model Hardware Standard 概念页](../../wiki/concepts/model-hardware-standard.md) — 特别注意两个独立协议使用相同全称与缩写
- [LLM 机器人控制接口](../../wiki/concepts/llm-robotics-control-interfaces.md)

## 官方入口

- README：<https://github.com/AgnesAI-Labs/agnes-harness>
- 架构指南：<https://github.com/AgnesAI-Labs/agnes-harness/blob/main/docs/develop/architecture.md>
- 安全与信任：<https://github.com/AgnesAI-Labs/agnes-harness/blob/main/docs/guide/security.md>
- MHS 与设备：<https://github.com/AgnesAI-Labs/agnes-harness/blob/main/docs/guide/mhs.md>
- 源码安装：<https://github.com/AgnesAI-Labs/agnes-harness/blob/main/docs/guide/install.md>

## 2026-12-30 复核：Desktop 分发、更新与任务恢复

- **固定源码：** [d68303824397ab04b0070547f0d4cb546eb5b60a](https://github.com/AgnesAI-Labs/agnes-harness/tree/d68303824397ab04b0070547f0d4cb546eb5b60a)，用户截图的提交。合并 #986（Apple Developer ID、公证、旧 daemon 恢复、Windows 图标、macOS 视觉反馈）。
- **官方项目：** https://www.agnes-ai.com/agnes-harness
- **实际发布：** [Desktop 0.1.0 (60c09e60b)](https://github.com/AgnesAI-Labs/agnes-harness/releases/tag/v0.1.0-desktop.60c09e60b)，2026-12-25 03:12:41 UTC，release API latest。更早 12-23 为 0.1.0 preview。0.1.1 候选的 desktop-v0.1.1 未公开（API 404）；@agnes/harness registry 404。此前仅源码构建的描述是历史状态。
- **新增核对范围：** 固定提交的完整双语 README、英文 install、architecture、desktop-release、NOTICE、关键 runtime-mismatch/desktop-ipc/feedback、updater manifest/keys/semver/downloader/controller、Desktop main 相关调用、release notes 和相关测试；核对官方发布页、API 与 SHA256SUMS。安全和 source-map 为相关段落复核，未通读全部 monorepo 或全部测试。原始资料此前的通读记录保留。
- **公开安装器元数据：** macOS arm64 247188848 B、x64 254138096 B、Windows x64 224574706 B。获取官方 SHA256SUMS.txt，三项与 API digest 一致（未下载包，非实际安装器哈希复算）。0.1.0 发行说明明确 macOS ad hoc/未公证、Windows 未签名。
- **候选代码：** Node 24.20.0，pnpm 10.34.5，Electron 45.5.0。Web/CLI/SDK 同一 daemon；浏览器 session traffic 经 SDK WebSocket，部分管理经 BFF。0.1.1 自动更新 Ed25519 清单签名、版本与 URL 校验、包 SHA256/大小复核，主机只允许指定 HTTPS 来源；测试 feed 设置仅允许显式 127.0.0.1 端口。检查活跃/等待任务，无法确认空闲时阻塞，用户确认后重新验包，后续停止服务并安装；无法停止则报错。源代码新增发布签名、公证流程，公开 0.1.0 不具备这些保证。
- **恢复：** 桌面旧服务版本冲突通过 IPC 传递错误码、recoverDesktopRuntimeMismatch 提示确认、停止 daemon、再次启动（仅一次）；拒绝/失败不重新启动。候选 0.1.0→0.1.1 兼容 home layout 1/data format 2，早期插件内核之前版本另建 home。普通退出只停止 Web listener，可留 daemon 后台任务。
- **源码独立验证：** 5 个原始 .mjs 文件通过 Node 24.24.0 --check，22 项手写断言直接执行固定版本 verifyAndParseManifest、resolveUpdateConfig、semver、verifyFileIntegrity、recoverDesktopRuntimeMismatch，合成 Ed25519 keypair/文件，mock stopDaemon/startWorkbench；签名、篡改、未知 key、错误 tag/来源、拒绝、失败、正常恢复等均符合断言。无实际安装器、框架构建、真实模型、实际 daemon 或机器人运行。upstream d683038 的 CI · main 为 cancelled；Release Desktop 工作流 success 不等于真正发布。
- **公共基准：** README 报告 ALE Agnes 2.5 Pro Beta + AGH 21.7% pass rate、42.7 score；官方 leaderboard 页面可访问，但动态数据未提供该行，故按作者截图快照记录。
- **许可与边界：** 项目代码 Apache-2.0，NOTICE 列出独立第三方许可。MHS 仍属官方插件接入中，非实时控制和设备安全认证。Linux native Computer Use 不可用。Windows 完整端到端未验收，发布版仍 pre-alpha。

[更新后的知识页](../../wiki/entities/agnes-harness.md)
