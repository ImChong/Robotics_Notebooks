# MiniMax Code 官方源码

- **类型：** 公开仓库
- **机构：** 稀宇科技（MiniMax）
- **代码：** <https://github.com/MiniMax-AI/minimax-code>
- **项目页：** <https://code.minimax.io/about>
- **原文：** [技术报告](../papers/minimax-code-technical-report.md)
- **版本：** 初始核对 [328e8f7](https://github.com/MiniMax-AI/minimax-code/tree/328e8f73de9aa993a94533d7f387b953cd0d0456)（0.8.5，2026-12-09）；2026-12-30 追加核对 [83d6ef8](https://github.com/MiniMax-AI/minimax-code/tree/83d6ef8)（2026-12-18，含 `eccd4e0` 补充的 `arXiv:2612.13801` 徽章与引用）
- **核对范围：** README、`LICENSE-STATUS.md`、`docs/architecture.md`，本地无界面 `mcode exec` 路径，以及 `bafeb38`（2026-12-07）同步进入公开仓的 **Bunny Coordinator (Preview)** 核心模块（协调器生命周期、工具门禁、任务派发/合并回报、段压缩与工作状态账本）；非逐行审计或在线运行验证。
- **通读：** 已完成

## 普通 CLI（`mcode exec`）路径

[CLI 入口](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/packages/tui/src/cli/run-exec-command.ts#L41) 建立配置与本地 adapter；[非交互 runner](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/packages/tui/src/headless/runner.ts#L188) 核对模型服务访问、会话及模型选择，并调用轮次协调器；随后将事件与结果投影给输出通道。

## Bunny Coordinator (Preview) 公开源码核对（`83d6ef8`）

截至 `83d6ef8`（MIT 许可下的公开仓），**Bunny 协调器预览实现已开源**（纠正早期核对未涵盖 Bunny 目录的记录），主要模块包括：

- **协调器编排与状态：** `packages/local-runtime-v2/src/service/bunny/orchestration/bunny.service.ts`（`BunnyService.ensure/reset/restore`，串行化根会话与备份恢复）、`workline.service.ts`、`memory/`、`conversation-search/`、`telemetry/` 与 SQLite schema（`infra/db/schema/bunny-store.ts`）。
- **提示词与系统角色：** `packages/local-runtime-v2/assets/agents/bunny/system-prompt.md` 及配套 `memory-*.md` / `verdict-discipline.md`；主对话模型默认取最低推理档、子任务取最高档（`application/session/bunny-model-defaults.ts`）。
- **工具门禁与任务派发：** `packages/agent-tools/src/desktop/local-coordinator-tool-guard.ts`（`withCoordinatorToolGuard`，在执行器侧拒绝不在协调器白名单内的工具）、`local-assignment-tools.ts`（含 `done_when` 机检标记与 `originAddress` 路由字段复制）、`local-mavis-bunny.ts`（`space` / `context.md` 管理，上限 `32000` 字符）。
- **异步回报与段压缩：** `packages/local-runtime-v2/src/service/assignment/orchestration/assignment.service.ts`（`AssignmentService.create`）、`report.service.ts`（`AssignmentReportService`，按批等待当前轮次结束后合并回报、重启恢复与复核重试）、`application/session/bunny-compaction-features.ts`（`createBunnyCompactionFeatures`，挂接工作状态账本、空间摘要、任务快照与会话检索索引）。

补充接口核查：`local-bunny-space-tools.ts`（事项空间与 task model）、`bunny-composition.ts`（协调器组装）、`verdict-discipline.md`（独立复核 review_dispatch / assignment_claim_verdict）。固定主干完整 SHA `83d6ef829e74471eef2ab0adfac9fad361c71967`，含 #674 arXiv 引用与 #721 edit 行号重试。官方 Bunny 英文文档 https://code.minimax.io/docs/bunny/overview 。

## 开放边界与许可

[docs/architecture.md](https://github.com/MiniMax-AI/minimax-code/blob/83d6ef8/docs/architecture.md) 与 [LICENSE-STATUS.md](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/LICENSE-STATUS.md) 明确区分第一方 MIT 与第三方原有许可：`packages/local-runtime-v2/src/application` **不**实例化 `DesktopService`、HTTP 入口或云端 handoff 服务；飞书/微信等远端 IM 通道适配器、桌面端完整产品服务、云端 Always-On 弹性沙箱与模型权重**不在**公开仓库内（仅在 `local-assignment-tools.ts` 保留 `platform/clientName/chatId/chatType/senderId` 路由字段）。

完整桌面产品 UI 与远端 Apollo 开关策略服务不在公开 CLI 独立运行面内。
