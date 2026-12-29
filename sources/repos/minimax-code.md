# MiniMax Code 官方源码

- **类型：** 公开仓库
- **机构：** 稀宇科技（MiniMax）
- **代码：** <https://github.com/MiniMax-AI/minimax-code>
- **项目页：** <https://code.minimax.io/about> · [Bunny 文档](https://code.minimax.io/docs/bunny/overview)
- **原文：** [技术报告](../papers/minimax-code-technical-report.md)（arXiv:2612.13801）
- **版本：** 原核对快照 [328e8f73de9aa993a94533d7f387b953cd0d0456](https://github.com/MiniMax-AI/minimax-code/tree/328e8f73de9aa993a94533d7f387b953cd0d0456)；2026-12-30 复核主干 [83d6ef829e74471eef2ab0adfac9fad361c71967](https://github.com/MiniMax-AI/minimax-code/tree/83d6ef829e74471eef2ab0adfac9fad361c71967)（根包仍为 0.8.5，领先 3 个 commit，含 README 补充 arXiv:2612.13801 引用 `#674` 与 `edit` 行号重试修复 `#721`）
- **核对范围：** README，LICENSE-STATUS，架构与发布说明，本地无界面 `exec` 执行路径，以及公开仓中的 Bunny 协调器工具守卫、任务派发、独立复核提示词、段压缩特性与主从配置入口；非逐行审计或在线验证。
- **通读：** 已完成

[CLI 入口](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/packages/tui/src/cli/run-exec-command.ts#L41) 建立配置与本地 adapter；[非交互 runner](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/packages/tui/src/headless/runner.ts#L188) 核对模型服务访问、会话及模型选择，并调用轮次协调器；随后将事件与结果投影给输出通道。

2026-12-30 复核补充：公开仓以 **Bunny Coordinator (Preview)** 形式包含协调器运行时模块，包括[协调器工具守卫](https://github.com/MiniMax-AI/minimax-code/blob/83d6ef829e74471eef2ab0adfac9fad361c71967/packages/agent-tools/src/desktop/local-coordinator-tool-guard.ts)（拒绝协调器调用非白名单工具）、[任务派发工具](https://github.com/MiniMax-AI/minimax-code/blob/83d6ef829e74471eef2ab0adfac9fad361c71967/packages/agent-tools/src/desktop/local-assignment-tools.ts)、[事项空间工具](https://github.com/MiniMax-AI/minimax-code/blob/83d6ef829e74471eef2ab0adfac9fad361c71967/packages/agent-tools/src/desktop/local-bunny-space-tools.ts)（`bunny_task_space_*` / `task model`）、[独立复核纪律](https://github.com/MiniMax-AI/minimax-code/blob/83d6ef829e74471eef2ab0adfac9fad361c71967/packages/local-runtime-v2/assets/agents/bunny/verdict-discipline.md)（`review_dispatch` + `assignment_claim_verdict`）、[协调器组装](https://github.com/MiniMax-AI/minimax-code/blob/83d6ef829e74471eef2ab0adfac9fad361c71967/packages/local-runtime-v2/src/application/session/bunny-composition.ts)与[段压缩接入](https://github.com/MiniMax-AI/minimax-code/blob/83d6ef829e74471eef2ab0adfac9fad361c71967/packages/local-runtime-v2/src/application/session/bunny-compaction-features.ts)；但 Bunny 的完整桌面产品 UI 与远端 Apollo 开关策略服务不在开源 CLI 独立运行面内。

[许可边界](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/LICENSE-STATUS.md) 区分第一方 MIT 和第三方的原有许可；在线服务、内部 Git 历史、npm 分发件与源码树不是同一工件。
