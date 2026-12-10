# MiniMax Code 官方源码

- **类型：** 公开仓库
- **机构：** 稀宇科技（MiniMax）
- **代码：** <https://github.com/MiniMax-AI/minimax-code>
- **项目页：** <https://code.minimax.io/about>
- **原文：** [技术报告](../papers/minimax-code-technical-report.md)
- **版本：** [328e8f73de9aa993a94533d7f387b953cd0d0456](https://github.com/MiniMax-AI/minimax-code/tree/328e8f73de9aa993a94533d7f387b953cd0d0456)，根包版本 0.8.5
- **核对范围：** README，LICENSE-STATUS，架构与发布说明，以及本地无界面任务的解析、会话初始化、轮次调用、事件及终态路径；非逐行审计或在线验证。
- **通读：** 已完成

[CLI 入口](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/packages/tui/src/cli/run-exec-command.ts#L41) 建立配置与本地 adapter；[非交互 runner](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/packages/tui/src/headless/runner.ts#L188) 核对模型服务访问、会话及模型选择，并调用轮次协调器；随后将事件与结果投影给输出通道。

[许可边界](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/LICENSE-STATUS.md) 区分第一方 MIT 和第三方的原有许可；在线服务、内部 Git 历史、npm 分发件与源码树不是同一工件。
