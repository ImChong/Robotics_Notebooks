# Paradev（原 Superset）官方仓库

- **类型：** 编码智能体工作区与开发工具
- **官方仓库：** https://github.com/ParadevAI/Paradev
- **固定版本：** [`547e8598`（2026-11-30）](https://github.com/ParadevAI/Paradev/tree/547e8598ba8b6cd50631406da5accf9508632024)
- **核对范围：** 2026-12-01 通读官方 README，核对工作区与首次运行指南、仓库许可证、CLI 创建命令、本地主机工作区路由与 worktree 创建函数。未安装产品或运行联网功能。
- **通读：** 已完成
- **许可与边界：** 主仓 MIT；本地桌面工作区与 CLI 属免费范围，官方移动端、远程访问、自动化及托管工作区有不同服务计划。模型提供方凭据与使用计费另算。

## 一手材料

- [工作区](https://docs.paradev.com/workspaces)：本地分支式工作区用 worktree；云端工作区使用独立 clone；无项目 session 另走 scratch 目录。
- [首个并行会话](https://docs.paradev.com/first-workspace)：从建工作区到查看差异，并在测试、暂存、提交后发 PR；这不是自动正确性或安全保证。
- [CLI 创建入口](https://github.com/ParadevAI/Paradev/blob/547e8598ba8b6cd50631406da5accf9508632024/packages/cli/src/commands/workspaces/create/command.ts)：指定项目的分支路径走 `workspaces.create`；`checkout=local` 和无项目 session 分别走其他接口。
- [主机 handler](https://github.com/ParadevAI/Paradev/blob/547e8598ba8b6cd50631406da5accf9508632024/packages/host-service/src/trpc/router/workspaces/workspaces.ts) 与 [addBranchWorktree](https://github.com/ParadevAI/Paradev/blob/547e8598ba8b6cd50631406da5accf9508632024/packages/host-service/src/trpc/router/workspace-creation/shared/add-branch-worktree.ts)：解析起点、复用已有分支 checkout 或调用 Git 创建 worktree；注册本地工作区后才分发所请求的 agent。初始化脚本是否运行、是否串行等待取决于配置。

## 对 wiki 的映射

- [Paradev 工作区](../../wiki/entities/paradev-agent-workspace.md)。
