---
type: entity
title: "Paradev：并行编码 Agent 工作区与差异审查"
project_id: paradev
tags: [coding-agent, agent-orchestration, git, workspace, software-engineering]
status: complete
updated: 2026-12-01
project: https://paradev.com/
code: https://github.com/ParadevAI/Paradev
summary: "Paradev（原 Superset）为并行编码任务组织 Git worktree、分支、终端和审查界面；本地 MIT 工具与付费移动访问、自动化及云服务须分别看待。"
sources:
  - ../../sources/repos/paradevai-paradev.md
original:
  - ../../sources/repos/paradevai-paradev.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-tool-use-interface.md
  - ./stablyai-orca.md
---

# Paradev：并行编码 Agent 工作区与差异审查

*Paradev: Parallel Coding Agent Workspaces and Git Review*

## 一句话定义

Paradev（原 Superset）在同一界面启动多个编码 Agent，把本地任务的分支、工作目录、运行会话与改动审查关联在一起。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CLI | Command-Line Interface | 从终端创建或检查工作区 |
| PR | Pull Request | 暂存、提交、推送后进入的变更审查 |
| MCP | Model Context Protocol | 项目公开的工具接入接口 |
| PTY | Pseudoterminal | 支持交互式终端会话的系统接口 |

## 为什么重要

多个 Agent 可以分别改不同分支，并在同一个界面对照差异、预览和测试，减少追踪多个目录的成本。分开工作目录不等于进程隔离，合并仍可能冲突。

## 核心原理

- 本地分支式工作区可从新分支、已有分支或 PR 起步，关联独立 worktree；普通本地 checkout 和无项目 session 是不同入口，云端使用独立 clone。
- 工作区聚合终端、支持的对话界面、端口与 Git 状态。具体 Agent 的状态报告和恢复深度不同。
- Changes 面板用于读差异；发布 PR 属外部写操作，模型凭据、GitHub 凭据与 Paradev 账户/计划不是同一套授权。

```mermaid
flowchart LR
  repo["选择仓库与基线"] --> branch["分开任务分支和工作树"]
  branch --> run["各自运行 Agent 和测试"]
  run --> diff["审查 diff、预览与验证结果"]
  diff --> review{"人工是否认可变更"}
  review -->|"需要修改"| run
  review -->|"认可"| pr["按授权提交和发 PR"]
```

## 源码运行时序图

以下只描述源码核过的本地分支式 CLI 路径，既有工作区可被复用，未推定云端行为。

```mermaid
sequenceDiagram
  autonumber
  participant C as CLI workspaces create
  participant H as 主机 workspaces.create
  participant G as Git
  participant R as 本地工作区注册
  participant A as Agent 启动分发
  C->>H: 提交项目、分支和可选启动请求
  H->>G: 解出分支起点并查看已有 worktree
  alt 已有该分支工作树
    H->>R: 复用或采用现有工作树
  else 需要新建工作树
    H->>G: addBranchWorktree 创建 checkout
    H->>R: 注册路径和分支
  end
  opt 请求启动 Agent
    H->>A: 按配置分发或在准备步骤后运行
  end
  H-->>C: 返回工作区及启动结果
```

## 工程实践

先以低风险、非重叠文件的任务试跑两条分支，固定基线和验证命令。对照 diff、用例与预览结果后再推送；仅当使用者授权时才创建或合并 PR。工作区命令共用机器时还要检查服务端口、共享数据库和凭据。

## 局限与风险

- Worktree 只分隔工作文件，不是安全沙箱；同一主机上的 Agent 仍可能访问共享服务或凭据。
- 主仓 MIT 与服务权益分开。官方文档列出本地免费范围，移动端、远程访问、自动化与托管云资源有计划限制；从手机连接自有主机仍需主机在线。
- 仅静态核对官方文档与源码，未实测多端接力、云端、第三方订阅或应用内 PR。

## 关联页面

- [编码 Agent 验证闭环](../methods/coding-agent-verification-loops.md)：如何把差异、测试与人工审查接起来。
- [Agent 工具使用接口](../methods/agent-tool-use-interface.md)：连接能力与授权应分开。
- [Orca](./stablyai-orca.md)：另一套工作区和远程 Agent 界面，不以营销表述判断功能覆盖。

## 参考来源

- [Paradev 固定源码与官方文档核对](../../sources/repos/paradevai-paradev.md)。

## 推荐继续阅读

- [官方工作区文档](https://docs.paradev.com/workspaces)。
- [PR 与审查指南](https://docs.paradev.com/pull-requests)。
