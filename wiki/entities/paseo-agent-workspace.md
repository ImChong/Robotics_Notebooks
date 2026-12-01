---
type: entity
title: "Paseo：自托管编码代理工作区"
status: complete
updated: 2026-12-01
project_id: paseo-agent-workspace
project: https://paseo.sh/
code: https://github.com/getpaseo/paseo
tags: [coding-agent, agent-harness, git-worktree, self-hosted]
summary: "Paseo 由宿主 daemon 管理代理与 Git 工作区，桌面、移动端、Web 和 CLI 连接同一工作环境；可选 relay，但上游模型账号和文件授权仍需单独配置。"
sources:
  - ../../sources/repos/getpaseo-paseo.md
original:
  - ../../sources/repos/getpaseo-paseo.md
---

# Paseo：自托管编码代理工作区

*Paseo: Self-hosted Coding Agent Workspaces*

## 一句话定义

Paseo 把项目目录、代理进程和交互会话放在开发宿主机，由多个客户端统一选择工作区、发送任务和审阅结果。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CLI | Command Line Interface | 终端侧控制入口 |
| SDK | Software Development Kit | TypeScript 客户端集成入口 |
| E2EE | End-to-End Encryption | 官方所述可选 relay 的端到端传输保护 |
| PR | Pull Request | 审查并提交改动的入口 |

## 为什么重要

多项开发工作可以分置不同 Git 工作树，再用统一界面跟踪与评审。不必让每台移动设备都持有代码副本或安装模型代理。它管理的是软件开发进程，不是机器人实时控制器。

## 核心原理

宿主 daemon 保留开发环境，客户端经本地或远程连接管理进程。任务可复用已有工作区，也可创建工作树隔离日常文件改动；隔离的是 Git 工作目录，不是共享凭据、网络、硬件或宿主权限。

```mermaid
flowchart LR
  clients["桌面 / 移动端 / Web / CLI"] --> daemon["宿主 daemon"]
  daemon --> work["工作区与可选 Git 工作树"]
  work --> provider["所配置的编码代理"]
  provider --> review["日志与代码审查"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant C as CLI run
  participant D as DaemonClient
  participant S as 宿主 daemon
  C->>D: 连接并解析工作区选择
  opt 需要新工作区
    D->>S: createWorkspace
    S-->>D: 返回工作区和目录
  end
  C->>D: createAgent 携带工作区与初始提示
  D->>S: 转发创建请求
  S-->>D: 返回代理会话
  opt 前台等待模式
    C->>D: waitForFinish
    D-->>C: 最终状态
  end
```

图对应官方 CLI `run.ts`；不是移动端连接或 provider 内部的时序。

## 工程实践

从低权限宿主和不含凭据的仓库开始，每项任务单独工作树；合并前按[编码代理验证闭环](../methods/coding-agent-verification-loops.md)复查差异与测试。要跑机器人驱动或部署，另设审批和硬件边界。

## 局限与风险

- 根 Apache-2.0 不覆盖独立提供商的工具、订阅和许可。README 所述不强制登录指 Paseo，不代表 Claude Code、Codex 等不需要自身身份。
- 可选 relay 的保护不覆盖直接连接、宿主本地日志或代理模型服务。旧版本兼容模式与新版 protected 模式保障不同；部署应核对两端版本、传输路径和 daemon 策略。
- 插件运行在宿主及连接客户端的信任边界内；慎装第三方插件。本页核对源码，未实测手机配对与实际模型执行。

## 关联页面

- [编码代理验证闭环](../methods/coding-agent-verification-loops.md)
- [智能体工具接口](../methods/agent-tool-use-interface.md)
- [Orca](./stablyai-orca.md)

## 参考来源

- [官方仓库核读与源码入口](../../sources/repos/getpaseo-paseo.md)

## 推荐继续阅读

- [Paseo 官方并行开发说明](https://paseo.sh/docs/parallel-development)
