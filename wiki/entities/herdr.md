---
type: entity
project_id: herdr
project: https://herdr.dev/
code: https://github.com/herdrdev/herdr
tags: [coding-agents, software-engineering, agent-infrastructure, cli, tool, herdrdev]
topic: [ai-agents]
status: complete
updated: 2026-12-01
summary: "Herdr 用 Rust 薄客户端连接常驻服务端，服务端管理编码 Agent 的终端；分离和重连不重启现存进程，服务端重启后的布局恢复则不等于旧进程继续运行。"
sources:
  - ../../sources/repos/herdr.md
original:
  - ../../sources/repos/herdr.md
related:
  - ./stablyai-orca.md
  - ../concepts/coding-agent-orchestration-and-cognitive-oversight.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-tool-use-interface.md
---

# Herdr：编码智能体终端运行时 / Herdr Terminal Runtime for Coding Agents

## 一句话定义

Herdr 是一个终端多路复用与会话保持工具：把终端窗口与运行 Agent 和程序的服务端分开，在本机或已授权的远端机器上重新接续任务。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| TUI | Text User Interface | 终端中的可交互界面 |
| PTY | Pseudoterminal | 宿主进程和终端程序之间的伪终端接口 |
| SSH | Secure Shell | 已配置远程主机的加密连接 |
| CLI | Command-Line Interface | 操作 Herdr 或上游 Agent 的命令行入口 |
| API | Application Programming Interface | 读取会话和发起受控操作的接口 |

## 为什么重要

长时间构建、仿真和审查常比远程连接寿命长。把程序和客户端分开，可以在断连后继续观察同一个测试进程，也能把正在工作、等待输入和空闲的 Agent 分开浏览。不需要为获得这些能力更换模型。

## 核心原理

| 状态 | 行为和边界 |
|---|---|
| 客户端退出或 SSH 断开、宿主服务端仍活着 | 现有终端及其中的进程继续，由新客户端接回 |
| 普通服务端或机器重启 | 恢复保存的布局和工作目录，不保存任意旧进程；具备原生恢复能力的 Agent 可恢复自己的会话 |
| 实验性 live handoff | 支持的更新路径尝试保留运行进程，不保证在途 API 请求、事件订阅或 pane 消息不受影响 |
| 多机器浏览 | 保存的 SSH 配置有独立连接与会话；工作区、pane 与 Agent 身份归所在服务端 |
| 本地自动化 | CLI 与本地 API 可查询状态、管理会话；状态与通知是协作提示，不是任务或测试通过的判定 |

```mermaid
flowchart LR
    A["Herdr 终端客户端"] --> S["本机或已授权 SSH 主机上的会话服务端"]
    S --> T["管理 pane PTY 与进程"]
    T --> V["显示终端与 Agent 状态"]
    S --> P["保存布局与可用的 Agent 引用"]
    P --> N["重启后重建会话结构"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 用户终端
    participant A as auto_detect_launch
    participant C as 薄客户端
    participant S as headless 服务端
    participant P as pane PTY
    U->>A: 启动会话
    A->>S: 探查客户端套接字
    opt 未发现服务端
        A->>S: 启动 daemon 并等待就绪
    end
    A->>C: 运行客户端
    C->>S: 发送启动握手与终端尺寸
    S-->>C: 发送终端帧
    U->>C: 输入
    C->>S: 发送 Input
    S->>P: 转发输入到当前终端
    P-->>S: 返回终端输出
    S-->>C: 流式更新显示
    C->>S: Detach 或断开
    Note over S,P: 服务端仍存活时既有运行进程继续
```

## 工程实践

先在单台测试机用可复现、无敏感信息的长任务检查分离与重连，比较运行标识、退出状态与日志；再单独测试服务端重启，验证哪些属于会话恢复而非进程延续。使用 Git 工作区管理代码改动，使用测试和人工核对 PR 作为验收条件。

## 局限与风险

- 服务端、远端主机与终端进程的权限来自宿主系统；不要把 pane、worktree 或客户端分离当成安全沙箱。
- 模型认证、提供商额度以及团队账户条款分别受上游管理；开源终端运行时不提供模型许可或免费算力。
- 复接依赖服务端和上游 Agent 对具体模式的支持。此次资料查验未运行进程保持、网络恢复或模型调用实验。

## 关联页面

- [Orca 并行工作台](./stablyai-orca.md)：Orca 的重点是工作区组织、审查与多端交互；Herdr 的起点是服务器持有的终端进程。
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：终端状态不是验收。
- [Agent 工具使用接口](../methods/agent-tool-use-interface.md)：区分会话控制与模型工具调用。

## 参考来源

- [官方文档与运行路径归档](../../sources/repos/herdr.md)

## 推荐继续阅读

- [官方会话恢复说明](https://herdr.dev/docs/session-state/)
- [官方本地会话 API](https://herdr.dev/docs/socket-api/)
