---
type: entity
project_id: unity-mcp-ivanmurzak
project: https://github.com/IvanMurzak/Unity-MCP
code: https://github.com/IvanMurzak/Unity-MCP
repository_owner: IvanMurzak
tags: [repo, mcp, coding-agents, game-engine, tooling]
status: complete
updated: 2026-12-28
summary: "Unity 编辑器 RQL 查询、C# 执行、截图及测试工具；支持本地或云端 MCP，由 CLI 或技能编排。"
original:
  - ../../sources/repos/unity-mcp-ivanmurzak.md
sources:
  - ../../sources/repos/unity-mcp-ivanmurzak.md
related:
  - ./unity-engine.md
  - ./unity-codex-astra-games.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/model-context-protocol.md
---

# Unity-MCP：AI Game Developer 编辑器桥接

## 一句话定义

Unity 编辑器 RQL 查询、C# 执行、截图及测试工具；支持本地或云端 MCP，由 CLI 或技能编排。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCP | Model Context Protocol | Agent 与外部工具的交互协议 |
| CLI | Command Line Interface | 命令行操作或客户端配置 |
| UI | User Interface | 编辑器或游戏界面与交互 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 维护者 | Ivan Murzak |
| 版本与许可 | 2.3.0；Apache-2.0，RQL/Code-Exec 依赖 PolyForm Shield 1.0.0 |
| 一手入口 | [官方项目与文档](https://github.com/IvanMurzak/Unity-MCP/tree/7011d639e314d925c5f78a347092b58f443e4759) |

## 为什么重要

面向机器人研发的可迁移价值是将自然语言任务连接工程工具、结构化反馈和可审计验证。本项目不提供机器人控制策略。

## 核心机制与流程

Unity 2022.3+；CLI Node.js 22.14+。插件主动通过 SignalR 连接共享 GameDev-MCP-Server（固定 9.7.3），Agent 走 stdio 或 Streamable HTTP。Cloud 默认，Custom 可本地无账号。RQL query / mutate / schema 支持筛选与批量修改，1.0.0 起取代许多旧单操作工具。csharp-exec 用 Roslyn，tests-run 支持 EditMode/PlayMode；AiToolType/AiTool 可注册自定义 C# 工具，编译游戏需显式 UNITY_MCP_RUNTIME。

```mermaid
flowchart LR
  N0["Agent / CLI"] --> N1["共享 GameDev-MCP-Server"]
  N1["共享 GameDev-MCP-Server"] --> N2["Unity 插件 SignalR"]
  N2["Unity 插件 SignalR"] --> N3["RQL / C# / tests / screenshot"]
  N3["RQL / C# / tests / screenshot"] --> N4["结果与验证"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as Agent / CLI
  participant S as 共享 GameDev-MCP-Server
  participant P as Unity 插件 SignalR
  participant E as RQL / C# / tests / screenshot
  A->>S: MCP 工具请求
  S->>P: SignalR 路由
  P->>E: 执行宿主操作
  E-->>P: 结果或错误
  P-->>S: 工具结果
  S-->>A: 返回供验证
```

## 工程实践

Installer unitypackage / OpenUPM 或 unity-mcp-cli install-plugin 安装；在 AI Game Dev 选择 Custom，启动并配置客户端。先只读 rql-query 检查场景，审核修改，再截图和运行测试。

## 验证与评测

官方 Unity 6000.6.4f1、DeepSeek Flash、20 任务×3 次，对比旧 0.93.4 与 RQL 工具面：均 59/60，平均 prompt token 138272→26013、工具调用 5.5→3.8、耗时 8.8→5.4s；特定场景作者数据，不是当前版本或机器人控制频率。Node 24 TypeScript 构建成功，manifest/port/rql/setup-mcp 四组 78 个原仓测试通过；未启动 Unity、服务和游戏。

## 局限与风险

默认本地 loopback、auth none 允许同机进程调用；建议 token、隔离与版本控制。Cloud 可能在错误日志包含项目片段。隐藏工具仍可按名调用，不是权限边界。引擎与资产另有许可。编辑器运行不代表机器人动力学正确。

## 关联页面

- [unity-engine](./unity-engine.md)
- [unity-codex-astra-games](./unity-codex-astra-games.md)
- [agent-tool-use-interface](../methods/agent-tool-use-interface.md)
- [coding-agent-verification-loops](../methods/coding-agent-verification-loops.md)
- [model-context-protocol](../concepts/model-context-protocol.md)

- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方资料与版本核对](../../sources/repos/unity-mcp-ivanmurzak.md)
- [官方项目](https://github.com/IvanMurzak/Unity-MCP/tree/7011d639e314d925c5f78a347092b58f443e4759)

## 推荐继续阅读

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
