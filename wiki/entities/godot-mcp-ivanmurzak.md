---
type: entity
project_id: godot-mcp-ivanmurzak
project: https://github.com/IvanMurzak/Godot-MCP
code: https://github.com/IvanMurzak/Godot-MCP
repository_owner: IvanMurzak
tags: [repo, mcp, coding-agents, game-engine, tooling]
status: complete
updated: 2026-12-28
summary: "Godot C# addon 与共享 MCP server 将 RQL、脚本构建、截图及 playtest 接入 Agent；提供本地和云端模式。"
original:
  - ../../sources/repos/godot-mcp-ivanmurzak.md
sources:
  - ../../sources/repos/godot-mcp-ivanmurzak.md
related:
  - ./unity-mcp-ivanmurzak.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/model-context-protocol.md
---

# Godot-MCP：Godot 编辑器与运行时工具

## 一句话定义

Godot C# addon 与共享 MCP server 将 RQL、脚本构建、截图及 playtest 接入 Agent；提供本地和云端模式。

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
| 版本与许可 | 0.49.0；Apache-2.0，RQL/Code-Exec 依赖 PolyForm Shield 1.0.0 |
| 一手入口 | [官方项目与文档](https://github.com/IvanMurzak/Godot-MCP/tree/fb1b1680b64a7e0cefaadcdc58a8b44abc2e0746) |

## 为什么重要

面向机器人研发的可迁移价值是将自然语言任务连接工程工具、结构化反馈和可审计验证。本项目不提供机器人控制策略。

## 核心机制与流程

Godot 4.3+ .NET 版，推荐 .NET 10（8 仍支持），CLI Node.js 22.14+。GDScript 项目仍需 C# solution 与 NuGet；可继续写 GDScript。Addon 连接固定 9.7.3 的共享 server，Cloud 默认，Custom 本地或自托管。Tool_Rql.Run 将执行转交 MainThread，RunQuery/Mutate 分离读写；每条 mutation statement 独立校验和 undo，多语句前面已提交的修改不会因后续失败自动回滚。支持 dry_run，默认 200 目标/statement。脚本检查、C# build、截图和 game-run 提供反馈；运行时需主动 Initialize/Connect。

```mermaid
flowchart LR
  N0["Agent / godot-cli"] --> N1["共享 GameDev-MCP-Server"]
  N1["共享 GameDev-MCP-Server"] --> N2["godot_mcp addon"]
  N2["godot_mcp addon"] --> N3["MainThread RQL / script / screenshot"]
  N3["MainThread RQL / script / screenshot"] --> N4["结构化文本与截图"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as Agent / godot-cli
  participant S as 共享 GameDev-MCP-Server
  participant P as godot_mcp addon
  participant E as MainThread RQL / script / screenshot
  A->>S: MCP 工具请求
  S->>P: SignalR 路由
  P->>E: 执行宿主操作
  E-->>P: 结果或错误
  P-->>S: 工具结果
  S-->>A: 返回供验证
```

## 工程实践

godot-cli install-plugin 加入 addon、NuGet 与启用状态；在 .NET 编辑器选择 Custom、生成 token、启动本地服务，setup-mcp 指向同 URL。Web 导出须在同版普通非 .NET Godot 处理纯 GDScript 游戏；不代表 C# 游戏可导出。

## 验证与评测

README 引用 RQL sandbox 约 2–3 调用/8k token vs 37 调用/169k token，不是 Godot 编辑器独立实测。Node 24 TypeScript 构建成功，project-csproj/rql/setup-mcp 三组 81 个原仓测试通过；未编译 .NET addon 或运行 Godot、服务及导出游戏。

## 局限与风险

默认本地 auth none 对同机进程开放；建议 token，避免提交 user://godot-mcp-config.json 明文 token。Cloud 错误日志可能带项目内容。C# 执行与运行时反射需最小授权。不能替代机器人仿真或实时闭环。

## 关联页面

- [unity-mcp-ivanmurzak](./unity-mcp-ivanmurzak.md)
- [agent-tool-use-interface](../methods/agent-tool-use-interface.md)
- [coding-agent-verification-loops](../methods/coding-agent-verification-loops.md)
- [model-context-protocol](../concepts/model-context-protocol.md)

- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方资料与版本核对](../../sources/repos/godot-mcp-ivanmurzak.md)
- [官方项目](https://github.com/IvanMurzak/Godot-MCP/tree/fb1b1680b64a7e0cefaadcdc58a8b44abc2e0746)

## 推荐继续阅读

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
