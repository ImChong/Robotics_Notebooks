---
type: entity
project_id: gamref-mcp
project: https://gamref.com/mcp
tags: [gamref, mcp, coding-agents, game-engine, tooling]
status: complete
updated: 2026-12-28
summary: "面向 Agent 的游戏 UI 参考检索服务，返回模式摘要、层级树、设计 tokens、九宫格及状态机；非编辑器控制器，未确认开源。"
original:
  - ../../sources/sites/gamref-mcp.md
sources:
  - ../../sources/sites/gamref-mcp.md
related:
  - ./unity-mcp-ivanmurzak.md
  - ./godot-mcp-ivanmurzak.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/model-context-protocol.md
---

# GamRef MCP：游戏界面设计参考服务

## 一句话定义

面向 Agent 的游戏 UI 参考检索服务，返回模式摘要、层级树、设计 tokens、九宫格及状态机；非编辑器控制器，未确认开源。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCP | Model Context Protocol | Agent 与外部工具的交互协议 |
| CLI | Command Line Interface | 命令行操作或客户端配置 |
| UI | User Interface | 编辑器或游戏界面与交互 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 游戏界面参考服务（GamRef） |
| 版本与许可 | 托管 Pro 服务；源码及 OSS 许可未确认 |
| 一手入口 | [官方项目与文档](https://gamref.com/mcp) |

## 为什么重要

面向机器人研发的可迁移价值是将自然语言任务连接工程工具、结构化反馈和可审计验证。本项目不提供机器人控制策略。

## 核心机制与流程

公开文档给出 https://gamref.com/api/mcp，Streamable HTTP + OAuth。一般 get_pattern_summary 取得跨游戏模式，再 find_patterns/list_game_screens 选案例、get_screen_spec 获取结构、按需 get_screen_image；game_style/reusable_components/game_flow 支持跨页一致性。官方称 10 万+ 游戏界面，为厂方自报；工具名来自公开文档而非实际 tools/list 或源码。

```mermaid
flowchart LR
  N0["Agent 提出界面需求"] --> N1["OAuth 远程 MCP"]
  N1["OAuth 远程 MCP"] --> N2["模式摘要和候选页面"]
  N2["模式摘要和候选页面"] --> N3["GameUISpec / 按需截图"]
  N3["GameUISpec / 按需截图"] --> N4["Agent 自行实现并验证"]
```

## 源码运行时序图

**不适用**：无已核验公开源码或授权服务运行；上图仅描述公开 API 文档的功能路径。

## 工程实践

官网 /mcp 要求 Pro 后选择客户端并完成 OAuth，不是免费注册即可调用 remote MCP。网页浏览可免费，官方 OAuth 路线无需自行申请 API key。可作仿真交互界面或 HMI 设计参考。

## 验证与评测

公开网页及技术说明 HTTP 200；用户提供仓库 https://github.com/itsjcole/gamref 网页/API 均 404，git clone 无法访问，无法区分私有或删除。MCP 页称 60 次/分钟、1500 次/天；llms-zh.txt 为 30 次/分钟、1000 次/天，文档冲突，实际额度以账号服务为准。未调用付费 MCP，未测延迟或验证库规模。

## 局限与风险

条款限制复制、批量下载、重售及特定训练用途；第三方游戏截图和素材权利并不因 MCP 返回而转让。付费生成消耗 Credits。不可将 API 可调用等同开源、免费或可自托管。

## 关联页面

- [unity-mcp-ivanmurzak](./unity-mcp-ivanmurzak.md)
- [godot-mcp-ivanmurzak](./godot-mcp-ivanmurzak.md)
- [agent-tool-use-interface](../methods/agent-tool-use-interface.md)
- [coding-agent-verification-loops](../methods/coding-agent-verification-loops.md)
- [model-context-protocol](../concepts/model-context-protocol.md)

- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方资料与版本核对](../../sources/sites/gamref-mcp.md)
- [官方项目](https://gamref.com/mcp)

## 推荐继续阅读

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
