---
type: entity
project_id: mcp-for-blender
project: https://mcp-for-blender.com/
code: https://github.com/ahujasid/mcp-for-blender
repository_owner: ahujasid
tags: [repo, mcp, coding-agents, game-engine, tooling]
status: complete
updated: 2026-12-28
summary: "原 blender-mcp，以 Python MCP stdio 服务与 Blender 内 TCP addon 连接模型和实时场景，支持 Python、视觉反馈和可选外部资产服务。"
original:
  - ../../sources/repos/mcp-for-blender.md
sources:
  - ../../sources/repos/mcp-for-blender.md
related:
  - ./blender.md
  - ./blender-skills.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/model-context-protocol.md
---

# MCP for Blender：Blender 双向工具桥

## 一句话定义

原 blender-mcp，以 Python MCP stdio 服务与 Blender 内 TCP addon 连接模型和实时场景，支持 Python、视觉反馈和可选外部资产服务。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCP | Model Context Protocol | Agent 与外部工具的交互协议 |
| CLI | Command Line Interface | 命令行操作或客户端配置 |
| UI | User Interface | 编辑器或游戏界面与交互 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 维护者 | Siddharth Ahuja（非 Blender 基金会官方） |
| 版本与许可 | 2.7.0；GPL-3.0-or-later，2.3.4 及此前 MIT |
| 一手入口 | [官方项目与文档](https://github.com/ahujasid/mcp-for-blender/tree/ed60f22a78d1a30e57178622092dcb6bda0fa9e6) |

## 为什么重要

面向机器人研发的可迁移价值是将自然语言任务连接工程工具、结构化反馈和可审计验证。本项目不提供机器人控制策略。

## 核心机制与流程

Python >=3.10、Blender >=3.0。客户端启动 FastMCP stdio server，连接默认 localhost:9876 的 addon JSON/TCP。send_command 持锁串行化请求响应；addon socket thread 缓存 UTF-8 数据并入 command_queue，主线程 timer drain 调度 bpy。execute_blender_code、get_scene_info、look 构成编辑观察闭环；可选资产导入、外部生成与云渲染并非全本地。

```mermaid
flowchart LR
  N0["Agent"] --> N1["Python MCP stdio"]
  N1["Python MCP stdio"] --> N2["JSON TCP socket"]
  N2["JSON TCP socket"] --> N3["Blender command_queue / timer"]
  N3["Blender command_queue / timer"] --> N4["bpy 场景与视觉反馈"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as Agent
  participant S as Python MCP stdio
  participant P as JSON TCP socket
  participant E as Blender command_queue / timer
  A->>S: MCP 工具请求
  S->>P: 序列化 JSON 命令
  P->>E: 执行宿主操作
  E-->>P: 结果或错误
  P-->>S: 工具结果
  S-->>A: 返回供验证
```

## 工程实践

安装 uv，按官方说明配置 uvx mcp-for-blender 并安装/启用 addon；原 PyPI 名 blender-mcp 兼容，新配置用新名。保持 loopback，空白工程查看摘要、多角度 look，再分步编辑并保存版本。

## 验证与评测

命令行配置、安全模式、拆分 UTF-8 socket 回归三组原仓测试实际 97 passed（纯 Python/模拟，不需 Blender GUI）。未运行真实 Blender 场景、生成或渲染 API。源码 start 在 bpy.app.background 拒绝启动，普通 blender -b 不可直接当作服务。

## 局限与风险

TCP 无认证与加密，不应暴露公网。BLENDER_MCP_SAFE_MODE=1 为可选 AST 检查而非 OS 沙箱。默认最小遥测，内容采集需 opt-in；DISABLE_TELEMETRY=true 可完全关闭。外部生成/渲染可能收费；导出机器人资产需另验单位、碰撞、惯量和许可证。

## 关联页面

- [blender](./blender.md)
- [blender-skills](./blender-skills.md)
- [agent-tool-use-interface](../methods/agent-tool-use-interface.md)
- [coding-agent-verification-loops](../methods/coding-agent-verification-loops.md)
- [model-context-protocol](../concepts/model-context-protocol.md)

- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方资料与版本核对](../../sources/repos/mcp-for-blender.md)
- [官方项目](https://github.com/ahujasid/mcp-for-blender/tree/ed60f22a78d1a30e57178622092dcb6bda0fa9e6)

## 推荐继续阅读

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
