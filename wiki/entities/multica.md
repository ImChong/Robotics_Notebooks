---
type: entity
title: "Multica：面向人和编码智能体的共享任务工作台"
project_id: multica
code: https://github.com/multica-ai/multica
tags: [coding-agent, developer-tools, orchestration, task-management]
status: complete
updated: 2026-12-01
summary: "Multica 将共享议题看板与实际运行编码 CLI 的机器拆开，以 daemon 领取任务、上报运行记录，并把工程产物交给人审查；源码可用、可内部自托管，根许可证有附加条款。"
related:
  - ../methods/robot-software-integration.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-tool-use-interface.md
original:
  - ../../sources/repos/multica-ai-multica.md
sources:
  - ../../sources/repos/multica-ai-multica.md
---

# Multica：面向人和编码智能体的共享任务工作台

*Multica: A Shared Workboard for People and Coding Agents*

## 一句话定义

Multica 把开发任务、指派与审查放在同一个看板，由已连接机器上的 daemon 调用安装并登录的第三方编码 CLI。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CLI | Command-Line Interface | daemon 调用的编码工具接口，不是 Multica 提供的模型 |
| API | Application Programming Interface | 看板服务与客户端的接口 |
| PR | Pull Request | 代码变更的审查入口，不能代替验证 |
| MCP | Model Context Protocol | 一部分 provider 的工具接入接口，不代表所有 adapter 能力一致 |

## 为什么重要

它解决的是跨设备、跨人员的任务归属和结果交接，而不是编辑器内补全。机器人研发中可把编写仿真日志解析器、补标定流程说明等工作分开派发，再由人用相同数据和 CI 收口。它不属于机器人控制栈，也不应接管硬实时或安全回路。

## 核心原理

- **任务控制面：** Web / Desktop 接入 Go API；PostgreSQL 存工作区状态。通过 issue 指派、运行记录和审查状态明确谁做了什么。
- **执行面：** daemon 发现已装的 provider CLI，监听服务端唤醒并领取运行任务。文档给出默认 30 秒的补偿轮询；正常 WebSocket 唤醒不需等满周期。
- **审核边界：** 官方默认流程将工作交还审查；触发、重试及交付记录只是管理信号，不保证代码通过测试，也不自动证明结论正确。

```mermaid
flowchart LR
    issue["共享议题与指派"] --> queue["服务端任务队列"]
    queue --> runner["已注册的运行机 daemon"]
    runner --> provider["运行机已有的编码 CLI"]
    provider --> result["运行日志与变更提议"]
    result --> review["人工审查与 CI 验证"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Server as Go 服务端
    participant Work as 运行机 daemon
    participant SDK as Provider CLI
    participant Review as 人工审查
    Server-->>Work: 有待处理任务时发出唤醒
    Work->>Server: 优先 WebSocket 领取，必要时走 HTTP
    Server-->>Work: 返回授权 runtime 的任务
    Work->>SDK: 在任务工作目录启动 provider
    SDK-->>Work: 返回执行事件与结果
    Work->>Server: 回传运行事件和完成状态
    Server-->>Review: 提供日志和待审查记录
```

图对齐官方手册和 `ClaimTasksWSFirst`、`ClaimTasksByRuntime`、`runTask`、`CompleteTask`；只描述对已授权工作区的常规任务，不覆盖全部 adapter 和失败分支。

## 工程实践

1. 先在无真机凭据的测试仓选择一项可复现工作，例如从样例 rosbag 元数据生成对照报告，仅绑定必要的仓库和本地目录。
2. 记录 issue、provider、运行主机和验收产物；若任务运行中追加要求，先检查当前 provider 是否支持在线补充。
3. 任务返回后查看日志与 diff，并从干净环境复跑测试；用看板状态做交接，不把「完成」当作验收。

## 局限与风险

- **源码可用，不是标准 Apache-2.0。** 根许可证保留内部自托管能力，同时对第三方托管（包括免费提供）、商业嵌入、品牌和归属另作约束，EE 目录另计。按固定版本许可证核对，不把本文当法律意见。
- **自托管控制面不等于离线使用。** 自托管文档记载默认部署级遥测及后端关闭方式；外部编码 CLI 的模型流量和凭据仍由各 provider 的配置决定。
- 工作目录不能代替进程权限隔离。限制主机可见凭据及工作区授权，并把 Git 审核与 CI 留在交付门禁。本文没有实跑服务器、外部模型或真机接入。

## 关联页面

- [机器人软件系统集成](../methods/robot-software-integration.md)：明确研发任务看板与机器人运行栈的分工。
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：从日志审计到可复现验收。
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：区分 provider 能力和系统授权。

## 参考来源

- [Multica 官方仓库与运行手册核读](../../sources/repos/multica-ai-multica.md)

## 推荐继续阅读

- [官方文档](https://www.multica.ai/docs)
- [上游自托管指南](https://github.com/multica-ai/multica/blob/cdd784abad7ceb1bd26be07998358fb58266fb4a/SELF_HOSTING.md)
