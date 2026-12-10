---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/openhands/openhands
summary: "AI-driven development."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_128_openhands.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_128_openhands.md
---

# OpenHands

**OpenHands** 收录于 awesome-physical-ai（aichr）**第 128/384** 条，分组 **Frameworks & Libraries**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

AI-driven development.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- AI-driven development.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 128/384 |
| 分组 | Frameworks & Libraries |
| 来源清单 | aichr |
| 主链接 | <https://github.com/OpenHands/OpenHands> |
| 代码/仓库 | <https://github.com/openhands/openhands> |

## 核心原理

AI-driven development.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Frameworks & Libraries**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/OpenHands/OpenHands> |
| 代码/仓库 | <https://github.com/openhands/openhands> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

依据 `OpenHands/OpenHands` `README.md`、`package.json` 与 `bin/agent-canvas.mjs`，展示 Agent Canvas 控制中心启动本地服务并与多 ACP 编码代理后端交互的时序。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "agent-canvas (bin/agent-canvas.mjs)"
  participant Server as "Agent Canvas Server & UI"
  participant Backend as "Agent Backend (Docker/VM/Local)"
  participant ACP as "ACP 兼容代理 (OpenHands/Codex/Claude等)"
  CLI->>Server: 启动自托管 Web 控制中心与本地端口
  Server->>Backend: 按任务路由拉起沙盒或本地后端会话
  Backend->>ACP: 分发仓库上下文、自动化脚本并收集工具事件流
  ACP-->>Server: 回传代码变更、状态日志与执行结果
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (aichr 128/384)"] --> GRP["Frameworks & Libraries (resource)"]
    GRP --> ENT["OpenHands"]
    ENT --> DEV["AI 驱动研发框架 (AI-driven Development)"]
    DEV --> APP["Physical AI 工程开发 (VLA / Sim2Real)"]
    ENT -.->|"核对官方仓与版本"| REPO["GitHub 官方仓 (OpenHands/OpenHands)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：通过任务拆解、工具执行与环境反馈循环实现 AI 驱动的自主软件开发与工程问题求解。
- [Coding Agent 验证闭环 / Evidence-Based Verification Loops for Coding Agents](../methods/coding-agent-verification-loops.md)：作为面向软件工程的智能体平台，常结合自动化测试与验证闭环提升自主修改代码的可靠性。

## 参考来源

- [`sources/repos/pai_awesome_resource_128_openhands.md`](../../sources/repos/pai_awesome_resource_128_openhands.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/OpenHands/OpenHands>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/OpenHands/OpenHands)
