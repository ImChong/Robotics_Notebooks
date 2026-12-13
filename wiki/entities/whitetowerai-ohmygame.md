---
type: entity
tags: [repo, coding-agents, game-development, playtesting]
status: complete
updated: 2026-12-13
project_id: whitetowerai-ohmygame
project: https://ohmygame.ai/
code: https://github.com/WhiteTowerAI/ohmygame
repository_owner: WhiteTowerAI
summary: "开源游戏创作工作台，把编程智能体、素材画布、实时预览与可交互试玩放在同一个桌面应用。"
original:
  - ../../sources/repos/whitetowerai-ohmygame.md
sources:
  - ../../sources/repos/whitetowerai-ohmygame.md
related:
  - ./hkuds-game-anything.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-tool-use-interface.md
---

# OhMyGame：开源 AI 游戏创作工作台 | OhMyGame: The open-source studio for making games with AI

## 一句话定义

WhiteTowerAI 的 OhMyGame 把游戏设计、素材整理、写代码、实时预览和试玩反馈组织在同一个项目里。它是创作工作台，不是独立的游戏引擎或训练好的游戏智能体。

## 英文缩写速查

| 缩写 | 英文全称 | 本项目含义 |
|---|---|---|
| SSE | Server-Sent Events | 本地 daemon 向界面推送会话与运行状态 |
| MCP | Model Context Protocol | 为外部智能体提供部分画布、媒体和试玩工具 |

## 为什么重要

智能体写完的游戏能编译，不代表能玩。把预览和试玩接回同一会话后，可以让它检查页面反应和运行状态，而不是只凭代码推测游戏行为。

## 核心机制

React/Electron 界面与本地 Fastify daemon 分离。daemon 管理项目、会话和预览；素材画布组织设计稿、图像、视频、三维资产和音频。模型或编程智能体由使用者接入。

```mermaid
flowchart LR
    A["游戏需求与素材"] --> B["智能体编辑项目"]
    B --> C["启动预览"]
    C --> D["试玩并观察反馈"]
    D -->|修正| B
    D -->|人工验收| E["可选发布"]
```

## 源码运行时序

依据固定快照的 [daemon/app.ts](https://github.com/WhiteTowerAI/ohmygame/blob/12f7e671c7db48ec2e55f2d1d1e81435d21e82ed/src/daemon/app.ts)、[playtest-tools.ts](https://github.com/WhiteTowerAI/ohmygame/blob/12f7e671c7db48ec2e55f2d1d1e81435d21e82ed/src/daemon/playtest-tools.ts) 与 [owned-playtest.ts](https://github.com/WhiteTowerAI/ohmygame/blob/12f7e671c7db48ec2e55f2d1d1e81435d21e82ed/src/daemon/owned-playtest.ts)。

```mermaid
sequenceDiagram
    participant U as 创作界面
    participant D as 本地 daemon
    participant A as 智能体会话
    participant P as 预览与试玩驱动
    U->>D: 提交项目会话请求
    D->>A: 按配置运行智能体
    A->>P: 打开预览并请求观察或输入
    P-->>A: 返回试玩会话和状态
    D-->>U: SSE 推送运行事件
```

## 工程实践与局限

先用一个浏览器小游戏验证「编辑、启动、观察、修正」闭环。试玩工具能提供交互反馈，但不是自动质量保证；复杂关卡和多人同步需独立验收。本地 daemon 不等同本地模型，选用云模型时提示词仍发给相应提供方。社区发布是独立步骤。本次只做静态源码核查，未启动应用、提交素材或调用模型。

## 结论

它更适合做带试玩反馈的游戏原型，不提供通用游戏通关能力的实测结论。

## 关联页面

- [编程智能体验证闭环](../methods/coding-agent-verification-loops.md) · [智能体工具调用](../methods/agent-tool-use-interface.md)
- [HKUDS Game-Anything](./hkuds-game-anything.md)：后者侧重游戏化学习与可检验规则，不是同一个项目。

## 参考来源

- [官网与源码归档](../../sources/repos/whitetowerai-ohmygame.md) · [作者运行时说明](https://github.com/WhiteTowerAI/ohmygame/blob/12f7e671c7db48ec2e55f2d1d1e81435d21e82ed/docs/runtime.md)

## 推荐继续阅读

先看作者的运行时说明和试玩工具契约，再决定需要接入哪些模型、素材工具和发布服务。
