---
type: entity
project_id: openhanako
project: https://openhanako.com/
code: https://github.com/liliMozi/openhanako
tags: [llm-agents, agent-infrastructure, desktop, open-source, independent-maintainer]
status: complete
updated: 2026-12-01
summary: "HanaAgent（仓库名 OpenHanako）以桌面客户端、独立会话服务和后台调度器组织长期记忆、工具与自动化，是个人智能体应用而非机器人控制器。"
related:
  - ../concepts/agent-memory-and-dreaming.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/agent-skill-packaging.md
  - ./praisonai.md
sources:
  - ../../sources/repos/openhanako.md
  - ../../sources/sites/openhanako.md
original:
  - ../../sources/repos/openhanako.md
  - ../../sources/sites/openhanako.md
---

# HanaAgent (OpenHanako)｜带记忆与后台调度的个人桌面智能体

## 一句话定义

HanaAgent 把长期会话、记忆、工具和定时任务放进一个桌面应用。用户既可从图形界面交互，也可让其他客户端连接同一台 HanaAgent Server；仓库仍名为 OpenHanako。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| LLM | Large Language Model | 聊天和记忆编译等任务可选不同模型 |
| CLI | Command-Line Interface | 可连接现有服务端的命令行入口 |
| PWA | Progressive Web App | 服务端托管的移动网页端，不是原生 App |
| SDK | Software Development Kit | Pi SDK 提供内部会话运行时 |

## 为什么重要

它把聊天的同步回路与提醒、定时任务等后台触发分开。个人助手不需要一直占着一条对话等待，而团队可以借鉴它对会话身份、工具权限与后台执行器的划分。它不提供机器人硬实时控制或动作安全验证。

| 核心信息 | 内容 |
| --- | --- |
| 机构 | 独立维护者（liliMozi），官网声明不隶属于公司 |
| 开源与平台 | Apache-2.0；官网和 Releases 有桌面端入口；README 将 Windows 列为 Beta |
| 运行栈 | Electron/React 前端，独立 Node.js/Hono 服务，Pi SDK 会话；可接远端提供商或本地模型 |

## 核心原理

- **会话和客户端分离：** 桌面端接入独立服务，服务路由把请求交给核心引擎；CLI、PWA 等入口不需要分别实现会话状态。
- **记忆与对话分工：** Agent 初始化时配置摘要、事实存储和记忆模型；后台 ticker 按配置运行。未设置专用模型时可回退到对话模型，记忆并非每轮无条件写入。
- **触发与动作分离：** Hub 负责定时、巡检和频道路由；后台执行器可以是 Agent 会话，也可以是简单提醒或插件动作，不必每次调用模型。

```mermaid
flowchart LR
  ui["桌面或服务端客户端"] --> srv["HanaAgent Server"]
  srv --> eng["会话引擎与 Pi SDK"]
  eng --> model["配置的模型与获准工具"]
  eng --> reply["会话输出与事件"]
  agent["Agent 配置及会话数据"] --> memory["事实、摘要与记忆 ticker"]
  hub["Hub 定时或巡检"] --> route["按执行器类别分发"]
  route --> eng
  route --> simple["直接提醒或插件动作"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor U as 用户界面
  participant C as Server chat 路由
  participant D as desktop-session-submit
  participant E as 核心引擎与会话
  U->>C: 提交会话消息
  C->>D: 交给 submitDesktopSessionMessage
  D->>E: 定位会话并订阅会话事件
  D->>E: promptSession 提交模型输入
  E-->>D: 文本增量和工具事件
  D-->>C: 回传增量与结果
  C-->>U: 更新会话界面
```

图只覆盖[固定提交的互动会话路径](../../sources/repos/openhanako.md#可追踪入口)；定时任务是 Hub 的另一条路径，并非每轮聊天串行调用。

## 工程实践

- 评估时先用无敏感资料的测试工作区，分别确认聊天、记忆编译和外部渠道的数据流；只把聊天模型改为本地，并不足以证明其余功能离线。
- 从只读工具和简单通知开始；把允许访问的目录、外部发送目的地与插件权限分开审查。分享角色卡前确认是否包含记忆。
- 对机器人工程，更适合作为文档与工程工具的上层界面。涉及真机的动作仍应由独立控制与安全边界把关。

## 局限与风险

README 说明不同系统的沙盒范围不同，Windows 的命令沙盒主要隔离写入，读取和网络仍受当前用户权限约束。插件、外部渠道和模型配置会改变实际数据边界，不能从「本地运行」推导出绝不出网。官网所列 Always Online 和原生移动 App 为待上线，已有的 Server PWA 不等同于这两项。

## 与其他工具对比

[PraisonAI](./praisonai.md) 更适合在 Python 应用里组合 Agent 和工作流；HanaAgent 更偏开箱即用的个人桌面应用，把会话、角色、工作区和定时执行放在同一个界面。两者都需单独核对模型和工具的外部依赖。

## 关联页面

- [Agent 记忆与梦境](../concepts/agent-memory-and-dreaming.md)：区分原始会话、摘要和持久事实。
- [Agent 工具调用接口](../methods/agent-tool-use-interface.md)：工具输入、输出与权限声明。
- [Agent 技能封装](../methods/agent-skill-packaging.md)：技能包和插件贡献的边界。

## 参考来源

- [官方仓库与固定提交的源码入口](../../sources/repos/openhanako.md)
- [官方主页与功能状态](../../sources/sites/openhanako.md)

## 推荐继续阅读

- [官方 README：架构](https://github.com/liliMozi/openhanako#架构)
- [官方插件指南](https://github.com/liliMozi/openhanako/blob/main/PLUGINS.md)
