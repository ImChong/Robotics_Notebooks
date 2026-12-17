---
type: entity
repository_owner: google
project_id: google-adk-python
title_en: "Agent Development Kit for Python"
code: https://github.com/google/adk-python
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-adk-python.md]
sources: [../../sources/repos/google-adk-python.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "用 Python 声明智能体、工具与工作流，再走本地调试和评估。"
---

# Agent Development Kit for Python：Python 智能体开发套件

## 一句话定义

用 Python 声明智能体、工具与工作流，再走本地调试和评估。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“编排与部署”环节解决的具体交接是：本地 Agent 定义与用户输入进入adk run 或 adk web，最终交付返回交互结果。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/google/adk-python/blob/f7c051fb062780fac17b43168275a0ade9a2a7f9/README.md)中的 Quick Start、Run Locally 给出使用入口。已核实归属为 `google`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["本地 Agent 定义与用户输入"] --> B["adk run 或 adk web"]
  B --> C["已配置智能体与工具运行"]
  C --> D["返回交互结果"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/google/adk-python/blob/f7c051fb062780fac17b43168275a0ade9a2a7f9/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 本地 Agent 定义与用户输入
  E->>T: adk run 或 adk web
  T->>T: 已配置智能体与工具运行
  T-->>O: 返回交互结果
```

## 工程实践

用本地样例先检查工具输入输出和失败分支；Web UI 运行成功不等同云部署验证。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/google-adk-python.md)

## 推荐继续阅读

- [官方 README](https://github.com/google/adk-python/blob/f7c051fb062780fac17b43168275a0ade9a2a7f9/README.md)
