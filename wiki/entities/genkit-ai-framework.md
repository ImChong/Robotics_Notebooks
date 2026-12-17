---
type: entity
repository_owner: genkit-ai
project_id: genkit-ai-framework
title_en: "Genkit"
code: https://github.com/genkit-ai/genkit
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/genkit-ai-framework.md]
sources: [../../sources/repos/genkit-ai-framework.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "将模型、工具和应用工作流接入同一 SDK，配有本地开发与观测界面。"
---

# Genkit：多语言 AI 应用框架

## 一句话定义

将模型、工具和应用工作流接入同一 SDK，配有本地开发与观测界面。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“设计与开发”环节解决的具体交接是：应用输入进入SDK 工作流，最终交付应用接收结构化结果与记录。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/genkit-ai/genkit/blob/2199ab7953212d4dad6e1e711fe5e02bb3dacf20/README.md)中的 Key capabilities、Implementation path、Development tools 给出使用入口。已核实归属为 `genkit-ai`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["应用输入"] --> B["SDK 工作流"]
  B --> C["模型或应用工具执行"]
  C --> D["应用接收结构化结果与记录"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/genkit-ai/genkit/blob/2199ab7953212d4dad6e1e711fe5e02bb3dacf20/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 应用输入
  E->>T: SDK 工作流
  T->>T: 模型或应用工具执行
  T-->>O: 应用接收结构化结果与记录
```

## 工程实践

先固定一种语言的 SDK 和模型提供方；各语言接口和功能覆盖应按对应文档核对。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/genkit-ai-framework.md)

## 推荐继续阅读

- [官方 README](https://github.com/genkit-ai/genkit/blob/2199ab7953212d4dad6e1e711fe5e02bb3dacf20/README.md)
