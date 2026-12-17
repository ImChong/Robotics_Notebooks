---
type: entity
repository_owner: google-gemini
project_id: google-gemini-cli
title_en: "Gemini CLI"
code: https://github.com/google-gemini/gemini-cli
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-gemini-cli.md]
sources: [../../sources/repos/google-gemini-cli.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "交互式终端智能体，在用户许可的工作区用模型和工具辅助编码；不同于直接调用模型的 API CLI。"
---

# Gemini CLI：终端编码智能体

## 一句话定义

交互式终端智能体，在用户许可的工作区用模型和工具辅助编码；不同于直接调用模型的 API CLI。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“终端与 API”环节解决的具体交接是：工作区与用户要求进入终端 Gemini 智能体，最终交付生成回答或待审修改。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/google-gemini/gemini-cli/blob/34a994f4e4b4017ff3682df2a6da949073b3cbea/README.md)中的 Installation、Key Features、Usage 给出使用入口。已核实归属为 `google-gemini`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["工作区与用户要求"] --> B["终端 Gemini 智能体"]
  B --> C["选择模型和已授权工具"]
  C --> D["生成回答或待审修改"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/google-gemini/gemini-cli/blob/34a994f4e4b4017ff3682df2a6da949073b3cbea/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 工作区与用户要求
  E->>T: 终端 Gemini 智能体
  T->>T: 选择模型和已授权工具
  T-->>O: 生成回答或待审修改
```

## 工程实践

只在明确工作区启用必要工具，用 diff 与测试复核产物；不把自动批准当默认。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/google-gemini-cli.md)

## 推荐继续阅读

- [官方 README](https://github.com/google-gemini/gemini-cli/blob/34a994f4e4b4017ff3682df2a6da949073b3cbea/README.md)
