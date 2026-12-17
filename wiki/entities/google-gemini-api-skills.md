---
type: entity
repository_owner: google-gemini
project_id: google-gemini-api-skills
title_en: "Gemini API Skills"
code: https://github.com/google-gemini/gemini-skills
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-gemini-api-skills.md]
sources: [../../sources/repos/google-gemini-api-skills.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "让智能体按统一的技能包格式获取 Gemini API、SDK 和相关交互的任务说明。"
---

# Gemini API Skills：供编码智能体调用 Gemini 的技能

## 一句话定义

让智能体按统一的技能包格式获取 Gemini API、SDK 和相关交互的任务说明。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“终端与 API”环节解决的具体交接是：API 集成问题进入宿主加载相关技能，最终交付得到待验证的代码或调用结果。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/google-gemini/gemini-skills/blob/657b8b7c87e35185b170bea202d531c4d46d7e64/README.md)中的 Skills in this repo、Installation 给出使用入口。已核实归属为 `google-gemini`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["API 集成问题"] --> B["宿主加载相关技能"]
  B --> C["按技能选择 API 或 SDK 路径"]
  C --> D["得到待验证的代码或调用结果"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/google-gemini/gemini-skills/blob/657b8b7c87e35185b170bea202d531c4d46d7e64/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: API 集成问题
  E->>T: 宿主加载相关技能
  T->>T: 按技能选择 API 或 SDK 路径
  T-->>O: 得到待验证的代码或调用结果
```

## 工程实践

技能文本提供指导而非执行权限；验证版本、模型和 SDK，避免运行过时样例或发送私密输入。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/google-gemini-api-skills.md)

## 推荐继续阅读

- [官方 README](https://github.com/google-gemini/gemini-skills/blob/657b8b7c87e35185b170bea202d531c4d46d7e64/README.md)
