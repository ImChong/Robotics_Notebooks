---
type: entity
repository_owner: google-gemini
project_id: google-gemini-api-cli
title_en: "Gemini API CLI"
code: https://github.com/google-gemini/gemini-api-cli
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-gemini-api-cli.md]
sources: [../../sources/repos/google-gemini-api-cli.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "用可脚本化的命令调用 Gemini API 并输出文本、文件或交互标识，本身不是编码智能体宿主。"
---

# Gemini API CLI：Gemini API 命令行客户端

## 一句话定义

用可脚本化的命令调用 Gemini API 并输出文本、文件或交互标识，本身不是编码智能体宿主。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“终端与 API”环节解决的具体交接是：本地命令参数与授权进入gemini-api CLI，最终交付返回文本、产物路径或交互标识。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/google-gemini/gemini-api-cli/blob/9eb4b7c6427259211bfafd70a8921497e3d4656e/README.md)中的 Quick start、Command overview 给出使用入口。已核实归属为 `google-gemini`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["本地命令参数与授权"] --> B["gemini-api CLI"]
  B --> C["向指定模型服务发请求"]
  C --> D["返回文本、产物路径或交互标识"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/google-gemini/gemini-api-cli/blob/9eb4b7c6427259211bfafd70a8921497e3d4656e/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 本地命令参数与授权
  E->>T: gemini-api CLI
  T->>T: 向指定模型服务发请求
  T-->>O: 返回文本、产物路径或交互标识
```

## 工程实践

按命令和模型固定输入输出；不要在日志或交付文件中暴露 API 密钥和输入数据。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/google-gemini-api-cli.md)

## 推荐继续阅读

- [官方 README](https://github.com/google-gemini/gemini-api-cli/blob/9eb4b7c6427259211bfafd70a8921497e3d4656e/README.md)
