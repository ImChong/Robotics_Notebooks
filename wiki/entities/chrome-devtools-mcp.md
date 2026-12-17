---
type: entity
repository_owner: ChromeDevTools
project_id: chrome-devtools-mcp
title_en: "Chrome DevTools MCP"
code: https://github.com/ChromeDevTools/chrome-devtools-mcp
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/chrome-devtools-mcp.md]
sources: [../../sources/repos/chrome-devtools-mcp.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "在已授权页面检查 DOM、控制台、网络和性能，以可观察结果验证自己的网页修改。"
---

# Chrome DevTools MCP：供编码智能体调用的浏览器调试工具

## 一句话定义

在已授权页面检查 DOM、控制台、网络和性能，以可观察结果验证自己的网页修改。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“调试与数据”环节解决的具体交接是：自己的开发页面进入客户端发出 MCP 请求，最终交付汇总日志与性能证据。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/ChromeDevTools/chrome-devtools-mcp/blob/57eb74e3c917bbd9965a556230a962f35d92e49a/README.md)中的 Key features、MCP Client configuration、Usage statistics 给出使用入口。已核实归属为 `ChromeDevTools`，状态为公开仓库；代码许可证 **BSD-3-Clause**。

```mermaid
flowchart LR
  A["自己的开发页面"] --> B["客户端发出 MCP 请求"]
  B --> C["Chrome DevTools MCP 读取或验证页面状态"]
  C --> D["汇总日志与性能证据"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/ChromeDevTools/chrome-devtools-mcp/blob/57eb74e3c917bbd9965a556230a962f35d92e49a/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 自己的开发页面
  E->>T: 客户端发出 MCP 请求
  T->>T: Chrome DevTools MCP 读取或验证页面状态
  T-->>O: 汇总日志与性能证据
```

## 工程实践

使用测试浏览器与自有页面；不要把带真实账号会话的浏览器或包含敏感数据的日志接给未知客户端。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/chrome-devtools-mcp.md)

## 推荐继续阅读

- [官方 README](https://github.com/ChromeDevTools/chrome-devtools-mcp/blob/57eb74e3c917bbd9965a556230a962f35d92e49a/README.md)
