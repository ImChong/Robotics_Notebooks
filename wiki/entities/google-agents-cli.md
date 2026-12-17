---
type: entity
repository_owner: google
project_id: google-agents-cli
title_en: "Agents CLI"
code: https://github.com/google/agents-cli
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-agents-cli.md]
sources: [../../sources/repos/google-agents-cli.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "给编码智能体提供智能体创建、评估、部署与日常运维命令及技能。"
---

# Agents CLI：Google Cloud 智能体开发和部署 CLI

## 一句话定义

给编码智能体提供智能体创建、评估、部署与日常运维命令及技能。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“编排与部署”环节解决的具体交接是：应用需求与目标环境进入CLI 生成或增强项目骨架，最终交付经审批走云部署。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/google/agents-cli/blob/0a7dacd87a6785c8b842f3edf3110af2bccf256c/README.md)中的 Get Started、CLI Commands、Architecture 给出使用入口。已核实归属为 `google`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["应用需求与目标环境"] --> B["CLI 生成或增强项目骨架"]
  B --> C["执行本地验证或评估"]
  C --> D["经审批走云部署"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/google/agents-cli/blob/0a7dacd87a6785c8b842f3edf3110af2bccf256c/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 应用需求与目标环境
  E->>T: CLI 生成或增强项目骨架
  T->>T: 执行本地验证或评估
  T-->>O: 经审批走云部署
```

## 工程实践

使用测试项目区分本地脚手架和付费云资源；上线前独立验证 IAM、成本和回滚。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/google-agents-cli.md)

## 推荐继续阅读

- [官方 README](https://github.com/google/agents-cli/blob/0a7dacd87a6785c8b842f3edf3110af2bccf256c/README.md)
