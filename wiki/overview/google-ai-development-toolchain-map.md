---
type: overview
title_en: "Google Ecosystem AI Development Toolchain Map"
tags: [overview, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-ai-development-toolchain-list.md]
sources: [../../sources/repos/google-ai-development-toolchain-list.md]
related:
  - ../entities/google-ai-tips-2026.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
summary: "按设计、开发、编排、部署、终端和数据工具分类，区分个人项目、官方项目与历史归档。"
---

# Google 生态 AI 开发工具链选型图

*Google Ecosystem AI Development Toolchain Map*

## 一句话定义

这是一组独立工具的选型地图，不是 Google 一次发布、安装后便可接管整个研发流程的统一产品。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CLI | Command-Line Interface | 面向终端和脚本的入口 |
| ADK | Agent Development Kit | 智能体开发套件 |
| MCP | Model Context Protocol | 连接智能体与外部工具的协议 |

## 为什么重要

截图标题把多个仓库的星标相加。星标不是活跃用户、适配性或生产验收。Addy Osmani 的 Agent Skills 是个人仓库，Agent Starter Pack 已归档，不应与当前维护的 Google 组织仓库混为一谈。

## 核心机制

[Google 年度 AI 使用指南](../entities/google-ai-tips-2026.md) 从用户工作流补充动态文档、任务技能、云端隔离执行、文件切片与本地模型的使用线索；不替代本图独立仓库的安装与验证。

```mermaid
flowchart LR
  D["需求和设计"] --> C["编码与 API 调用"]
  C --> V["本地测试和设计评审"]
  V --> P["隔离运行与授权部署"]
  V -->|检查失败| C
  T["经授权的浏览器或数据工具"] -.-> V
```

| 环节 | 独立节点 | 中文定位 | 选型说明 |
|---|---|---|---|
| 设计与开发 | [Agent Skills](../entities/agent-skills-addyosmani.md) | 研发生命周期技能 | 个人仓库（Addy Osmani）；复用既有节点。 |
| 编排与部署 | [Elephant-Goldfish Model](../entities/elephant-goldfish-model.md) | 上下文分离的设计评审 | Google 组织；复用既有节点。 |
| 设计与开发 | [Stitch Design Skills](../entities/google-stitch-skills.md) | Stitch 的设计与前端技能 | 公开仓库。给兼容的编码智能体提供设计、前端转换和设计系统工作流，具体界面能力由 Stitch 服务与 MCP 提供。 |
| 设计与开发 | [Google Agent Skills](../entities/google-product-agent-skills.md) | Google 产品工作流技能 | 公开仓库。为 Google 产品提供按任务加载的 Agent Skills，不是云 SDK 或统一运行时。 |
| 设计与开发 | [Genkit](../entities/genkit-ai-framework.md) | 多语言 AI 应用框架 | 公开仓库。将模型、工具和应用工作流接入同一 SDK，配有本地开发与观测界面。 |
| 编排与部署 | [Agent Development Kit for Python](../entities/google-adk-python.md) | Python 智能体开发套件 | 公开仓库。用 Python 声明智能体、工具与工作流，再走本地调试和评估。 |
| 编排与部署 | [ADK Recipes](../entities/google-adk-recipes.md) | ADK 示例与参考实现 | 公开仓库。收集可独立试跑的 ADK recipe、架构参考和插件，不是另一套 SDK。 |
| 编排与部署 | [Agents CLI](../entities/google-agents-cli.md) | Google Cloud 智能体开发和部署 CLI | 公开仓库。给编码智能体提供智能体创建、评估、部署与日常运维命令及技能。 |
| 编排与部署 | [Agent Starter Pack](../entities/google-cloud-agent-starter-pack.md) | 已归档的 Google Cloud 智能体脚手架 | 归档，已停止维护。历史项目模板入口。现有 README 说明它已被 Agents CLI 取代。 |
| 编排与部署 | [Agent Executor (AX)](../entities/google-agent-executor-ax.md) | 声明式沙箱任务编排 | 公开仓库。把智能体任务当作可创建、暂停、恢复的声明式工作负载，在隔离运行环境中调度。 |
| 终端与 API | [Gemini CLI](../entities/google-gemini-cli.md) | 终端编码智能体 | 公开仓库。交互式终端智能体，在用户许可的工作区用模型和工具辅助编码；不同于直接调用模型的 API CLI。 |
| 终端与 API | [Gemini API CLI](../entities/google-gemini-api-cli.md) | Gemini API 命令行客户端 | 公开仓库。用可脚本化的命令调用 Gemini API 并输出文本、文件或交互标识，本身不是编码智能体宿主。 |
| 终端与 API | [Gemini API Cookbook](../entities/google-gemini-api-cookbook.md) | Gemini API 官方示例库 | 公开仓库。把快速入门、功能示例和端到端演示分层组织，供开发者选例，不是单一应用。 |
| 终端与 API | [Gemini API Skills](../entities/google-gemini-api-skills.md) | 供编码智能体调用 Gemini 的技能 | 公开仓库。让智能体按统一的技能包格式获取 Gemini API、SDK 和相关交互的任务说明。 |
| 调试与数据 | [Chrome DevTools MCP](../entities/chrome-devtools-mcp.md) | 供编码智能体调用的浏览器调试工具 | 公开仓库。在已授权页面检查 DOM、控制台、网络和性能，以可观察结果验证自己的网页修改。 |
| 调试与数据 | [MCP Toolbox for Databases](../entities/google-mcp-toolbox-for-databases.md) | 数据库工具的 MCP 服务层 | 公开仓库。将已配置的数据源、工具和工具集暴露给获授权客户端，区分连接权限与工具接口。 |
| 调试与数据 | [LangExtract](../entities/google-langextract.md) | 带原文定位的结构化抽取 | 公开仓库。用模型从文档抽取字段并关联原文片段，便于复核结果。 |

截图里剩余一项为包含漏洞复现工作流的安全工具；此专题不收录其运行入口或复现步骤。

## 工程实践

已有应用先从一种编码宿主加一种可观察的测试工具起步。机器人项目可用于文档站、标注后台或采集服务；硬件动作、生产数据写入和云部署分别设权限、验收与回滚。

## 局限与风险

这是基于官方资料的静态归类，并非联调或生产评测。云服务和模型的权限、成本与数据边界须逐项核验。

## 关联页面

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [仓库归档与来源说明](../../sources/repos/google-ai-development-toolchain-list.md)

## 推荐继续阅读

- [ADK 官方仓库](https://github.com/google/adk-python)
- [Chrome DevTools 官方文档](https://developer.chrome.com/docs/devtools/agents)
