---
type: entity
repository_owner: google
project_id: google-adk-recipes
title_en: "ADK Recipes"
code: https://github.com/google/adk-recipes
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-adk-recipes.md]
sources: [../../sources/repos/google-adk-recipes.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "收集可独立试跑的 ADK recipe、架构参考和插件，不是另一套 SDK。"
---

# ADK Recipes：ADK 示例与参考实现

## 一句话定义

收集可独立试跑的 ADK recipe、架构参考和插件，不是另一套 SDK。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“编排与部署”环节解决的具体交接是：选定的任务进入按对应目录选 recipe，最终交付检查该示例结果。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/google/adk-recipes/blob/c96d722070521c4cf66d0f3965d6b2e8fc56acde/README.md)中的 Try a recipe、Prerequisites 给出使用入口。已核实归属为 `google`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["选定的任务"] --> B["按对应目录选 recipe"]
  B --> C["在其依赖下运行 ADK 示例"]
  C --> D["检查该示例结果"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/google/adk-recipes/blob/c96d722070521c4cf66d0f3965d6b2e8fc56acde/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 选定的任务
  E->>T: 按对应目录选 recipe
  T->>T: 在其依赖下运行 ADK 示例
  T-->>O: 检查该示例结果
```

## 工程实践

只配置所选示例的依赖、模型和凭据；不同 recipe 不能假定有同样部署要求。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/google-adk-recipes.md)

## 推荐继续阅读

- [官方 README](https://github.com/google/adk-recipes/blob/c96d722070521c4cf66d0f3965d6b2e8fc56acde/README.md)
