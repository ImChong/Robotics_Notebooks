---
type: entity
repository_owner: google
project_id: google-product-agent-skills
title_en: "Google Agent Skills"
code: https://github.com/google/skills
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-product-agent-skills.md]
sources: [../../sources/repos/google-product-agent-skills.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "为 Google 产品提供按任务加载的 Agent Skills，不是云 SDK 或统一运行时。"
---

# Google Agent Skills：Google 产品工作流技能

## 一句话定义

为 Google 产品提供按任务加载的 Agent Skills，不是云 SDK 或统一运行时。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“设计与开发”环节解决的具体交接是：开发问题进入宿主按任务选择技能，最终交付给出用法或调用适用服务。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/google/skills/blob/b1bd1fc39225d75993056b6e973509bb7d8327d6/README.md)中的 Installation、Available Skills 给出使用入口。已核实归属为 `google`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["开发问题"] --> B["宿主按任务选择技能"]
  B --> C["读取产品资料与条款"]
  C --> D["给出用法或调用适用服务"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/google/skills/blob/b1bd1fc39225d75993056b6e973509bb7d8327d6/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 开发问题
  E->>T: 宿主按任务选择技能
  T->>T: 读取产品资料与条款
  T-->>O: 给出用法或调用适用服务
```

## 工程实践

按需只装当前使用的技能；读取文档与为项目创建云资源不是同一种权限。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/google-product-agent-skills.md)

## 推荐继续阅读

- [官方 README](https://github.com/google/skills/blob/b1bd1fc39225d75993056b6e973509bb7d8327d6/README.md)
