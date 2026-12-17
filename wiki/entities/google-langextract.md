---
type: entity
repository_owner: google
project_id: google-langextract
title_en: "LangExtract"
code: https://github.com/google/langextract
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-langextract.md]
sources: [../../sources/repos/google-langextract.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "用模型从文档抽取字段并关联原文片段，便于复核结果。"
---

# LangExtract：带原文定位的结构化抽取

## 一句话定义

用模型从文档抽取字段并关联原文片段，便于复核结果。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“调试与数据”环节解决的具体交接是：文档、抽取任务和示例进入分段送给已配置的模型，最终交付输出结构化数据和可审阅结果。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/google/langextract/blob/0c2cd083f42a4ea5a38fdf6b135eca5e405cc271/README.md)中的 Introduction、Quick Start 给出使用入口。已核实归属为 `google`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["文档、抽取任务和示例"] --> B["分段送给已配置的模型"]
  B --> C["整理抽取并定位源文"]
  C --> D["输出结构化数据和可审阅结果"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/google/langextract/blob/0c2cd083f42a4ea5a38fdf6b135eca5e405cc271/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 文档、抽取任务和示例
  E->>T: 分段送给已配置的模型
  T->>T: 整理抽取并定位源文
  T-->>O: 输出结构化数据和可审阅结果
```

## 工程实践

先用脱敏样本文档标注误抽、漏抽与找错证据的情况；源片段可定位不等同于字段事实正确。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/google-langextract.md)

## 推荐继续阅读

- [官方 README](https://github.com/google/langextract/blob/0c2cd083f42a4ea5a38fdf6b135eca5e405cc271/README.md)
