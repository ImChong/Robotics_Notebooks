---
type: entity
repository_owner: google-labs-code
project_id: google-stitch-skills
title_en: "Stitch Design Skills"
code: https://github.com/google-labs-code/stitch-skills
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-stitch-skills.md]
sources: [../../sources/repos/google-stitch-skills.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "给兼容的编码智能体提供设计、前端转换和设计系统工作流，具体界面能力由 Stitch 服务与 MCP 提供。"
---

# Stitch Design Skills：Stitch 的设计与前端技能

## 一句话定义

给兼容的编码智能体提供设计、前端转换和设计系统工作流，具体界面能力由 Stitch 服务与 MCP 提供。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“设计与开发”环节解决的具体交接是：需求与设计约束进入宿主加载对应 Stitch 技能，最终交付返回设计与供前端复核的产物。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/google-labs-code/stitch-skills/blob/10b1e077b1f59054af29a3bce87988741f4784e3/README.md)中的 Quick Start、Available Plugins 给出使用入口。已核实归属为 `google-labs-code`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["需求与设计约束"] --> B["宿主加载对应 Stitch 技能"]
  B --> C["经 Stitch MCP 获取或修改设计"]
  C --> D["返回设计与供前端复核的产物"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/google-labs-code/stitch-skills/blob/10b1e077b1f59054af29a3bce87988741f4784e3/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 需求与设计约束
  E->>T: 宿主加载对应 Stitch 技能
  T->>T: 经 Stitch MCP 获取或修改设计
  T-->>O: 返回设计与供前端复核的产物
```

## 工程实践

先选 design 或 build 插件，核对导出与实际组件是否匹配；生成页面仍需本地跑构建与无障碍检查。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/google-stitch-skills.md)

## 推荐继续阅读

- [官方 README](https://github.com/google-labs-code/stitch-skills/blob/10b1e077b1f59054af29a3bce87988741f4784e3/README.md)
