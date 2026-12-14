---
type: entity
project_id: thesys-openui
project: https://www.openui.com/
code: https://github.com/thesysdev/openui
repository_owner: thesysdev
tags: [project, repo, tool, agent, interface]
status: complete
updated: 2026-12-14
summary: "用组件白名单和流式描述语言，把模型输出逐步渲染成可交互界面。"
sources:
  - ../../sources/repos/thesys-openui.md
original:
  - ../../sources/repos/thesys-openui.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/robot-agent-harness.md
  - ../concepts/model-context-protocol.md
---

# OpenUI：模型生成的流式交互界面 | OpenUI: Streaming Generative UI

## 一句话定义

Thesys 的 OpenUI 让模型用受组件库约束的 OpenUI Lang 描述界面，客户端可以边收文本边渲染表格、图表和表单。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| UI | User Interface | 用户交互界面 |
| DSL | Domain-Specific Language | 针对界面描述设计的语言 |
| MCP | Model Context Protocol | 宿主可选的工具连接方式，并非渲染协议本身 |

## 为什么重要

模型可以决定展示哪些字段、选图表还是表格，但不必临时编写前端组件。以机器人评测工作台为例，可以按问题生成一张失败回放卡或一组成功率对照；执行任务仍由宿主控制，不由卡片决定。

## 核心机制与方法

`createLibrary` 注册组件及其 Zod 属性契约，同一套定义可导出模型提示词与解析所需的 JSON Schema。OpenUI Lang 是模型侧输出文本，JSON Schema 是宿主侧组件契约，二者不是同一层。

```mermaid
flowchart LR
  L["组件与属性契约"] --> P["生成模型提示词"]
  L --> S["导出解析用 Schema"]
  P --> M["模型输出 OpenUI Lang"]
  M --> R["增量解析"]
  S --> R
  R --> U["渲染已注册组件"]
```

## 源码运行时序图

基于固定提交的 React 路径静态核对。图中的宿主提供当前响应文本；不是让渲染器主动调用模型。

```mermaid
sequenceDiagram
  participant H as 宿主应用
  participant R as RendererRoot
  participant S as useOpenUIState
  participant P as StreamingParser
  participant U as 已注册 React 组件
  H->>R: 更新 response 和 isStreaming
  R->>S: 传入组件库与响应
  S->>P: set(program, !isStreaming)
  P-->>S: 返回当前解析树
  S-->>R: 返回求值树与上下文
  R->>U: 按 typeName 查找并渲染组件
```

## 评测与对比

官方 README 用 GPT-5 tokenizer 统计七个预制界面：OpenUI Lang 合计 4,800 tokens，Vercel JSON-Render 10,180，Thesys C1 JSON 9,948。约 67% 是其中一个表单案例的最大降幅，不是全样本均值；这些数字不包含模型生成成功率、首屏时间或端到端成本。本次未复跑。

## 工程实践

先用固定的评测结果做只读表格和图表，再接入表单。测试分段文本、非法属性和中断，分别记录首个可交互组件、完整渲染及错误恢复。展示工具结果与授权工具调用应分开：有写权限的动作在宿主做身份、参数与确认校验。

## 局限与风险

组件白名单约束的是可渲染结构，不等于身份授权或数据可信。React 的查询语句受流结束和响应就绪条件约束，不能把所有交互视为立即可用。本页只核对 React 实现，不声称验证其他渲染端行为一致。

## 结论

OpenUI 适合让同一个智能体按任务组织界面；组件定义、实时渲染和执行权限仍需分开设计。

## 关联页面

- [Agent 工具调用接口](../methods/agent-tool-use-interface.md)：工具执行与结果协议。
- [机器人智能体 Harness](../methods/robot-agent-harness.md)：编排、反馈与执行边界。
- [MCP](../concepts/model-context-protocol.md)：可选工具连接层。

## 参考来源

- [固定源码与核对范围](../../sources/repos/thesys-openui.md)
- [官方文档](https://www.openui.com/docs/openui-lang/renderer) · [项目仓库](https://github.com/thesysdev/openui)

## 推荐继续阅读

- [官方 Playground](https://www.openui.com/playground)
