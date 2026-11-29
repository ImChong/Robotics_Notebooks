---
type: entity
tags: [llm-agents, agent-infrastructure, local-inference, tooling, independent-maintainer]
status: complete
updated: 2026-11-29
project_id: praisonai
project: https://praison.ai/docs/introduction/
code: https://github.com/MervinPraison/PraisonAI
summary: "PraisonAI 是可使用本地模型的 Python 智能体框架；离线部署需要同时核对推理、检索、工具和遥测的网络边界。"
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/robot-agent-harness.md
  - ../concepts/retrieval-augmented-generation.md
  - ./langgraph.md
sources:
  - ../../sources/repos/praisonai.md
  - ../../sources/sites/praisonai.md
original:
  - ../../sources/repos/praisonai.md
  - ../../sources/sites/praisonai.md
---

# PraisonAI · 可本地离线运行的 Python 智能体框架

## 一句话定义

PraisonAI 用统一的 `Agent` 接口连接模型和工具；可将推理交给本机 Ollama，也能使用显式配置的云端模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 可通过本地服务器或云端服务提供文本推理 |
| RAG | Retrieval-Augmented Generation | 从资料库检索证据后再生成答案 |
| MCP | Model Context Protocol | 用于连接工具与资源；服务器可以本地也可以远程 |
| SDK | Software Development Kit | `praisonaiagents` 提供核心 Python 编程接口 |

## 为什么重要

机器人调试往往涉及不能发出内网的日志。把测试报告汇总和本地资料检索放在非实时主机，可在不引入云端推理依赖的条件下验证这些流程；这与机器人控制器部署是两个问题。

## 核心原理

轻量 Python 包 `praisonaiagents` 提供 Agent、工具、工作流和可选的记忆等接口；`praisonai` 是包含 CLI 与集成的上层入口。公开仓库由 Mervin Praison 个人账号发布，使用 MIT 许可证。项目 README 另列监管行业 Private AI 的 early-access 产品，不把其审核、切换与回滚描述视为核心 SDK 的默认行为或合规证明。

### 流程总览

```mermaid
flowchart LR
    INPUT["本地文本 / 用户指令"] --> CORE["Agent：构造上下文"]
    CORE --> ROUTE["配置选择模型后端"]
    ROUTE -->|本机配置| LOCAL["Ollama 本地模型"]
    ROUTE -->|显式云端配置| CLOUD["远端模型服务"]
    LOCAL --> CORE
    CLOUD --> CORE
    CORE -->|可选调用| TOOL["已配置的本地或远程工具"]
    TOOL -->|结果回填| CORE
    CORE --> OUTPUT["返回文本或结构化结果"]
```

## 源码运行时序图

对应核心包 Python 的同步、非流式示例，关闭额外的规划和自主模式；图中未启用工具与记忆。

```mermaid
sequenceDiagram
    participant U as Python 调用方
    participant A as Agent / ExecutionMixin
    participant C as ChatMixin
    participant L as LLM / LiteLLM
    participant O as 本机 Ollama
    U->>A: Agent(model="ollama/llama3.2")
    U->>A: start(prompt, stream=False)
    A->>C: chat(prompt, stream=False)
    C->>L: _custom_llm_get_response 路径
    Note over L: OllamaAdapter 管理供应商差异
    L->>O: LiteLLM 调用已配置的模型端点
    O-->>L: 模型响应
    L-->>C: 返回文本
    C-->>A: 返回本轮响应
    A-->>U: 返回结果
```

## 工程实践

1. 先在联网环境准备 Python wheels、`praisonaiagents[llm]` 依赖和 Ollama 模型权重。运行时显式选 `model="ollama/llama3.2"`，确认请求走本机，避免用隐式默认值；局域网自托管则另核对 `base_url` 与访问控制。
2. 按官方离线指南设置 `PRAISONAI_TELEMETRY_DISABLED=true`，同时设置 `LITELLM_LOCAL_MODEL_COST_MAP=True`，跳过 LiteLLM 在线价格表检查。前者控制框架遥测，不能约束其余依赖或工具的网络行为。
3. 先用脱敏、只读任务做小规模验证，例如汇总一份控制周期超期记录。用 `ScriptedModel` 检查流程和返回约束，再用真实 Ollama 模型在禁止外部出站、只允许本机后端的环境验证。分别记录模型版本、时延和任务正确性。
4. 如要启用检索，单独固定本地嵌入模型与索引后端。调用 MCP 或外部 API 时按工具的实际权限判断，不能把文本推理的离线属性传递给整条链路。

## 与其他工作对比

- [LangGraph](./langgraph.md) 将状态和转移显式建模，适合希望自行定义长流程状态与恢复点的团队。PraisonAI 的核心 Agent 更适合作为从单代理与本地推理开始的对照方案。两者都需另行验证推理后端和外部工具的网络边界。

## 局限与风险

- README 中的本机示例不等于默认安装覆盖所有离线功能。云模型、远程 MCP、聊天平台和在线工具都可能引入网络依赖；调度与依赖也要在真实部署版本核对。
- 此工具用于日志和任务级工作，不能用于要求确定性响应的电机控制内环。框架的开源许可证与模型授权、审计政策或生产准入互不替代。

## 关联页面

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：校验工具参数、确认权限并记录副作用。
- [机器人智能体 Harness](../methods/robot-agent-harness.md)：把任务级 Agent 放在可验证的执行边界内。
- [检索增强生成](../concepts/retrieval-augmented-generation.md)：分别验证推理和检索链路。

## 参考来源

- [PraisonAI 官方仓库（固定版本）](../../sources/repos/praisonai.md)
- [PraisonAI 官方离线运行和隐私文档](../../sources/sites/praisonai.md)

## 推荐继续阅读

- [Run Fully Offline](https://praison.ai/docs/guides/run-fully-offline/)
- [Offline Testing](https://praison.ai/docs/features/offline-testing/)
