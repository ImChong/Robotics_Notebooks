---
type: entity
project_id: katelyn-lesse-agent-engineering-challenges
status: complete
updated: 2026-12-24
tags: [blog, multi-agent, software-engineering, security, agent-harness]
project: https://www.katelynlesse.com/blog/new-problems-for-engineers-to-solve
summary: "Katelyn Lesse 提出持续多 Agent 系统带来的四项工程挑战：突发有状态计算、可追溯身份授权、隔离与信任边界、跨 Agent 监控及可撤销中止。"
original:
  - ../../sources/blogs/katelyn-lesse-new-problems-for-engineers-to-solve.md
sources:
  - ../../sources/blogs/katelyn-lesse-new-problems-for-engineers-to-solve.md
related:
  - ../concepts/software-security-basics.md
  - ../concepts/agentic-software-factory-harness.md
  - ../concepts/coding-agent-orchestration-and-cognitive-oversight.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/robot-agent-harness.md
---

# 多 Agent 系统的新工程问题：Katelyn Lesse 的四个基础设施判断

[作者原文](https://www.katelynlesse.com/blog/new-problems-for-engineers-to-solve) · [X 原帖](https://x.com/katelyn_lesse/status/2114542280535318557) · [作者安全架构文章](https://www.katelynlesse.com/blog/secure-agents-architecture-and-sandboxing)

## 一句话定义

长期运行的多智能体不仅需要更强推理模型，还需要状态可恢复、操作有授权、执行受隔离、全过程可观察和外部能停止的工程系统。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| OBO | On-Behalf-Of | 代表用户以有限权限执行动作 |
| AuthN | Authentication | 识别发起调用的主体 |
| AuthZ | Authorization | 判断该主体当前可执行范围 |
| OTel | OpenTelemetry | 跨服务和 Agent 的遥测与追踪标准 |
| MCP | Model Context Protocol | Agent 工具与资源接口 |
| SLO | Service Level Objective | 可量化的服务目标 |

## 为什么重要

一次对话完成不等于无人监督的持续工作能安全运行。对机器人而言，模型可生成动作程序只是第一步：任务暂停后要能恢复；运行中不能扩大用户授权；错误记忆不能被继承为控制指令；停止必须由独立执行层验证。作者个人主页自述其为 Anthropic 平台工程负责人，但 2026-10-25 原文属于个人技术观点，并非正式产品说明、性能测评或机器人研究论文。

## 核心机制：四个基础设施问题

| 作者提出的问题 | 对持续智能体的具体影响 | 机器人 SDK 中的对应检查（工程推论） |
|---|---|---|
| 有状态、突发计算 | Agent 中间经常等模型、工具、人或其他 Agent，活跃周期不规律；需要在恢复延迟与资源成本之间权衡 | 把任务 ID、状态快照、版本和能力回执与进程分开；故障后恢复任务不能重复发送动作 |
| 身份、授权与同意 | 人代办与 Agent 自身权限需区分，可追溯调用者与授权条件；多主体不能默认互信 | 请求携带身份、目标、范围、期限、所依据的批准和唯一调用 ID，执行端独立判断 |
| 隔离与信任 | 非可信执行和内容通过多 Agent 与记忆传播，单点污染可扩散 | 训练/调试环境和部署控制面分离，限制可访问资源；来自网页或其他 Agent 的内容不是追加权限 |
| 监控与中止 | 正常持久重试和异常持续尝试并不总易区分；监控需具备可归因记录和停止权限 | 保存工具调用、审批、控制回执及任务状态；外部急停/撤销不能依赖当前 Agent 同意，且须反馈停止是否完成 |

### 基于关联安全文章的可信边界

9 月 13 日文章进一步解释：将模型调用的编排循环、持久状态和密钥保存于可信服务，隔离生成程序的执行环境；分别经受管网络代理或 MCP 代理按授权将凭据注入具体请求。沙箱异构隔离的选择依风险等级和性能需求，不能把任意一种隔离技术当成完整安全证明。日志与停止能力在隔离环境外部，执行环境生命周期和资源有界。

## 流程总览

```mermaid
flowchart TD
  U["用户目标和授权"] --> T["可信编排层 状态与身份"]
  O["外部监控 不可由被监控主体修改"] -->|"异常时撤销授权"| T
  T --> G{"动作权限与状态校验"}
  V["可信凭据保管"] --> P["受控代理"]
  G -->|"限定调用"| S["临时隔离执行环境"]
  S -->|"允许的外发请求"| P
  P --> E["获准的外部工具与服务"]
  S -->|"执行状态与记录"| O
  E -->|"调用回执"| T
  G -->|"违规或终止"| H["停止任务并校验停止结果"]
  O -->|"独立停止"| H
```

图为根据作者两篇文章整理的责任边界，机器人执行停止还需底层控制与硬件层的独立保护；不能仅撤销云端凭据即认为电机已停。

## 工程实践

以下是对平台 SDK 的验收转译，不是作者报告的实验结果：

- **恢复与幂等**：同一调用断线重试不能重复造成物理效果；检验进程重新调度后的状态、授权期限、命令去重与终态回执。
- **最小授权**：分开 agent、操作员、目标设备和调用权限。日志保留决策依据，不保留原始密钥。
- **隔离**：对模拟或离线开发环境、真机执行和业务数据分别声明访问边界；模型及代码的输入不能决定自己的权限。
- **监控和停止**：独立记录请求、调度、执行确认和终止原因；用模拟/mock 工具检验撤销和被中止任务不再发出新的调用，实际硬件保护另验。

## 源码运行时序图

不适用。原文讨论行业挑战和建议架构，未发布可运行的机器人 Harness 或通用多 Agent 运行代码；上图不是源码运行时序。

## 局限与风险

作者列举的工程难点仍然开放，尤其长期授权、Agent 间信任和异常判定；不能用短期证书或运行容器来证明整个系统安全。文章没有标准化吞吐、延迟、安全测试或对照实验，不据此得出任何厂商产品的实际安全性或量化性能。直接 X 页面未读取，文章正文采用作者自己的官网原文。

## 关联页面

- [软件安全基础](../concepts/software-security-basics.md)
- [Agent-first 软件工厂与 Harness Engineering](../concepts/agentic-software-factory-harness.md)
- [多 Agent 编码管理与认知把关](../concepts/coding-agent-orchestration-and-cognitive-oversight.md)
- [Agent Tool-use Interface](../methods/agent-tool-use-interface.md)
- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [RSI 纵深路线：治理](../../roadmap/depth-rsi.md)

## 参考来源

- [作者文章与关联安全原文全读记录](../../sources/blogs/katelyn-lesse-new-problems-for-engineers-to-solve.md)

## 推荐继续阅读

- [Katelyn Lesse — Secure agents: architecture and sandboxing](https://www.katelynlesse.com/blog/secure-agents-architecture-and-sandboxing)
