---
type: entity
project_id: cmu-11768-assignment-1-harness
code: https://github.com/cmu-agents/assignment-1
tags: [course, cmu, ai-agent, agent-harness]
status: complete
updated: 2026-12-26
summary: "共享 ReAct 循环与工具接口、上下文压缩和棋类工具的三阶段教学作业，官方仓库保留学生实现空缺。"
original:
  - ../../sources/repos/cmu-11768-assignment-1.md
sources:
  - ../../sources/repos/cmu-11768-assignment-1.md
related:
  - ./cmu-11768-ai-agents.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-tool-use-interface.md
---

# CMU 11-768 Assignment 1 · 构建 Agent Harness

## 一句话定义

共享 ReAct 循环与工具接口、上下文压缩和棋类工具的三阶段教学作业，官方仓库保留学生实现空缺。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ReAct | Reasoning and Acting | 推理与工具执行交替 |
| CLI | Command Line Interface | 命令行入口 |
| FEN | Forsyth–Edwards Notation | 棋盘状态字符串 |
| API | Application Programming Interface | 外部工具调用约束 |

## 为什么重要

将 LLM 的输出从字符串提升为具备工具契约、执行预算、状态反馈和审计轨迹的控制循环。它适合借鉴机器人 S2 的任务调度，不替代 S0/S1 关节策略或物理安全环。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 卡内基梅隆大学（Carnegie Mellon University） |
| 作者 | Weiwei Sun、Saujas Vaduguru 与课程团队 |
| 公开仓库 | [assignment-1](https://github.com/cmu-agents/assignment-1) · [固定版本指导](https://github.com/cmu-agents/assignment-1/blob/67498d87e36f7b45a2a4ce82d65d1139fb6a51c0/ASSIGNMENT.md) |
| 入口 | `assignment-code-agent`、`assignment-play-chess`、`assignment-swebench-agent` |
| 实现状态 | Python 3.11+，有 Modal/swe-rex/OpenAI 客户端依赖；核心方法的学生 TODO 未实现，不是已完成的 Agent |

## 方法与流程总览

```mermaid
flowchart LR
  U["任务 + 可用工具"] --> P["构造 prompt 与技能目录"]
  P --> L["模型返回工具调用"]
  L --> A["解析并校验调用"]
  A --> T["沙箱工具执行"]
  T --> O["观测与调用 ID 回填"]
  O --> D{"终止或达到预算"}
  D -->|继续| C["按阈值保留或压缩上下文"]
  C --> P
  D -->|终止| F["独立验证和日志"]
```

- 第一部分：用完整工具调用/返回循环修复棋类软件，在新环境测试 patch；主动观察输入输出而不是只看最终文本。
- 第二部分：上下文压缩比较；保留系统/任务和完整最新工具回合，日志与活跃上下文分开。示例阈值约 6000 token，摘要与 observation 限制由配置控制。
- 第三部分：棋类 agent 使用可选合法动作、FEN 模拟、沙箱程序化工具；活体状态和反事实模拟分离。同两模型的四次 A/B 关注无效着法比例，不等于胜率。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant C as "assignment-code-agent / cli.py"
  participant A as "Agent + CodeAgent"
  participant M as "LLM API"
  participant S as "sandbox tool"
  participant F as "日志与验收"
  C->>A: 构造任务与工具上下文
  Note over A: build_prompt 与 run 等为学生实现契约
  loop 直到结束或预算上限
    A->>M: query_language_model
    M-->>A: 模型回复
    A->>A: process_response
    A->>S: execute_tool_calls
    S-->>A: 工具观测
    A->>A: maybe_compact_context
  end
  A-->>C: 结束运行
  C->>F: 保存产物与日志
```

以上图展示 CLI 和给定接口规定的完成后运行路径，**不是已经实现并实测的完整 ReAct 循环**。默认测试排除会启动 Modal 的标记项。

## 工程实践

先用离线虚构技能接口验证工具 ID、非法参数、超时和重试上限，再比较是否压缩上下文。不要将摘要当作原始传感器状态；机器人应从最新带时间戳的实际观测恢复，并由运行时验证是否允许继续。

## 局限与风险

未执行模型、远程沙箱或棋局；无明确 LICENSE，二次分发前核对授权。作业规定完整的实验交付与评分，但仓库不是学生完成版。

## 关联页面

- [CMU 11-768: AI Agents · 卡内基梅隆大学 AI 智能体](./cmu-11768-ai-agents.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [工具调用接口](../methods/agent-tool-use-interface.md)
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方原始资料核对](../../sources/repos/cmu-11768-assignment-1.md)

## 推荐继续阅读

- [CMU 官方课程](https://www.cmu-agents.com/)
- [固定版本作业](https://github.com/cmu-agents/assignment-1/tree/67498d87e36f7b45a2a4ce82d65d1139fb6a51c0)
