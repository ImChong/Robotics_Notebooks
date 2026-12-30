---
type: entity
project_id: genericagent
arxiv: "2604.17091"
title: "GenericAgent: A Token-Efficient Self-Evolving LLM Agent via Contextual Information Density Maximization (V1.0)"
tags: [paper, agent-harness, coding-agent, continual-learning, memory, reflection, fudan]
status: complete
updated: 2026-12-30
project: https://gaagent.ai/
code: https://github.com/lsdefine/GenericAgent
summary: "GenericAgent 以少量通用原子工具、按需分层记忆、可复用 SOP/脚本、历史截断与工作锚提高上下文信息密度；不更新底座权重，报告重复任务 token 降 89.6%，条件受限。"
original:
  - ../../sources/papers/genericagent-2604-17091.md
sources:
  - ../../sources/papers/genericagent-2604-17091.md
  - ../../sources/repos/genericagent.md
  - ../../sources/sites/genericagent.md
related:
  - ./paper-reharness.md
  - ./paper-memskill.md
  - ../methods/robot-agent-harness.md
  - ../methods/coding-agent-verification-loops.md
---

# GenericAgent｜上下文信息密度驱动的自进化 Agent

## 一句话定义

把多轮任务中的已验证经验从原始记录压缩为按需读取的索引、事实、SOP 与可执行脚本，目标是减少重复推理而非增加模型权重或不断扩大提示词。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GA | GenericAgent | 通用代理运行框架 |
| LLM | Large Language Model | 可替换的推理底座 |
| SOP | Standard Operating Procedure | 可复用的任务规程 |
| FIFO | First In First Out | 历史消息逐出策略 |
| TSR | Task Success Rate | 任务成功率 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Jiaqing Liang、Jinyi Han、Weijia Li、Xinyi Wang、Zhoujia Zhang、Zishang Jiang、Ying Liao、Tingyun Li、Ying Huang、Hao Shen、Hanyu Wu、Fang Guo、Keyi Wang、Zhonghua Hong、Zhiyu Lu、Lipeng Ma、Sihang Jiang、Yanghua Xiao |
| 机构 | 复旦大学、深圳 Aquaintelling Technology（A3 Lab 联合实验室） |
| 论文 | [arXiv:2604.17091v1](https://arxiv.org/abs/2604.17091v1)，2026-04-18 |
| 开放资料 | [GenericAgent](https://github.com/lsdefine/GenericAgent) MIT · [技术报告复现材料](https://github.com/JinyiHan99/GA-Technical-Report) · [官网](https://gaagent.ai/) |
| 范围 | 通用计算机任务与智能体工程，不是机器人低层实时控制器或基础模型训练框架 |

## 为什么重要

长程智能体既会积累冗余消息，也要跨任务保存经验。该方案把工具、执行与记忆的控制面压缩为少量接口；以可验证的外部代码作为重复任务的产物，和 [ReHarness](./paper-reharness.md) 的文本反思修订、[MemSkill](./paper-memskill.md) 的记忆技能学习形成对照。机器人研发可借鉴任务 SOP、数据校验及回归测试，并不意味着能将生成的任意控制程序直接上线。

## 核心机制

```mermaid
flowchart TD
  U["任务与约束"] --> C["当前上下文：L0 L1 工作锚"]
  M["L2 事实与 L3 SOP"] -->|"按需读取"| C
  C --> L["LLM 推理与工具调用"]
  L --> T["原子接口与受控执行"]
  T --> O["结果 证据 失败反馈"]
  O -->|"裁剪 压缩 逐出"| C
  O --> A["L4 会话记录"]
  A --> V["验证与选择性整理"]
  V --> M
  V --> I["精简 L1 索引"]
  I --> C
```

- **工具层：** 报告中的 9 类原子接口包含文件读写/patch、代码执行、网页读/操作、人工确认、工作检查点和长期记忆更新。任务专用能力由组合和脚本形成，不要求给每个任务注册一个新接口。源级工具数不等于所有前端运行时的可见工具数。
- **记忆层：** L0 元规则、L1 小型索引默认可见；L2 稳定事实、L3 规程按需读取；L4 归档可追溯。报告称只将实际执行验证的经验提升为长期记忆，实际仍需检查其证据、适用条件和权限；错误的已存规程也可能污染后续任务。
- **上下文层：** 论文 §2.3.4 使用约 3 字符/token 估算预算、工具输出首尾截取、旧标签压缩、FIFO 逐出至预算 60%，保留工作锚。字符估算不等于准确 token 计数，尤其中文。论文文字协议的工具定义省略不适用于必须逐次传完整 schema 的原生 API。
- **演化层：** 先探索并检验，再写 SOP，进一步压缩为可复用程序，失败则重新判断而非无限重试。权重不更新；全自动架构自更新及探索权重调整尚未验证为普适有效。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant A as GenericAgent.run
  participant R as agent_runner_loop
  participant C as NativeToolClient / Session
  participant H as GenericAgentHandler
  participant M as memory files
  A->>H: 创建 handler 与工作状态
  A->>R: system prompt 用户任务 tool schema
  loop 未退出且未超出回合预算
    R->>C: chat 与当前消息
    C-->>R: response tool_calls
    R->>H: BaseHandler.dispatch
    opt 用户或模型请求读写记忆
      H->>M: 按需读取或受约束更新
      M-->>H: 结果
    end
    H-->>R: StepOutcome
    R->>H: turn_end_callback 更新工作锚
    H-->>R: next_prompt
    R->>C: 下轮消息包含 tool_results
  end
  R-->>A: 完成 退出 或超预算
```

按固定 `dfea171` 的 `agentmain.py`、`agent_loop.py`、`ga.py` 与 `llmcore.py`：历史由 Session 保存，`turn_end_callback` 维护摘要，`do_start_long_term_update` 只是请求有价值经验整理（当前实现少于10轮拒绝），不是每次工具成功即自动写入。当前 `agent_loop.py` 134 行（含空行），论文核心循环92行是历史口径；当前 `_get_anchor_prompt` 采用30条窗口、奇数轮加入 history，标签压缩默认间隔7轮，与论文每轮 anchor/20条摘要、约5轮压缩不同。

## 实验与评测

| 条件 | 作者结果 | 对照与注意 |
|---|---|---|
| Lifelong AgentBench 同 Sonnet 4.6 | 100%，约241k 总 tokens | Claude Code 75% / 814k、OpenClaw 70% /1.45M；20 SQL 任务 |
| SOP-Bench 同 Sonnet 4.6 | 100%，2.08M | Claude Code 85% /1.25M，OpenClaw 100% /2.64M；Claude Code 效率比反而更高；MiniMax M2.7 下 GA90% vs OC95% |
| 五个长程任务（Table 4） | 100%，188,829 token、220.8s | CC 100% /537,413/320.8s；OC80% /633,101/183.1s。GA token 为 CC 35.1%，非普遍1/6 |
| 记忆压缩（Table 5） | 165 token、66.48% | 288 token 冗余记忆同66.48%，575 token全量52.44%，无记忆13.87%；仅特定基准消融 |
| 20 skills 后空问句 | 2,298 token | CC22,821、Codex23,932、OC43,321；空问句，不代表所有任务成本 |
| 九轮 GitHub 研究 | 222,203→23,010 tokens；32→5 LLM calls；450→98 s | 总计数含缓存；分别−89.6%、−84.4%、−78.2%；代码复用阶段出现明显下降，不是训练权重 |
| 8种网页任务每种3轮 | 61.0–92.4% token 节省 | 总降79.3%，重复环境非任意陌生环境 |
| BrowseComp-ZH / WebCanvas | 0.600 / 0.83335 | OC0.200 /0.72223；复算同名22项，GA/OC均值 tokens 471,369/1,313,401、184,513/706,595，平均运行时间 GA251.69/178.18s vs OC217.18/162.96s（并非 token 降必然提速） |

## 与其他 Agent 对比

- 同用 Sonnet 4.6 时，GenericAgent 在 Lifelong AgentBench 的 20 项 SQL 任务里完成率更高、总 token 更少。SOP-Bench 上，Claude Code 用 token 更少，GenericAgent 完成率更高。
- 在五个长程任务中，GenericAgent 比 OpenClaw 用 token 更少，耗时更长。比较两者时应分别记录完成率、token 和墙钟时间。

## 结论

**核心判断：** 把已核验的可复用工作流从提示词转成代码，是减少重复工具推理的一条工程路线，但不能以提示词短或成功示范代替独立测试。

1. 分开报告冷启动成本、反复使用成本、缓存输入及墙钟时延，不将 tokens 直接当美元费用或实时保证。
2. 在未见任务和新版本上设置固定评测，记录记忆误召回、错误更新、权限事件和失效回滚。
3. 复现实验仓提供部分任务、grader 和22项网页结果；没有全部五任务历史执行轨迹、22自定义网页任务，不能完整独立复现论文全部分数。
4. 机器人部署应隔离开发代理与运动控制回路、批准执行能力、固定安全约束和版本；不因代理能执行任意代码就允许访问执行器。

## 工程实践与局限

主仓 MIT；推荐 Python3.11/3.12（pyproject 标3.10–3.13），核心五项依赖，UI 与 bot 为可选。使用已授权模型服务仍需 API 与网络费用。当前桌面、移动端和新模式是版本发展，不是原报告评测全部涵盖。强大的本机权限及持久记忆会扩大数据泄露、错误修改和提示注入风险；未经审计不直接运行安装脚本或授权账户。独立进行了4项 mock loop 断言和22项已公开结果重算，未启动 Agent、访问账户、调用 LLM 或复跑完整基准。

## 关联页面

- [ReHarness](./paper-reharness.md)
- [MemSkill](./paper-memskill.md)
- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [RSI 纵深路线](../../roadmap/depth-rsi.md)
- [智能体机器人纵深](../../roadmap/depth-agentic-robotics.md)

## 推荐继续阅读

- [完整原始技术报告](https://arxiv.org/abs/2604.17091)
- [官方复现实验仓](https://github.com/JinyiHan99/GA-Technical-Report)

## 参考来源

- [论文](../../sources/papers/genericagent-2604-17091.md)
- [源码与独立记录复算](../../sources/repos/genericagent.md)
- [官方框架页](../../sources/sites/genericagent.md)
