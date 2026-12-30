---
type: entity
project_id: reharness-continual-learning
tags: [paper, agent-harness, continual-learning, memory, reflection]
status: complete
updated: 2026-12-30
arxiv: "2610.12668"
summary: "ReHarness 用本轮执行结果回头修订本轮检索到的旧反思，再将新反思写入下一轮状态；更新的是文本记忆，不是模型参数。"
original: ../../sources/papers/reharness_arxiv_2610_12668.md
sources:
  - ../../sources/papers/reharness_arxiv_2610_12668.md
related:
  - ./paper-genericagent.md
  - ../methods/agent-planning-feedback.md
  - ../methods/robot-agent-harness.md
  - ./paper-memskill.md
---

# ReHarness：用执行反馈反向修订智能体记忆 | Recurrent Harness for Agentic Continual Learning

## 一句话定义

ReHarness 让智能体每轮先检索经验作出决定，再用本轮结果修订曾经被取用的旧经验，并写入新的反思，供后续实例使用，不重新作答本轮。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| LLM | Large Language Model | 决策、修订和写入使用的语言模型 |
| ACE | Agentic Context Engineering | 全局经验手册基线 |
| GEPA | Genetic-Pareto | 论文将提示优化基线改为在线版本作比较 |

## 为什么重要

只追加经验时，一条过度概括的旧规则可能一直被相似查询取回，即使随后已经观察到反例。把条件补回旧条目，比在别处加一条相反规则更直接，前提是能追溯到原来的证据。

## 核心机制与流程

```mermaid
flowchart LR
    H["既有文本反思库"] --> R["按当前查询检索前五条"]
    R --> D["决策者执行并获得环境反馈"]
    D --> E["将反馈作为修订线索"]
    S["被检索反思及其原始轨迹"] --> E
    E --> P["只在原轨迹支持下修订旧条目"]
    P --> W["用修订示例写入本轮新反思"]
    W --> N["下一实例读取新状态"]
    N --> R
```

原记录、当前执行和后续修订分开。新轨迹只能提示上一条经验的适用条件有问题；改写旧经验时不能把本轮答案伪装成旧轨迹事实。未检索的旧条目不动；学生模型权重也不动。各任务流开头重置外部记忆，评测实例在单次 rollout 中只向前流过一次。

## 工程实践

可先在一条良性的顺序任务流上对照只追加、读原始轨迹、读写修订三条路线。留住每条记忆的出处、改写前后文本，记录使用后的失败、来源支持率、修订模型调用量与存储成本。本次没有运行模型或 benchmark；官方作者页的代码入口为空，流程图按论文机制，不是已运行的源码图。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

三个基准（CL-Bench、MemoryBench、MemoryArena）与三种模型骨干的九种组合中，有八种第一或并列第一。表 1 平均归一化增益 **0.240**，对照 Top-K Raw **0.168**，Full Raw **0.164**。指标将相对无状态模型的提升按该任务剩余可提升空间归一化，不是准确率或机器人任务成功率。

表 2 的自动评审判定，修订后 95% 以上的陈述仍由来源轨迹支持；当前轨迹信息泄漏为 0.8%–2.1%，无支持证据为 0.5%–2.6%，不能解读成零污染。作者另做了同实例重放来解释修订，但该分析使用了当前结果、违反严格在线协议，与主结果分开。

## 与其他工作对比

Top-K Raw 和 Full Raw 直接读轨迹，是比多数结构化记忆基线更强的对照；ReHarness 不只是多存轨迹，而是在被用到时修订。与 [MemSkill](paper-memskill.md) 学习如何处理记忆的技能不同，这篇的核心是把完成后的环境反馈归因到已经检索的具体反思，再用原始出处限制改写。

## 结论

记忆的价值取决于是否适合下一次使用。ReHarness 的直接贡献是在不更新模型参数的前提下，把后来的反馈用来收紧旧经验的适用条件，并要求修订保留证据来源。

## 局限与风险

当环境奖励噪声大或不稳定，回写可能强化偶然结果。论文仍保存原轨迹，省提示词不等于省存储；模型判定的溯源可靠性也需人工抽样。没有在人形机器人或安全关键闭环上验证，不能用文本评测替代真机测试。

## 关联页面

- [GenericAgent](./paper-genericagent.md) — 按需分层记忆和已验证 SOP/代码复用，与 ReHarness 的旧反思修订互补。

- [Agent 计划与反馈](../methods/agent-planning-feedback.md) · [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [MemSkill](paper-memskill.md)

## 参考来源

- [原文与附录核对归档](../../sources/papers/reharness_arxiv_2610_12668.md)

## 推荐继续阅读

- [ReHarness 论文全文](https://arxiv.org/html/2610.12668v1) · [MemSkill](paper-memskill.md)
