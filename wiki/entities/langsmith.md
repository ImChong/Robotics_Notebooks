---
type: entity
tags: [entity, llm-agents, observability, evals, langsmith, commercial-saas]
status: complete
updated: 2026-11-30
summary: "LangSmith 是 LangChain 公司的 agent 评测、tracing、调试与部署平台（smith.langchain.com）；OSS 框架可独立运行，生产可观测常选用此商业层。"
related:
  - ./langchain.md
  - ./langgraph.md
  - ./deep-agents.md
  - ./langchain-ai.md
  - ../concepts/ai-auto-research.md
original: ../../sources/sites/langsmith.md
sources:
  - ../../sources/sites/langsmith.md
  - ../../sources/sites/langchain-com-ecosystem.md
---

# LangSmith · 智能体观测、评测与工程平台

**LangSmith**（[langchain.com/langsmith](https://www.langchain.com/langsmith)，控制台 [smith.langchain.com](https://smith.langchain.com/)）是 LangChain 生态的 **商业** 平台：**evals、tracing、调试可视化**，以及文档中的 **agent deployment** 路径。LangChain / LangGraph / Deep Agents **不依赖** LangSmith 即可开发，但官方文档将 **复杂 agent 排障与上线** 强关联到此产品。

## 一句话定义

**不限定智能体框架的观测、评测与工程平台；它不等同于开源 LangGraph 运行时。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LangSmith | LangSmith | 本页商业平台 |
| OSS | Open Source Software | LC/LG/Deep Agents 仍 MIT 开源 |
| Eval | Evaluation | 数据集与指标驱动的 agent 评测 |
| Trace | Distributed Trace | 节点级执行路径与状态变迁 |

## 为什么重要

- **与 LangGraph 成对出现：** LangGraph README 将 **debugging / deployment** 指向 LangSmith；读 LangGraph 工程实践时必须分清 **开源图运行时** vs **付费观测/托管**。
- **机器人/agent 运维：** 长时 tool-calling、RAG 链路需要 **latency、失败步骤、检索 hit** 的可视化；LangSmith 是官方一体化选项，亦可自建 OTel。
- **研究/Auto-Research 侧：** 与 [AI Auto-Research](../concepts/ai-auto-research.md) 中的 **评测与可复现** 需求同轴，但是 **产品化 SaaS** 而非论文基准。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["Agent 执行"]
    N1["Tracing 轨迹"]
    N2["数据集与评分器"]
    N3["Evals 回归对比"]
    N4["调试与修订"]
    N5["Deployment"]
    N0 --> N1
    N1 --> N3
    N2 --> N3
    N3 --> N4
    N4 --> N0
    N4 --> N5
```

## 核心结构

| 模块（文档归纳） | 作用 |
|------------------|------|
| Tracing / Debugging | 执行路径、state 变迁、runtime metrics |
| Evals | 数据集、评分器、回归对比 |
| Deployment | 长时 stateful agent 托管（商业） |
| 文档 | [docs.langchain.com/langsmith](https://docs.langchain.com/langsmith/home) |

## Agent Lake 组件

| 组件 | 用来回答什么问题 |
|---|---|
| [Agent Lake](./agent-lake.md) 与 [SmithDB](./smithdb.md) | 轨迹怎么存、怎样与可观测结果对应？ |
| [AI Search](./langsmith-ai-search.md) | 哪些具体会话发生了这个行为？ |
| [Insights](./langsmith-insights.md) | 这样的行为是否在抽样流量中变多？ |
| [Engine](./langsmith-engine.md) | 哪些重复失败值得处理，如何验证候选修复？ |
| [SmithTune](./smithtune.md) | 改完流程后仍反复出错时，能否用合规的优质轨迹微调？ |
| [Jev / 网关决策模型](./typesafe-jev.md) | 能否用有可校准阈值的分类结果筛选轨迹？ |

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

| 场景 | 做法 |
|------|------|
| **本地开发** | 可选关闭或限流 trace；API key 写入环境变量（以文档为准） |
| **生产** | 评估数据驻留、合规与计费；与自建 observability 对比选型 |
| **不用 LangSmith** | LangChain 仍可用；需自备 log/trace/eval 管线 |
| **源码运行时序图** | **不适用**（托管控制台与 SaaS 后端非 OSS 可运行入口） |

## 局限与风险

- **商业锁定风险：** trace/eval/deployment 深度用 LangSmith 后，迁移成本高于纯 OSS 栈。
- **训练边界：** SmithTune 可编排第三方 SFT；LangSmith 不等于本地训练器或机器人仿真平台。

## 关联页面

- [LangChain](./langchain.md)
- [LangGraph](./langgraph.md)
- [Deep Agents](./deep-agents.md)
- [langchain-ai](./langchain-ai.md)
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：对应平台核心的数据集管理、评分器配置与回归对比评测工作流。
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：对应其分布式 tracing 所记录的智能体节点执行路径、状态变迁与反馈调试闭环。

## 参考来源

- [`sources/sites/langsmith.md`](../../sources/sites/langsmith.md)
- [`sources/sites/langchain-com-ecosystem.md`](../../sources/sites/langchain-com-ecosystem.md)

## 推荐继续阅读

- [LangSmith 文档](https://docs.langchain.com/langsmith/home)
- [产品页](https://www.langchain.com/langsmith)
