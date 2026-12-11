---
type: entity
tags: [research-lab, scientific-discovery, phai-labs]
institutions: [phai-labs]
status: complete
updated: 2026-10-12
related:
  - ./paper-jepa-anything.md
  - ./paper-rsi-anything.md
original:
  - ../../sources/sites/phai-labs.md
sources:
  - ../../sources/sites/phai-labs.md
summary: "PhAI Labs 以模型与数据基础设施支持真实科学发现，公开多个彼此独立的科学 AI 研究项目；其 DFM 是范式/能力定义，不是单一模型或已集成平台。"
---

# PhAI Labs（科学 AI 研究机构）

## 一句话定义

PhAI Labs 是以模型和数据基础设施推动科学发现为公开定位的研究机构，发布 JEPA-Anything、RSI-Anything、ScienceBuddy、ScienceIDE 等研究项目。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PhAI | PhAI Labs | 机构名称；官网使用品牌写法 |
| DFM | Digital Foundation Model | 官网提出的科学基础模型研究范式/能力定义 |
| JEPA | Joint Embedding Predictive Architecture | JEPA-Anything 所研究的预测式架构家族 |
| RSI | Recursive Self-Improvement | RSI-Anything 研究的迭代改进框架 |

## 研究项目关系

官网将 **DFM** 描述为研究范式或能力定义，而不是一个单独模型或工程框架。JEPA-Anything、ScienceBuddy 和 ScienceIDE 是独立模块与实现，没有必须相互调用或依赖的关系；未来组合是可能方向，不代表当前已集成。

本次收录的两个项目共享 PhAI Labs 机构背景，但身份与目标不同：

- [JEPA-Anything](./paper-jepa-anything.md) 提出跨世界潜在预测的 OPF 结构。
- [RSI-Anything](./paper-rsi-anything.md) 将预测模型用于候选筛选、学习和受控迭代改进，并把 JEPA-Anything 作为模型基础。

## 为什么重要

- PhAI Labs 以模型与数据基础设施支持真实科学发现，公开多个彼此独立的科学 AI 研究项目；其 DFM 是范式/能力定义，不是单一模型或已集成平台。

## 核心原理与机制：机制与架构图

```mermaid
flowchart TD
    P["PhAI Labs (DFM 科学基础模型范式)"] --> J["JEPA-Anything (跨世界潜在预测 OPF)"]
    P --> R["RSI-Anything (候选筛选与受控迭代改进)"]
    P --> B["ScienceBuddy (独立研究项目)"]
    P --> I["ScienceIDE (独立研究项目)"]
    J -.->|"作为模型基础"| R
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：已核对官方展示页面，未公开发布可执行控制代码、SDK 或开源仓库入口。

## 局限与风险

- 官网项目叙述和论文的任务级实验应分开读；机构愿景不能替代系统能力评估。
- DFM 不是已公开的单体软件产品，所列研究模块也不应被描述为已统一集成。
- 页面及项目状态可能随研究发布变化，具体代码、权重和数据开放程度以各项目页及仓库为准。

## 关联页面

- [JEPA-Anything](./paper-jepa-anything.md)
- [RSI-Anything](./paper-rsi-anything.md)
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：机构项目 RSI-Anything 围绕预测模型与候选筛选研究受控的迭代自改进规划反馈循环。
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：机构提出 DFM 范式与多项独立研究项目，实际系统能力仍需通过明确任务协议和基准评测加以检验。

## 参考来源

- [PhAI Labs 官网归档](../../sources/sites/phai-labs.md)
- [PhAI Labs 官网](https://phai-labs.com/)

## 推荐继续阅读

- [JEPA-Anything 官方项目页](https://phai-labs.com/news/jepa-anything/)
- [RSI-Anything 官方项目页](https://phai-labs.com/news/rsi-anything/)
