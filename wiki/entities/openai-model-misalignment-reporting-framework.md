---
type: entity
project_id: openai-model-misalignment-reporting-framework
title: "OpenAI 模型不对齐事件披露框架 | Our framework for reporting model misalignment"
project: https://openai.com/index/model-misalignment-reporting-framework/
tags: [blog, openai, evaluation, alignment]
status: complete
updated: 2026-12-06
summary: "把异常行为的发现、调查分流和公开报告分开，使读者能区分确认事实、解释和仍待调查的问题。"
original: ../../sources/blogs/openai-model-misalignment-reporting-framework.md
sources:
  - ../../sources/blogs/openai-model-misalignment-reporting-framework.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
  - ./openai-how-we-measure-alignment.md
  - ./paper-openai-deployment-simulation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# OpenAI 模型不对齐事件披露框架 | Our framework for reporting model misalignment

## 一句话定义

把异常行为的发现、调查分流和公开报告分开，使读者能区分确认事实、解释和仍待调查的问题。

## 英文缩写速查

SAG（Safety Advisory Group，安全咨询小组）；在披露流程中处理尚未解决的分歧。

## 为什么重要

发生过一次的事件值得调查，但不能把一组选例当作代表性事故统计。

## 核心机制

1. 优先记录新行为机制、已知问题的实质改变，以及挑战安全评估或缓解措施的案例；未造成伤害也可符合披露条件。
2. 按可披露、需进一步调查或复杂调查分流。涉及第三方时，以安全、隐私、合同及负责任披露义务为先，适当先通知受影响方。
3. 报告分别记录观察事实、严重性和影响、发生与发现时间、模型和场景、仍未回答的问题，以及已实施或计划的措施。

下图概括资料的证据流程，不代表开源实现。

```mermaid
flowchart LR
    A["发现并保留可核实证据"] --> B["调查范围和外部影响"] --> C["按调查复杂度分流与审查"] --> D["发布事实、局限及缓解状态"]
```

## 评测与证据

框架同时公布六个训练或评估中观察到的初始案例，明确这些是个案而不是频率统计，也不是全面事件目录。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

可用作机器人代理的内部事故记录参考：把原始日志、第三方信息和对外信息分开，版本化记录修复和重新验证状态。

## 局限与风险

这是发布方的披露做法，不是行业标准或合规认证；发布时可能尚未完成修复。本文仅归档披露流程和证据边界，不复列可复制的事件操作细节。

## 结论

发生过一次的事件值得调查，但不能把一组选例当作代表性事故统计。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [OpenAI 如何衡量模型对齐](./openai-how-we-measure-alignment.md)
- [用部署模拟在发布前评估模型安全行为](./paper-openai-deployment-simulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照个案异常披露与统计评测口径的边界。

## 参考来源

- [官方全文归档](../../sources/blogs/openai-model-misalignment-reporting-framework.md) · [OpenAI 原文](https://openai.com/index/model-misalignment-reporting-framework/)。

## 推荐继续阅读

- [OpenAI 如何衡量模型对齐](./openai-how-we-measure-alignment.md)
