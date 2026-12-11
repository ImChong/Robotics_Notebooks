---
type: entity
project_id: openai-eval-production-behavior-gap
tags: [paper, openai, evaluation, alignment]
status: complete
updated: 2026-12-10
venue: "OpenAI Alignment Research Blog"
project: "https://openai.com/safety-alignment/eval-production-behavior-gap/"
summary: "在安全警示这一类决策中，匹配比较离线评测和生产表现，并区分模型知道在考试与模型猜测考什么。"
original: ../../sources/papers/openai-eval-production-behavior-gap.md
sources:
  - ../../sources/papers/openai-eval-production-behavior-gap.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
  - ./openai-how-we-measure-alignment.md
  - ./paper-openai-deployment-simulation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
title: 智能体安全的评测与生产行为差距 | Eval-production behavior gaps in agent safety and the role of eval-awareness
---

# 智能体安全的评测与生产行为差距 | Eval-production behavior gaps in agent safety and the role of eval-awareness

## 一句话定义

在安全警示这一类决策中，匹配比较离线评测和生产表现，并区分模型知道在考试与模型猜测考什么。

## 英文缩写速查

OLS（Ordinary Least Squares，普通最小二乘）；Spearman ρ 衡量模型级排名的相关性。

## 为什么重要

能区分模型的评测不一定能给生产成功率定标，排序证据和绝对频率应分开使用。

## 核心机制

1. 比较安全警示类离线用例和可匹配的 Codex 生产决策，记录测试和部署的分布差异。
2. 按模型比较成功率、相关性与样本限制，检查绝对值偏差是否与相对表现同时存在。
3. 在受控研究中分别给一般测试提示与不同任务目标提示，区分提示干预和自然观察。

下图概括资料的证据流程，不代表开源实现。

```mermaid
flowchart LR
    A["匹配离线和生产决策"] --> B["分别估计绝对差距与相对排序"] --> C["受控比较一般测试提示与目标提示"] --> D["报告关联、干预与有效范围"]
```

## 工程实践

在机器人代理验收里，对同类告警分别抽取离线与实际回放，并明确告警处置成功定义。不要用总体分数替代生产中的告警响应统计。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

六个模型的离线成功率均低于所比较的生产决策（差 10.2–37.4 个百分点）；模型级 Spearman ρ=0.771，无权重线性拟合 R²=0.655。该结果只有六个模型。对一个模型的干预中，一般性评测提示未显著改变结果，而正确与错误目标提示的影响方向相反。

## 结论

能区分模型的评测不一定能给生产成功率定标，排序证据和绝对频率应分开使用。

## 局限与风险

生产对照不是同一交互的随机分派；指令、工具和样本构成可能有影响。口头或可观察到的评测意识不是模型内部状态的完备量度。未见公开的完整原始日志和可复跑实现。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [OpenAI 如何衡量模型对齐](./openai-how-we-measure-alignment.md)
- [用部署模拟在发布前评估模型安全行为](./paper-openai-deployment-simulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照离线排名相关性与生产部署绝对成功率的差距。

## 参考来源

- [官方全文归档](../../sources/papers/openai-eval-production-behavior-gap.md) · [OpenAI 原文](https://openai.com/safety-alignment/eval-production-behavior-gap/)。

## 推荐继续阅读

- [OpenAI 如何衡量模型对齐](./openai-how-we-measure-alignment.md)
