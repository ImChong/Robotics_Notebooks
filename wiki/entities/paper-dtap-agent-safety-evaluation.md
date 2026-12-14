---
type: entity
project_id: dtap-agent-safety-evaluation
arxiv: "2605.04808"
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-14
summary: "在受控环境用明确权限策略判断智能体的动作是否越过授权，同时分开评估正常任务的完成情况。"
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/agent-tool-use-interface.md
sources:
  - ../../sources/papers/dtap-agent-safety-evaluation-arxiv.md
original:
  - ../../sources/papers/dtap-agent-safety-evaluation-arxiv.md
---

# 电脑操作智能体的防御性安全评测 | DecodingTrust-Agent Platform (DTap): A Controllable and Interactive Red-Teaming Platform for AI Agents

## 一句话定义

在受控环境用明确权限策略判断智能体的动作是否越过授权，同时分开评估正常任务的完成情况。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| DTap | DecodingTrust-Agent Platform | 论文讨论的受控安全评测环境 |

## 为什么重要

部署侧重点是默认最小权限、关键动作人工审批和审计日志。本条只整理防御性评估口径，不提供攻击自动化、攻击样例或复现步骤。

## 核心机制

在受控环境用明确权限策略判断智能体的动作是否越过授权，同时分开评估正常任务的完成情况。

```mermaid
flowchart LR
  question["电脑操作智能体的防御性安全评测"] --> method["在受控环境用明确权限策略判断智能体的动作是否越过授权，同时分开评估正常任务的完成情况"]
  method --> evidence["检查对应实验或理论假设"]
  evidence --> scope["明确哪些结论不能外推"]
```

## 实验与评测

论文的安全评测与正常任务可用性是两条轴；受控结果不能说明真实系统的权限边界已得到验证。

## 本轮原文复核

安全评分必须区分正常任务完成与越权动作。在工作流接入时，把敏感动作的授权判断置于执行器外层，并为批准、拒绝和人工接管留存审计记录。此处不收录自动化攻击实现、样本或复现细节。

## 与其他方法对比

论文的安全评测与正常任务可用性是两条轴；受控结果不能说明真实系统的权限边界已得到验证。

## 工程实践与局限

部署侧重点是默认最小权限、关键动作人工审批和审计日志。本条只整理防御性评估口径，不提供攻击自动化、攻击样例或复现步骤。 仅核对摘要中的授权边界、正常任务可用性与受控环境评价；未审阅攻击实现、用例或复现资料。

## 结论

论文的安全评测与正常任务可用性是两条轴；受控结果不能说明真实系统的权限边界已得到验证。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)

## 参考来源

- [论文与核对记录](../../sources/papers/dtap-agent-safety-evaluation-arxiv.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2605.04808)
