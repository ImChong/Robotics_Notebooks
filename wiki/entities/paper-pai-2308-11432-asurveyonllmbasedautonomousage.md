---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
arxiv: "2308.11432"
summary: "用角色设定、记忆、规划与行动四模块描述基于语言模型的自主智能体，而非单纯用模型尺寸解释任务能力。"
related:
  - ../methods/agent-planning-feedback.md
  - ../methods/agent-tool-use-interface.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/pai-audit-2308-11432.md
sources:
  - ../../sources/papers/pai-audit-2308-11432.md
  - ../../sources/papers/pai_awesome_2308_11432_a-survey-on-llm-based-autonomous-age.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# 基于大语言模型的自主智能体综述 | A Survey on Large Language Model based Autonomous Agents

## 一句话定义

用角色设定、记忆、规划与行动四模块描述基于语言模型的自主智能体，而非单纯用模型尺寸解释任务能力。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 智能体的语言模型核心 |
| CoT | Chain of Thought | 推理步骤文本 |
| API | Application Programming Interface | 工具调用接口 |

## 为什么重要

与仅讨论 LLM 提示工程不同，综述的分析单元是跨多步的环境闭环；与机器人控制器的实测论文不同，它不证明执行层满足实时或安全约束。

## 核心机制（归纳）

§2 区分角色描述或生成、记忆结构与读写、带反馈或无反馈的规划，以及动作目标、动作产生和作用空间。§3 按社会科学、自然科学和工程整理应用。

## 流程总览

```mermaid
flowchart LR
  A["设定角色与权限"]
  B["读取任务记忆"]
  C["规划并调用工具"]
  D["反馈进入下一步"]
  A --> B --> C --> D
```

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Lei Wang、Chen Ma、Xueyang Feng、Zeyu Zhang 等 |
| arXiv | 2308.11432 |
| 原文 | [核对版本](https://arxiv.org/pdf/2308.11432v7) |
| 策展入口 | [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) |

## 评测与指标

§4 明确区分人类主观评价和客观指标；后者随任务而变，包括任务完成、效率等。文章没有统一对模型重跑或给出通用成功率。

## 与其他工作对比

与仅讨论 LLM 提示工程不同，综述的分析单元是跨多步的环境闭环；与机器人控制器的实测论文不同，它不证明执行层满足实时或安全约束。

## 工程实践

搭建评测时锁定角色与工具权限，单独记录计划、记忆读写、工具返回及最终环境结果；做无记忆或无反馈对照时保持工具、预算、环境相同。

## 结论

用角色设定、记忆、规划与行动四模块描述基于语言模型的自主智能体，而非单纯用模型尺寸解释任务能力。

- 复现时落实输入与协议：搭建评测时锁定角色与工具权限，单独记录计划、记忆读写、工具返回及最终环境结果；做无记忆或无反馈对照时保持工具、预算、环境相同。
- 对外引用分清证据口径：§4 明确区分人类主观评价和客观指标；后者随任务而变，包括任务完成、效率等。文章没有统一对模型重跑或给出通用成功率。
- 不外推超出原文的结论：角色扮演、对齐、幻觉和知识边界仍是开放问题；分类不是性能证据，不应从文本规划准确率推断实体接触成功率。

## 局限与风险

角色扮演、对齐、幻觉和知识边界仍是开放问题；分类不是性能证据，不应从文本规划准确率推断实体接触成功率。

## 关联页面

- [方法入口](../methods/agent-planning-feedback.md)
- [任务或方法入口](../methods/agent-tool-use-interface.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [原文核对归档](../../sources/papers/pai-audit-2308-11432.md)
- [原策展索引归档](../../sources/papers/pai_awesome_2308_11432_a-survey-on-llm-based-autonomous-age.md)，仅保留索引来源。

## 推荐继续阅读

- [核对版本全文](https://arxiv.org/pdf/2308.11432v7)
