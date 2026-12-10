---
type: entity
tags: [blog, reference, reinforcement-learning, diffusion, agent, sim2real]
status: complete
project_id: lillog
project: "https://lilianweng.github.io/"
updated: 2026-12-06
summary: "Lilian Weng 自 2017 年维护的技术学习笔记。将强化学习、域随机化、扩散模型和智能体文章按工程问题组织，并接回现有知识节点。"
original: ../../sources/sites/lillog.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/diffusion-policy.md
  - ../methods/robot-agent-harness.md
  - ../concepts/domain-randomization.md
sources:
  - ../../sources/sites/lillog.md
---

# Lil’Log：Lilian Weng 的机器学习笔记（Lil’Log: Lilian Weng’s Machine Learning Notes）

## 一句话定义

[Lil’Log](https://lilianweng.github.io/) 是作者自 2017 年记录的技术学习笔记，适合从综述建立概念之间的联系，再顺原文引用核验论文、代码和实验。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习、探索和奖励设计 |
| DR | Domain Randomization | 在仿真中改变环境与动力学条件，帮助策略迁移 |
| RSI | Recursive Self-Improvement | 用当前系统的能力改进下一轮系统 |

## 为什么重要

这个站点可用来补机器人学习的跨领域前置知识。优先从眼下的问题选读：真机掉分先查域随机化与评估，训练分数高但行为不对先查奖励规避，智能体跑不稳再查执行框架。入库的是整站导航，不为每篇已有引用重复建页。

## 核心原理与选读路径

| 你在解决的问题 | 作者原文入口 | 读完后回到哪里 |
|---|---|---|
| 仿真表现好但换地面、负载或执行器就掉分 | [Domain Randomization for Sim2Real Transfer](https://lilianweng.github.io/posts/2019-05-05-domain-randomization/) | 回到域随机化，列出可测参数、扰动范围和独立真机验证条件 |
| 策略找不到有效行为，或找到奖励漏洞 | [Exploration Strategies in Deep Reinforcement Learning](https://lilianweng.github.io/posts/2020-06-07-exploration-drl/)；[Reward Hacking in Reinforcement Learning](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) | 分开探索不足、训练代理指标和任务真实验收 |
| 需要弄懂从去噪到视频预测，再比较动作生成 | [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)；[Diffusion Models for Video Generation](https://lilianweng.github.io/posts/2024-04-12-diffusion-video/) | 回到 Diffusion Policy，核对输出是图像、视频还是可执行动作 |
| 智能体会规划，但执行过程不可追溯 | [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)；[Harness Engineering for Self-Improvement](https://lilianweng.github.io/posts/2026-07-04-harness/) | 分开模型输出、工具执行、环境反馈与可复核的改进记录 |
| 在增加训练量和推理预算之间做取舍 | [Scaling Laws, Carefully](https://lilianweng.github.io/posts/2026-06-24-scaling-laws/)；[Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/) | 分开训练规模、推理时算力与任务评估成本 |

```mermaid
flowchart LR
  A["先写下当前工程问题"] --> B["按归档或标签选读"]
  B --> C["确认术语与方法假设"]
  C --> D["回到被引用论文和官方实现"]
  D --> E["把条件和验证方法写回现有知识页"]
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

用[归档](https://lilianweng.github.io/archives/)做全文导航，用[标签](https://lilianweng.github.io/tags/)按问题查文章。已有需要的专题先在站内查重；例如 RSI 四层分析已经引用作者的 Harness 文章，可保留原链接并从这里跳转阅读。文章和论文分别记录，单条数值仍以实际发布它的一手材料为准。

## 局限与风险

博客条目是作者的学习笔记，不是所有引文的一手实验来源，也不保证穷尽领域最新成果。阅读流程不是博客的运行时序。本站节点的健康度只覆盖官方站点入口及本页内容，不代表全部归档文章已经逐篇入库。

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)：先定位训练问题是探索、奖励还是评估。
- [Diffusion Policy](../methods/diffusion-policy.md)：从去噪模型延伸到动作生成。
- [机器人 Agent Harness](../methods/robot-agent-harness.md)：记录决策、执行与反馈如何闭环。
- [域随机化](../concepts/domain-randomization.md)：从仿真训练条件推到真机验证计划。

## 参考来源

- [官方站点和核对范围](../../sources/sites/lillog.md)。
- [Lil’Log Archive](https://lilianweng.github.io/archives/)；[FAQ](https://lilianweng.github.io/faq/)。

## 推荐继续阅读

做 Sim2Real 时，从域随机化开读；搭建和评测具身智能体时，从 Harness 与奖励规避开读。对后续需要精读的文章按原文地址另行查重。
