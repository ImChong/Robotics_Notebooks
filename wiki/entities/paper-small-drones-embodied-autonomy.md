---
type: entity
project_id: small-drones-embodied-autonomy-2026
doi: "10.1126/scirobotics.ael8602"
original_url: https://www.science.org/doi/10.1126/scirobotics.ael8602
venue: Science Robotics 2026
tags: [paper, viewpoint, embodied-ai, autonomy, uzh, epfl]
status: complete
updated: 2026-12-29
summary: "Science Robotics 十周年观点文章：以民用和科学应用为背景，从单项敏捷飞行走向认知与多功能自主，强调资源、环境不确定性、可靠性和人类监督。"
original: ../../sources/papers/small_drones_embodied_autonomy_scirobotics_2026.md
sources:
  - ../../sources/papers/small_drones_embodied_autonomy_scirobotics_2026.md
related:
  - ../methods/robot-agent-harness.md
  - ./paper-legged-robots-mission-readiness.md
  - ../methods/robot-navigation-workflow.md
  - ../concepts/affordance.md
  - ../../roadmap/depth-agentic-robotics.md
---

# 小型无人机：从敏捷飞行到具身自主 / Small drones: From agile flight to embodied autonomy

[Science Robotics 正式全文](https://www.science.org/doi/10.1126/scirobotics.ael8602) · [DOI](https://doi.org/10.1126/scirobotics.ael8602) · [EPFL 机构记录](https://infoscience.epfl.ch/handle/20.500.14299/271008)

## 一句话定义

这篇观点文章关注机器人如何从能自主运动，迈向能理解任务背景、适应环境变化并在约束下完成民用与科研工作的系统。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| UAV | Uncrewed Aerial Vehicle | 无人航空器 |
| MAV | Micro Air Vehicle | 微型飞行器 |
| DOI | Digital Object Identifier | 论文等数字对象的持久标识 |

## 为什么重要

| 核心信息 | 内容 |
| --- | --- |
| 机构 | 苏黎世大学机器人与感知组、洛桑联邦理工学院智能系统实验室 |
| 作者 | Davide Scaramuzza、Dario Floreano |
| 类型 | Science Robotics 11(121)，十周年特刊 Viewpoint，2026-12-23 |
| 证据 | 正式全文、两幅图的图注及补充材料表 S1；不是新算法实验论文 |

能演示运动技能不代表任务具备稳定、可信的交付能力。这一点与同一期足式机器人使命就绪观点相通；在民用场景中还需考虑能耗、环境变化、失败处置和责任边界。

## 核心原理

图 1 概念性地区分三类自主能力：反应式（局部感知与基本运动）、学习式（从经验形成能力）和认知式（理解任务语境并协调多种能力）。这不是固定三级控制架构。

```mermaid
flowchart LR
    A["反应式自主"] --> B["学习式自主"]
    B --> C["认知式与多功能自主愿景"]
    D["资源与环境不确定性"] --> C
    E["验证、监管和人类监督"] --> C
    C --> F["民用服务与科学研究"]
```

图为原文图 1 的概念归纳，不是可执行的算法或控制流。正文从运动、学习、资源、物理形态、跨介质交互、协作、科学与社会责任等角度讨论研究演进。本文仅归纳民用与科研系统层观点；不展开攻击、武器和针对目标的自主系统实现。

## 工程实践

在民用巡检、环境监测和科研项目的需求评审中，分开记录任务结果、资源约束、证据有效范围和人类监督安排。此处仅为评价框架，不是控制器实现或验证指南。

## 评测与证据

补充材料通过 OpenAlex 的标题与摘要关键词筛选 2016–2025 年已发表的期刊和会议工作：

| 统计 | 数字 |
| --- | ---: |
| 期刊文章 | 78,736 |
| 会议论文 | 70,835 |
| 总计 | 149,571 |
| 2016 年、2025 年 | 5,462 / 29,384 |
| 年复合增长率（9 个年度间隔） | 20.56% |

复算 10 年逐年合计与总计一致；这些数值衡量研究发表活动，不能当作实际应用数量或系统成功率。检索依赖 OpenAlex 索引、关键词、类型与来源覆盖，未来复跑可能变化。

## 对比

同刊的足式机器人使命就绪观点讨论另一类机器人；两者的共同点是资源约束、证据和系统可靠性，而非提供可直接比较的统一运动成绩。

## 结论

- 从单项能力到任务完成，需要区分学术演示、可重复验证与真实工作交付。
- 资源预算、环境不确定性和持续可靠性是整个系统的约束，不应仅比较单项成绩。
- 对适应和学习中的系统保留独立验证与人类监督；社会责任与监管是部署的必要条件。
- 本文没有新增统一策略、可运行代码或权重。没有源码运行时序图可核验。

## 局限与风险

观点和引用证据不等于统一实证基准；文献计数并非系统综述或市场统计。原文涉及双用途风险，知识库仅保留民用、科学与负责任应用层面的分析。未独立复现引用工作。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)：从任务交付证据与人类监督角度对照自主系统的评估边界。

- [足式机器人使命就绪](paper-legged-robots-mission-readiness.md)
- [机器人任务执行与导航工作流](../methods/robot-navigation-workflow.md)
- [可供性](../concepts/affordance.md)
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [期刊正文、补充材料核查与出版信息](../../sources/papers/small_drones_embodied_autonomy_scirobotics_2026.md)

## 推荐继续阅读

- [出版社正文](https://www.science.org/doi/10.1126/scirobotics.ael8602)：概念图、研究趋势与社会责任。
