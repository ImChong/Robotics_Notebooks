---
type: entity
tags: [paper, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-affordance-research-in-developmental-robotics-a-survey
doi: "10.1109/TCDS.2016.2614992"
venue: "IEEE TCDS 2016"
summary: "从发展机器人学整理机器人、环境与动作后果之间的可供性关系，并讨论由交互经验逐步获得这些知识。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/aff_source_devsurvey_full.md
  - ../../sources/papers/affordance_awesome_affordance-research-in-developmental-robotics-a-survey.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/aff_source_devsurvey_full.md
---

# Affordance Research in Developmental Robotics: A Survey / 发展机器人学中的可供性研究综述

## 一句话定义

从发展机器人学整理机器人、环境与动作后果之间的可供性关系，并讨论由交互经验逐步获得这些知识。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Affordance | Action possibility | 对象或环境在给定条件下可支持的交互 |
| RGB-D | Red–Green–Blue and Depth | 同时包含彩色和深度的观测 |
| IoU | Intersection over Union | 预测区域和标注区域交并比 |

## 为什么重要

同一物体随所在位置、机器人身体和目标改变，能支持的动作也会变；仅预测类别无法支持持续探索或规划。

## 核心机制（方法）

论文先说明可执行动作及其效果是核心，再从表示、感知与互动方式分类。第四节对照概率和确定性实现，概率例子以贝叶斯网络表示对象、动作和观察到的效果；还讨论由已有简单可供性组成更复杂动作、以及内在动机和在线学习。

```mermaid
flowchart LR
  N0["感知与机体条件"] --> N1
  N1["动作及其后果"] --> N2
  N2["可供性关系建模"] --> N3
  N3["探索和计划"] --> N4
  N4["新交互修正"]
```

## 实验与评测

文章是综述，不提供同设定下的新跑分。表 II 汇总既有实现，表 III 以已有工作说明从行为推断效果、从目标效果反查对象或动作的用途，两者是回溯案例而非本文新试验。

## 与其他工作对比

相较只输出物体标签的方法，三元关系明确了动作和作用结果；与只列任务成功率的基准不同，综述第 VIII 节将统一基准列为待解决的问题。

## 工程实践

为实际机器人把可供性描述成有前提的动作-后果关系，并记录执行器、环境条件和实际观察到的效果，便于检验能否转移到另一机体或任务。

### 源码运行时序图

本次未核实该论文有可审计的官方训练或部署源码。

## 局限与适用边界

属于 2016 年的方法整理，例子来自不同平台与协议；原文提及神经科学与婴儿发展，但不能把生物观察当作机器人硬件的性能证据。

## 结论

从发展机器人学整理机器人、环境与动作后果之间的可供性关系，并讨论由交互经验逐步获得这些知识。实际应用要独立检查论文的中间预测和最终动作，不能将二者当作同一验收指标。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)：补上区域感知到接触、规划和执行之间的环节。
- [视觉语言动作模型](../methods/vla.md)：区分语义或部件预测，与能在时序闭环中执行的策略。
- [可供性学习综述](paper-affordance-learning-embodied-ai-survey.md)。
- [可供性技术地图](../overview/affordance-awesome-technology-map.md)。

## 参考来源

- [论文全文](https://www.cs.tufts.edu/comp/150DR/readings/week4/07582380.pdf)；[原文与核对记录](../../sources/papers/aff_source_devsurvey_full.md)。
- [原有策展索引](../../sources/papers/affordance_awesome_affordance-research-in-developmental-robotics-a-survey.md)（只用来保留分类和历史来源）。

## 推荐继续阅读

先从原文的实验协议复核上文对照，再用[可供性技术地图](../overview/affordance-awesome-technology-map.md)对照不同监督与输出模态。
