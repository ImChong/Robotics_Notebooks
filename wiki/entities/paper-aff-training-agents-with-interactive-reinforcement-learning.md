---
type: entity
tags: [paper, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-12
project_id: aff-training-agents-with-interactive-reinforcement-learning
doi: "10.1109/TCDS.2016.2543839"
venue: "IEEE TCDS 2016"
summary: "把状态、动作和物体的结果预测用于筛动作，并研究已训练智能体作为老师的建议如何影响后续学习。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/aff_source_interactive_full.md
  - ../../sources/papers/affordance_awesome_training-agents-with-interactive-reinforcement-learning.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/aff_source_interactive_full.md
---

# Training Agents With Interactive Reinforcement Learning and Contextual Affordances / 结合互动强化学习与语境可供性训练智能体

## 一句话定义

把状态、动作和物体的结果预测用于筛动作，并研究已训练智能体作为老师的建议如何影响后续学习。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| Affordance | Action possibility | 对象或环境在给定条件下可支持的交互 |
| RGB-D | Red–Green–Blue and Depth | 同时包含彩色和深度的观测 |
| IoU | Intersection over Union | 预测区域和标注区域交并比 |

## 为什么重要

环境奖励通常到任务结束才揭示错误；如果能预判某些动作会让任务失败，可节省探索，但也可能抹掉有价值的恢复状态。

## 核心机制（方法）

论文把桌面清洁抽象为离散状态和动作。语境可供性模型用当前状态、待执行动作和物体预测效果，对可能导致失败的动作提前干预；交互强化学习试验另让已有经验的老师给第二个智能体动作建议，调节反馈概率与建议准确性。

```mermaid
flowchart LR
  N0["状态和待选动作"] --> N1
  N1["语境结果预测"] --> N2
  N2["筛除失败动作"] --> N3
  N3["执行与奖励"] --> N4
  N4["策略更新"]
```

## 实验与评测

图 13–17 对比普通 RL、带语境可供性的 RL 和有老师建议的条件；讨论里普通 RL 加每步小惩罚后的 35% 属于模拟学习曲线，与文中前序工作的 4% 对比，不是仿真到真机的测试点。

## 与其他工作对比

语境筛动作与老师给动作是不同的信息：前者预测后果，后者是可错的建议；不能将老师一致性变化归因于感知改进。

## 工程实践

评估助教机制应记录建议覆盖、一致性、落入失败状态的次数和反馈逐渐减少后的独立表现。

### 源码运行时序图

本次未核实该论文有可审计的官方训练或部署源码。

## 局限与适用边界

模拟桌面有限状态任务，不是用真实人类示教数据训练通用策略；文中老师建议结果不能直接外推到现实操作。

## 结论

把状态、动作和物体的结果预测用于筛动作，并研究已训练智能体作为老师的建议如何影响后续学习。实际应用要独立检查论文的中间预测和最终动作，不能将二者当作同一验收指标。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)：补上区域感知到接触、规划和执行之间的环节。
- [视觉语言动作模型](../methods/vla.md)：区分语义或部件预测，与能在时序闭环中执行的策略。
- [可供性学习综述](paper-affordance-learning-embodied-ai-survey.md)。
- [可供性技术地图](../overview/affordance-awesome-technology-map.md)。

## 参考来源

- [论文全文](https://www2.informatik.uni-hamburg.de/wtm/publications/2016/CMWW16/Cruz_tcds_2016.pdf)；[原文与核对记录](../../sources/papers/aff_source_interactive_full.md)。
- [原有策展索引](../../sources/papers/affordance_awesome_training-agents-with-interactive-reinforcement-learning.md)（只用来保留分类和历史来源）。

## 推荐继续阅读

先从原文的实验协议复核上文对照，再用[可供性技术地图](../overview/affordance-awesome-technology-map.md)对照不同监督与输出模态。
