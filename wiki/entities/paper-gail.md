---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "从最大因果熵逆强化学习推导到占用度量匹配；状态动作判别器区分专家与学习器，不需预先人工设计任务奖励。"
project_id: gail
arxiv: "1606.03476"
original:
  - ../../sources/papers/shenlan-course-gail.md
sources:
  - ../../sources/papers/shenlan-course-gail.md
related:
  - ../methods/imitation-learning.md
  - ../methods/inverse-reinforcement-learning.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# GAIL：对抗式模仿学习 / Generative Adversarial Imitation Learning

## 一句话定义

从最大因果熵逆强化学习推导到占用度量匹配；状态动作判别器区分专家与学习器，不需预先人工设计任务奖励。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| GAIL | Generative Adversarial Imitation Learning | 以对抗学习匹配专家行为 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["专家轨迹和当前策略滚动"]
  N1["判别器估计差异"]
  N2["用诱导奖励更新策略"]
  N0 --> N1 --> N2
```

## 工程实践

论文以 MuJoCo 连续控制做实验，对比行为克隆与逆强化学习路线。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

示范更省不等于环境交互更省：仍要采样当前策略，在 Reacher 上 BC 反而更省示范。作者判别器标签将 D 分给学习器、1−D 分给专家；若改标签，损失符号也要随之改。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

训练需环境交互和稳定的判别器；不是只靠固定离线轨迹训练，也不保证恢复唯一真实奖励。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [inverse-reinforcement-learning](../methods/inverse-reinforcement-learning.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-gail.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
