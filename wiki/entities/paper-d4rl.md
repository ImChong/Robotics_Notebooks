---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "有不同任务、采集策略和次优程度；归一分数取决于环境定义的参考回报，不等于成功率。"
project_id: d4rl
arxiv: "2004.07219"
code: "https://github.com/Farama-Foundation/D4RL"
original:
  - ../../sources/papers/shenlan-course-d4rl.md
sources:
  - ../../sources/papers/shenlan-course-d4rl.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/embodied-agent-benchmarking.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# D4RL：离线强化学习参考数据和基准 / D4RL: Datasets for Deep Data-Driven Reinforcement Learning

## 一句话定义

有不同任务、采集策略和次优程度；归一分数取决于环境定义的参考回报，不等于成功率。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| D4RL | Datasets for Deep Data-Driven Reinforcement Learning | 离线 RL 参考数据与基准 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["固定行为策略样本"]
  N1["离线训练"]
  N2["另在环境评估回报"]
  N3["与参考分数归一比较"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

MuJoCo locomotion、AntMaze、Adroit 等不同任务族不能直接合并解释。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

归一分数为 100 倍的相对随机／专家回报差，可能为负或超 100。训练不与环境交互，但原论文评估在仿真环境滚动。Kitchen mixed 无完整成功轨迹，partial 则含成功子集。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

现代 Farama Minari 是数据格式与分发工具，不意味着旧 dataset IDs 或评分基准原样替换。

## 关联页面

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-d4rl.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
