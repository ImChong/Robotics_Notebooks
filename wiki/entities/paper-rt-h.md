---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "在任务语言和数值动作间显式加入可共享的语言运动中间层；干预可替换这一层，而不是重写电机命令。"
project_id: rt-h
arxiv: "2403.01823"
project: "https://rt-hierarchy.github.io/"
original:
  - ../../sources/papers/shenlan-course-rt-h.md
sources:
  - ../../sources/papers/shenlan-course-rt-h.md
related:
  - ../methods/vla.md
  - ../methods/robotics-transformer-rt-series.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# RT-H：自然语言动作层级 / RT-H: Action Hierarchies Using Language

## 一句话定义

在任务语言和数值动作间显式加入可共享的语言运动中间层；干预可替换这一层，而不是重写电机命令。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RT-H | Robotics Transformer with Action Hierarchies | 在数值动作之前预测语言运动 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["图像与任务文字"]
  N1["预测细粒度语言运动"]
  N2["条件化低层机器人动作"]
  N0 --> N1 --> N2
```

## 工程实践

论文比较 RT-2 与语言动作层级，并检查人提供的运动指令能否修正行为。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

八个困难任务各 10 次中，RT-2 的 25% 到 RT-H 的 40% 是 15 个百分点；每任务再用 30 条成功语言纠正样本更新后到 63%，不是零样本结果。异步设置用上一步语言运动生成当前动作并批处理下一步语言运动；共享同一模型而不是两套控制器。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

语言中间层只表达训练覆盖的运动约定，不是硬约束、碰撞检查或控制频率保证。

## 关联页面

- [vla](../methods/vla.md)
- [robotics-transformer-rt-series](../methods/robotics-transformer-rt-series.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-rt-h.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
