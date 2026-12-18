---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "研究重点是更大、更广的示范和扩散策略组合，论文也在公平条件比较 ACT；不能简写成 ACT 本体加一个扩散头。"
project_id: aloha-unleashed
arxiv: "2410.13126"
project: "https://aloha-unleashed.github.io/"
original:
  - ../../sources/papers/shenlan-course-aloha-unleashed.md
sources:
  - ../../sources/papers/shenlan-course-aloha-unleashed.md
related:
  - ../methods/diffusion-policy.md
  - ../methods/action-chunking.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# ALOHA Unleashed：规模化双臂灵巧操作 / ALOHA Unleashed: A Simple Recipe for Robot Dexterity

## 一句话定义

研究重点是更大、更广的示范和扩散策略组合，论文也在公平条件比较 ACT；不能简写成 ACT 本体加一个扩散头。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| ACT | Action Chunking with Transformers | 对照策略之一 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["ALOHA 2 遥操示范"]
  N1["大规模 RGB 与动作序列"]
  N2["扩散策略"]
  N3["双臂动作块"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

公开论文描述真机 5 个任务逾 26,000 条示范，另有 3 个仿真任务逾 2,000 条。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

真实 ShirtMessy 同尺寸小网络对照中扩散 70%、ACT/L1 25%（各 20 次）；仿真的 DoubleInsertion 小模型结果可反过来。1 秒动作块为 50 步、每步 14 维；RTX 4090 约 43 ms 生成一个块，不是每秒 50 次推理。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

结果依赖特定平台、示范覆盖和训练预算；没有验证把策略直接装到通用移动本体。

## 关联页面

- [diffusion-policy](../methods/diffusion-policy.md)
- [action-chunking](../methods/action-chunking.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-aloha-unleashed.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
