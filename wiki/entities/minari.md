---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "Minari 管理 Gymnasium episode，包括观测、动作、奖励及终止/截断；它本身不是离线 RL 算法。"
project_id: minari
code: "https://github.com/Farama-Foundation/Minari"
project: "https://minari.farama.org/main/"
original:
  - ../../sources/repos/shenlan-course-minari.md
sources:
  - ../../sources/repos/shenlan-course-minari.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/embodied-agent-benchmarking.md
  - paper-d4rl.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# Minari：离线强化学习轨迹格式与工具 / Minari: Offline RL Dataset Format and Utilities

## 一句话定义

Minari 管理 Gymnasium episode，包括观测、动作、奖励及终止/截断；它本身不是离线 RL 算法。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RL | Reinforcement Learning | 这里特指从固定轨迹学习 |

## 为什么重要

以一个可恢复状态和终止标记的共享格式承接课程里的离线策略训练与复现实验。

## 核心原理


```mermaid
flowchart LR
  N0["Gymnasium 环境滚动"]
  N1["DataCollector 记录 episode"]
  N2["以数据集 ID 保存与加载"]
  N3["按轨迹采样"]
  N0 --> N1 --> N2 --> N3
```

## 源码运行时序图

按 [固定源码 0cfe2ae](https://github.com/Farama-Foundation/Minari/tree/0cfe2ae840017b59a0d48edfc137cb525aba8f59) 静态核对 `DataCollector.step；storage/local.py；MinariDataset.sample_episodes`。选择不放回抽样；本次源码核对不涉及实际采集或仿真。

```mermaid
sequenceDiagram
  participant I as 输入和入口
  participant M as 核心处理
  participant O as 结果与输出
  I->>M: 包装器调用 env.step，保留 terminated 和 truncated
  M->>M: EpisodeBuffer 追加记录，任一结束标志触发保存；create_dataset 冲刷未结束记录并标作截断
  M-->>O: load_dataset 先读本地，可配置缺少时下载；sample_episodes 以随机索引回读 EpisodeData
```

## 工程实践

固定 dataset_id 与版本、原 Gymnasium 环境规格及采样顺序。观察序列通常比动作序列多一帧；从 episode 重建 transition 时分别处理 terminal 与 truncated。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

集合包含 D4RL 迁移数据，但不同环境和版本不能沿用旧归一分数。数据许可逐个核对，不以代码仓许可代替。

## 关联页面

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)
- [paper-d4rl](paper-d4rl.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/repos/shenlan-course-minari.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
