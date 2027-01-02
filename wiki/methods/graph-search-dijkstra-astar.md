---
type: method
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2027-01-01
summary: "Dijkstra 按已付代价 g 排队；A* 按 g+h 排队，约束启发式低估剩余代价，并在需要时重新打开节点；一致启发式下可避免已扩展节点重开。"
original:
  - ../../sources/notes/shenlan-course-graph-search-dijkstra-astar-original.md
sources:
  - ../../sources/notes/shenlan-course-graph-search-dijkstra-astar-original.md
related:
  - ../entities/paper-ems-energy-minimization-search.md
  - rrt.md
  - trajectory-optimization.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# Dijkstra 与 A* 图搜索 / Graph Search with Dijkstra and A*

## 一句话定义

Dijkstra 按已付代价 g 排队；A* 按 g+h 排队，约束启发式低估剩余代价，并在需要时重新打开节点；一致启发式下可避免已扩展节点重开。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| A* | A-star | 用 g+h 指导图搜索 |

## 为什么重要

Modern Robotics 第 10 章关于图搜索与 A* 的公开章节是本页的主要依据。

## 核心原理

Dijkstra 按已付代价 g 排队；A* 按 g+h 排队，约束启发式低估剩余代价，并在需要时重新打开节点；一致启发式下可避免已扩展节点重开。

## 主要方法路线


```mermaid
flowchart LR
  N0["非负边代价的离散图"]
  N1["优先队列"]
  N2["松弛边与更新父节点"]
  N3["恢复最小代价路径"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

用同一张栅格比较 h=0 和曼哈顿启发式，记录路径代价、扩展数和可达率。栅格地图的边须通过实际碰撞检查。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

教材例中第一次在 OPEN 发现目标的代价为 32，继续展开后先取出代价 30 的目标。不要在首次生成目标节点就返回；开放集合空仅意味着当前图无路。

## 局限与风险

连通图上的最优路径不代表连续机器人空间中的最优控制；不能把任意启发式写成最优保证。

## 关联页面

- [EMS 学习能量搜索](../entities/paper-ems-energy-minimization-search.md)：在有向图首动作预测上使用可学习能量与连续候选梯度；指标不是完整最短路径成功率，也没有 Dijkstra / A* 的搜索最优性保证。

- [碰撞距离](../concepts/collision-distance-optimization.md)
- [rrt](rrt.md)
- [trajectory-optimization](trajectory-optimization.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-graph-search-dijkstra-astar-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
