---
type: method
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "PRM 把构图和查询拆开。典型多查询关心固定场景的路线图复用，与 RRT 按查询长树不同。"
original:
  - ../../sources/notes/shenlan-course-probabilistic-roadmap-original.md
sources:
  - ../../sources/notes/shenlan-course-probabilistic-roadmap-original.md
related:
  - rrt.md
  - graph-search-dijkstra-astar.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# 概率路线图 PRM / Probabilistic Roadmap Planning

## 一句话定义

PRM 把构图和查询拆开。典型多查询关心固定场景的路线图复用，与 RRT 按查询长树不同。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| PRM | Probabilistic Roadmap | 可复用的配置空间采样图 |

## 为什么重要

Kavraki 等原始论文的学习/查询阶段与实验章节是本页的主要依据。

## 核心原理

PRM 把构图和查询拆开。典型多查询关心固定场景的路线图复用，与 RRT 按查询长树不同。

## 主要方法路线


```mermaid
flowchart LR
  N0["配置空间采样"]
  N1["验证节点与局部连接"]
  N2["建可复用路线图"]
  N3["接入起点终点并搜索"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

机械臂的边不能只碰撞检测两端，应沿插值路径检查扫过的几何；用窄通道案例比较采样策略。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

原始 PRM 的 learning 指构建与扩展路线图，不是学习控制策略。基础构图仅连接不同连通分量以省环；原版假设静态环境，动态障碍的可用性不属于这篇验证。

## 局限与风险

采样越多并不保证有限样本能发现窄通道；障碍改变后要重验边。

## 关联页面

- [碰撞距离](../concepts/collision-distance-optimization.md)
- [rrt](rrt.md)
- [graph-search-dijkstra-astar](graph-search-dijkstra-astar.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/notes/shenlan-course-probabilistic-roadmap-original.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。
