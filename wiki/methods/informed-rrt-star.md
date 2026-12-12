---
type: method
tags: [path-planning, sampling-based, rrt, informed-sampling]
status: complete
updated: 2026-12-12
related:
  - ./rrt.md
  - ./rrt-star.md
  - ./rrt-connect.md
  - ../concepts/configuration-space.md
  - ../entities/ompl.md
  - ../entities/moveit2.md
  - ../methods/a-star.md
  - ../comparisons/robot-path-planning-five-paradigms-taxonomy.md
  - ../comparisons/rrt-family-variants.md
original:
  - ../../sources/papers/informed-rrt-star-arxiv-1404-2334v3.md
sources:
  - ../../sources/papers/informed-rrt-star-arxiv-1404-2334v3.md
  - ../../sources/blogs/wechat_shenlan_rrt_rrt_star_explainer_2026-11-04.md
summary: "找到初始可行解后，用可采纳的代价下界保留仍可能改进该解的状态；欧氏路径长度、点目标时，该集合为长椭球体。"
---

# Informed RRT*（知情采样的最优快速扩展随机树）

## 一句话定义

在 RRT* 找到初始路径后，利用当前路径长度形成上界，只搜索仍可能产生更短路径的状态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RRT | Rapidly-exploring Random Tree | 增量生长的快速扩展随机树 |
| RRT* | Optimal Rapidly-exploring Random Tree | 通过重连持续改进路径 |
| PHS | Prolate Hyperspheroid | 欧氏长度情形的长椭球体采样域 |
| OMPL | Open Motion Planning Library | 有作者署名实现的规划库 |

## 为什么重要

找到一条可行路径之后，许多状态即使忽略障碍也不可能改善它。只从全域抽样再丢弃这些状态，会在高维或解接近最优时消耗大量迭代。长椭球体并非当前路径附近的一条管道，它仍可包含其他拓扑类别的可行改进。

## 核心原理

若目标是欧氏路径长度，任意经过状态 (x) 的路径，其长度至少是起点到 (x) 和 (x) 到终点的两段直线距离之和。该和小于当前最优路径长的状态构成长椭球体；障碍物只会使真实最短距离变长，因此它是潜在改进状态的**超集**，不是无碰路径的保证。以起终点间距为下界，论文将均匀单位球样本缩放、旋转和平移到这个椭球体；树的扩展和重连仍做运动有效性检查。

```mermaid
flowchart LR
  R["全域采样并扩展树"] --> F{"已找到可行路径？"}
  F -->|否| R
  F -->|是| E["用当前路径长确定知情子集"]
  E --> S["在子集取样，检查并尝试重连"]
  S --> C{"发现更短路径？"}
  C -->|是| E
  C -->|否| S
```

## 工程实践

固定起终点、碰撞检查分辨率、地图、随机种子及时间预算，分别记录首解时间、可行率和预算内最优路径长。论文 §VI 的复杂随机场景用 60 秒改进初解，每变体 100 次成对比较；简单题按目标误差门限停止，不能混成单一通用加速倍数。

### 源码运行时序图

以下仅对应 [OMPL 1.7.0 的固定实现](https://github.com/ompl/ompl/tree/eabb4d0f825666e4553a2ec0ecb9c7a5a33637dd) 的路径长度目标；并非论文未优化的实验代码执行记录。

```mermaid
sequenceDiagram
    participant C as InformedRRTstar 构造
    participant R as RRTstar.solve
    participant I as 路径长度知情采样器
    C->>R: 启用知情采样和树剪枝
    R->>I: sampleUniform 并传入 bestCost
    I-->>R: 返回全域或成本有界样本
    R->>R: 验证运动，插入与重连
    R->>R: 更新 bestCost 并按条件剪枝
```

实现中没有有限上界时沿用全域采样；已有界时，根据子集大小可直接抽取椭球体，或从全域取样再按下界过滤。这和专门开启 RRTstar 的通用 sample rejection 选项不同。

## 主要技术路线

- **找首解**：尚无有限代价上界，按 RRT* 的全域探索。
- **改进解**：使用可采纳下界排除没有改进机会的空间；仍需碰撞检查、选父节点与重连。
- **非欧氏或非路径长目标**：另行设计代价下界和直接采样器，不直接套两点欧氏距离的椭球。

## 局限与风险

线性收敛分析要求无障碍且重连范围足够大；不保证复杂场景中的固定加速或有限时间最优。几何路径也不是已满足机器人速度、力矩或时间约束的完整轨迹。

## 关联页面

- [RRT 家族对比](../comparisons/rrt-family-variants.md) · [RRT*](./rrt-star.md) · [RRT-Connect](./rrt-connect.md)
- [配置空间](../concepts/configuration-space.md) · [OMPL](../entities/ompl.md) · [MoveIt 2](../entities/moveit2.md)

## 参考来源

- [IROS 原文及 OMPL 固定源码核对](../../sources/papers/informed-rrt-star-arxiv-1404-2334v3.md)
- [中文导读归档](../../sources/blogs/wechat_shenlan_rrt_rrt_star_explainer_2026-11-04.md)

## 推荐继续阅读

读 §III–V 的下界、变换、算法与重连条件，再用 §VI 的同预算实验理解哪些结果仅适用于仿真。
