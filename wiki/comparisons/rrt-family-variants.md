---
type: comparison
tags: [path-planning, sampling-based, rrt, motion-planning, comparison]
status: complete
updated: 2026-12-12
related:
  - ../methods/rrt.md
  - ../methods/rrt-connect.md
  - ../methods/rrt-star.md
  - ../methods/informed-rrt-star.md
  - ../concepts/configuration-space.md
  - ../entities/ompl.md
  - ../entities/moveit2.md
  - ./robot-path-planning-five-paradigms-taxonomy.md
original:
  - ../../sources/papers/rrt-lavalle-1998-primary-audit.md
  - ../../sources/papers/rrt-connect-kuffner-lavalle-icra-2000.md
  - ../../sources/papers/rrt_star_arxiv_1105_1186.md
  - ../../sources/papers/informed-rrt-star-arxiv-1404-2334v3.md
sources:
  - ../../sources/papers/rrt-lavalle-1998-primary-audit.md
  - ../../sources/papers/rrt-connect-kuffner-lavalle-icra-2000.md
  - ../../sources/papers/rrt_star_arxiv_1105_1186.md
  - ../../sources/papers/informed-rrt-star-arxiv-1404-2334v3.md
  - ../../sources/blogs/wechat_shenlan_rrt_rrt_star_explainer_2026-11-04.md
summary: "RRT 家族四个变体的选型对照：RRT 与 RRT-Connect 求可行解（单树 vs 双树），RRT* 及其 Informed 变体求渐近最优（全域采样与局部 Rewiring vs 找到初解后只在可改进子集采样）；都需按任务补碰撞检测、运动约束与轨迹后处理。"
---

# RRT 家族选型对照：RRT / RRT-Connect / RRT\* / Informed RRT\*

> 四个变体分别以作者论文为依据；选型流程是本页的工程归纳。OMPL 类文档用于核对软件接口，深蓝AI文章只作为导读。

## 一句话定义

**同一套「随机采样 + 最近节点扩展 + 碰撞检测」机制，四个变体的分歧在于有限算力花在哪里：RRT / RRT-Connect 求尽快找到可行路，RRT\* / Informed RRT\* 在此之上持续把路径代价往最优逼近。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RRT | Rapidly-exploring Random Tree | 快速探索随机树，通常单树、求可行解 |
| RRT-Connect | RRT-Connect（Kuffner & LaValle, ICRA 2000） | 起点、终点各长一棵树并尝试连接 |
| RRT\* | Optimal RRT | 选父节点 + Rewiring，渐近最优 |
| Informed RRT\* | Informed RRT\* | 找到初解后只在可改进子集内采样 |
| OMPL | Open Motion Planning Library | 开源采样规划库，四者均有实现 |
| C-space | Configuration Space | 配置空间，规划所在的状态空间 |

## 为什么重要

- 四个名字常被并列成「RRT 系列」，但它们回答的问题不同：前两者回答「有没有路」，后两者回答「路能不能更短」。选错会出现「要实时可行解却开了 RRT\*」或「要最短路却只跑 RRT」的错配。
- 在 [OMPL](../entities/ompl.md) / [MoveIt 2](../entities/moveit2.md) 里它们只是规划器名字的切换，都可通过统一规划接口调用，但目标采样、目标代价、终止条件和参数要分别核对。

## 核心原理与对比

| 维度 | [RRT](../methods/rrt.md) | [RRT-Connect](../methods/rrt-connect.md) | [RRT\*](../methods/rrt-star.md) | [Informed RRT\*](../methods/informed-rrt-star.md) |
|------|-----|-------------|------|---------------|
| 树的数量 | 单树（从起点） | 双树（起点 + 终点） | 单树 | 单树 |
| 目标 | 可行解 | 可行解，且通常更快 | 渐近最优 | 保留渐近最优；收敛收益依赖任务 |
| 找到解后 | 停止（不再改连接） | 停止 | 继续采样 + Rewiring 改进 | 在可采样的可容许改进集合聚焦；剪枝可选 |
| 理论保证 | 概率完备 | 概率完备 | 概率完备 + 渐近最优 | 与 RRT\* 相同 |
| 每步额外开销 | 最低 | 另一棵树贪心连接，可能多次运动检查 | 近邻查询、父节点比较与重复碰撞检测 | 同 RRT\*，加子集采样 |
| 典型难点 | 狭窄通道、路径锯齿 | 两棵树需能相互连通 | 有限时间仍非最优 | 可直接采样的子集依赖代价函数（欧氏点到点路径长度下为长旋转椭球体） |

### 逐对辨析

- **RRT vs RRT-Connect：** 原论文图 5 先令一棵树向随机样本尝试一次 EXTEND；若不是 Trapped，另一棵树朝新节点重复扩展，成功则拼路径，否则交换角色。这不同于每轮只在两侧各扩一步；论文是针对无微分约束的几何规划。两者均不持续优化路径代价。
- **RRT vs RRT\*：** Karaman & Frazzoli 证明常用采样算法的解代价在温和条件下几乎必然收敛到**非最优**值，而 RRT\* 几乎必然收敛到最优，计算复杂度与 RRT 相差常数因子。OMPL 文档同样把最优性定义为相对用户设定的 OptimizationObjective，并允许在代价低于阈值时提前终止。
- **RRT\* vs Informed RRT\*：** Gammell 等指出 RRT\* 渐近求出起点到规划域内**每个**状态的最优路径，与单查询任务不符；对路径长度代价，可改进当前解的状态子集是长椭球体，不直接采样它时，大空间或高维下改进解的概率会变得任意小。Informed RRT\* 是对 RRT\* 的简单修改，保留相同的完备性与最优性保证，论文实验报告收敛速度与终解代价优于所测 RRT\* 对照，不能外推到所有代价或障碍。
- **RRT-Connect vs RRT\*：** 文章的归纳是取舍问题——有限算力优先「发现新路径」还是「改进已有路径」。两者并不互斥，工程上可先用可行解规划器拿到初解，再交给优化或平滑环节。

## 工程实践：如何选型？

```mermaid
flowchart TD
  S["采样规划需求 (OMPL / MoveIt 2)"] --> G{"需要路径代价渐近最优吗?"}
  G -->|"否 · 只需无碰可行解"| F{"狭窄通道或高维?"}
  F -->|"单树基准 / 教学"| R1["RRT (目标偏置)"]
  F -->|"双端可连通 · 需尽快找路"| R2["RRT-Connect<br/>(起点/终点双树连接)"]
  G -->|"是 · 最小化长度/代价"| O{"是否单一目标查询<br/>且空间大/高维?"}
  O -->|"标准全域优化"| R3["RRT*<br/>(选父节点 + Rewiring)"]
  O -->|"找到初解后聚焦改进子集"| R4["Informed RRT*<br/>(长椭球体知情采样)"]
```

| 场景 | 建议起点 | 理由 |
|------|----------|------|
| 机械臂抓放、只需无碰撞即可 | RRT-Connect | 求可行解且通常比单树快；之后再做平滑与时间参数化 |
| 教学 / 作为基线对照 | RRT（带目标偏置） | 结构最简单；LaValle 教材提醒偏置过强会变得像贪心势场法，过弱则缺少连向目标的动力 |
| 路径长度 / 能耗有明确要求，可接受持续计算 | RRT\* | 解随采样数改进；需设时间预算并接受有限时间非最优 |
| 同上，且空间大或维数高 | Informed RRT\* | 找到初解后把采样集中到可改进子集，减少无效探索 |

## 局限与常见误区

1. **「RRT\* 全面取代 RRT」**：RRT\* 每步更贵，只需可行解时这部分算力是浪费；文章配图对比仅为特定随机种子和预算下的示例。
2. **「渐近最优 = 拿到最优解」**：这是采样数趋于无穷时的概率意义结论，有时间预算的实际运行仍可能非最优。
3. **「双树一定更快」**：LaValle 教材的表述是双向搜索「通常」好得多，且要专门处理才能让两棵树接上并保持快速探索；带运动约束时从终点一侧生长的扩展方式需另行核对，不宜直接套用几何版。
4. **「规划器输出可直接下发」**：四者输出的都是路径，仍需连续碰撞检测、平滑、时间参数化与反馈控制（见 [RRT](../methods/rrt.md)「部署要补上的东西」）。

## 关联页面

- [RRT](../methods/rrt.md)、[RRT-Connect](../methods/rrt-connect.md)、[RRT\*](../methods/rrt-star.md)、[Informed RRT\*](../methods/informed-rrt-star.md)
- [配置空间](../concepts/configuration-space.md)
- [OMPL](../entities/ompl.md)、[MoveIt 2](../entities/moveit2.md)
- [路径规划五范式分类](./robot-path-planning-five-paradigms-taxonomy.md) — 采样范式在整个规划谱系中的位置

## 推荐继续阅读

- 先按原论文图 5 区分 RRT-Connect 的首次连通目标，再看 RRT* 的局部换父与 Informed RRT* 如何用当前最优代价缩小采样范围。
- 实验对比固定同一场景与碰撞检测分辨率，同时记录首次精确解用时、到期代价、失败率和近似解是否单独计入。

## 参考来源

- [RRT 原文归档](../../sources/papers/rrt-lavalle-1998-primary-audit.md) · [RRT-Connect 原文归档](../../sources/papers/rrt-connect-kuffner-lavalle-icra-2000.md) · [RRT* 原文归档](../../sources/papers/rrt_star_arxiv_1105_1186.md) · [Informed RRT* 原文归档](../../sources/papers/informed-rrt-star-arxiv-1404-2334v3.md)

- [深蓝AI《彻底搞懂RRT与RRT\*》文章归档](../../sources/blogs/wechat_shenlan_rrt_rrt_star_explainer_2026-11-04.md)
- OMPL 官方类文档：[RRT](https://ompl.kavrakilab.org/classompl_1_1geometric_1_1RRT.html)、[RRTConnect](https://ompl.kavrakilab.org/classompl_1_1geometric_1_1RRTConnect.html)、[RRTstar](https://ompl.kavrakilab.org/classompl_1_1geometric_1_1RRTstar.html)、[InformedRRTstar](https://ompl.kavrakilab.org/classompl_1_1geometric_1_1InformedRRTstar.html)
- LaValle, *Planning Algorithms*, §5.5.3 [Single-tree search](https://lavalle.pl/planning/node236.html) / [Balanced, bidirectional search](https://lavalle.pl/planning/node237.html)
- Kuffner & LaValle, *RRT-Connect: An Efficient Approach to Single-Query Path Planning*, ICRA 2000, DOI: 10.1109/ROBOT.2000.844730
- Karaman & Frazzoli, *Sampling-based Algorithms for Optimal Motion Planning*, IJRR 2011, [arXiv:1105.1186](https://arxiv.org/abs/1105.1186)
- Gammell, Srinivasa, Barfoot, *Informed RRT\**, [arXiv:1404.2334](https://arxiv.org/abs/1404.2334)
