---
type: method
tags: [path-planning, sampling-based, rrt, bidirectional]
status: complete
updated: 2026-12-12
related:
  - ./rrt.md
  - ./rrt-star.md
  - ./informed-rrt-star.md
  - ../concepts/configuration-space.md
  - ../entities/ompl.md
  - ../entities/moveit2.md
  - ../methods/a-star.md
  - ../comparisons/robot-path-planning-five-paradigms-taxonomy.md
  - ../comparisons/rrt-family-variants.md
original:
  - ../../sources/papers/rrt-connect-kuffner-lavalle-icra-2000.md
sources:
  - ../../sources/papers/rrt-connect-kuffner-lavalle-icra-2000.md
  - ../../sources/blogs/wechat_shenlan_rrt_rrt_star_explainer_2026-11-04.md
summary: "RRT-Connect 从起点和终点两侧同时生长树并尝试把它们连接起来，强调更快找到可行解；是 OMPL 等库中常见的 RRT 变体。已核对原论文及 OMPL 几何规划实现。"
---

# RRT-Connect

> 对照 Kuffner 与 LaValle 的 ICRA 2000 论文和 OMPL 1.7.0 源码，二者分别记账；没有运行原论文实验。

## 一句话定义

**RRT-Connect 从起点和终点两侧各生长一棵树，并努力把两棵树连接起来，常用于强调可行解搜索的运动规划。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RRT | Rapidly-exploring Random Tree | 快速探索随机树 |
| Bidirectional | Bidirectional search | 双向搜索（两棵树交替承担两种角色） |
| C-space | Configuration Space | 定义距离、插值、采样与碰撞检查的配置空间 |

## 为什么重要

- 在文章的框架里，它与 RRT* 代表两种取舍：RRT-Connect 偏「更快发现可行解」，RRT* 偏「改进已有路径」。

## 核心原理与流程

```mermaid
flowchart LR
  S["起点随机树 T_a"] -->|"Sample & Extend"| M["向采样点扩展新节点 q_new"]
  G["终点随机树 T_b"] -->|"Connect 贪心连续推进"| C{"两棵树是否连通?"}
  M -->|"交替交换角色"| C
  C -->|"否"| S
  C -->|"是"| P["拼接两条子路径得到可行路径"]
```

先尝试把随机样本加到活动树。若成功扩展，才让另一棵树贪心逼近同一个新增点；连接成功需通过运动有效性检查，两侧角色失败后交换。图 5 的 CONNECT 不是只判断两个端点有效。

## 主要技术路线

- 原论文几何版本按固定最大步长扩展；把贪心 CONNECT 换成单步 EXTEND，则是不同的双树变体。
- 与 [RRT](./rrt.md) 一样需要状态空间、碰撞检测与运动约束处理（见该页「部署要补上的东西」）。
- §4 的概率完备性在其几何问题与可行路径等假设下成立，不是固定预算必成功。§5 的 PUMA 是机械臂模型规划，不是实机部署延迟。

## 工程实践与复用建议

- 分开记录精确解、近似解、超时。OMPL 的近似解路径不应直接当作已经满足任务终点。
- 固定状态空间和运动验证器，记录步长 `range` 及碰撞检查分辨率；路径出来后另做平滑、时间参数化及执行约束复核。

### 源码运行时序图

以下是 [OMPL 1.7.0 固定源码](https://github.com/ompl/ompl/blob/eabb4d0f825666e4553a2ec0ecb9c7a5a33637dd/src/ompl/geometric/planners/rrt/src/RRTConnect.cpp) 的几何分支，未运行。

```mermaid
sequenceDiagram
  participant S as solve
  participant T as growTree
  participant V as StateSpace / MotionValidator
  participant P as ProblemDefinition
  S->>T: 交替选择树，尝试向随机状态扩展
  T->>V: 按 range 插值，检查有方向的运动有效性
  T-->>S: Trapped / Advanced / Reached
  S->>T: 成功扩展后，另一棵树重复向新增点推进
  T-->>S: 抵达连接点或受阻
  S->>P: 树连通且起终点配对有效时提交精确路径
  S->>P: 未连通但有最佳近似状态时单独标记近似解
```

## 局限与风险

- 双向几何插值不能直接用来满足不可逆动力学；有速度、加速度或非完整约束时，需要可验证的状态扩展器或另选规划器。越过狭窄通道的耗时不保证优于单树。

## 关联页面

- [RRT](./rrt.md)、[RRT*](./rrt-star.md)、[Informed RRT*](./informed-rrt-star.md)
- [配置空间](../concepts/configuration-space.md)
- [OMPL](../entities/ompl.md)、[MoveIt 2](../entities/moveit2.md)
- [A*](./a-star.md)
- [路径规划五范式分类](../comparisons/robot-path-planning-five-paradigms-taxonomy.md)
- [RRT 家族选型对照](../comparisons/rrt-family-variants.md) — RRT / RRT-Connect / RRT* / Informed RRT* 并排对比

## 参考来源

- [Kuffner 与 LaValle 论文及现代实现核对记录](../../sources/papers/rrt-connect-kuffner-lavalle-icra-2000.md)

- [文章归档](../../sources/blogs/wechat_shenlan_rrt_rrt_star_explainer_2026-11-04.md)
- [OMPL 库节点（README 列出 RRT-Connect）](../entities/ompl.md)

## 推荐继续阅读

- <https://mp.weixin.qq.com/s/EeLwGT_pBUoEnIlsQObYdg>
