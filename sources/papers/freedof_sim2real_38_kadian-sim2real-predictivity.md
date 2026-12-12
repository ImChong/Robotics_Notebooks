# Sim2Real predictivity: does evaluation in simulation predict real-world performance?

> 来源归档（paper / 自由度FreeDof Sim2Real 44 篇参考文献 [38/44]）

- **标题：** Sim2Real predictivity: does evaluation in simulation predict real-world performance?
- **类型：** paper
- **出处：** RA-L 2020
- **章节：** 监控与评测（[四条路线梳理](https://mp.weixin.qq.com/s/K_6MibGXWwh9OL9eSZxOMg)）
- **入库日期：** 2026-09-20
- **开源状态：** 待核实
- **一句话说明：** 系统研究仿真评测指标能否预测真机表现，为 benchmark 设计提供依据。
- **沉淀到 wiki：** [`wiki/entities/paper-kadian-sim2real-predictivity.md`](../../wiki/entities/paper-kadian-sim2real-predictivity.md)

## 核心摘录（归纳）

- 文内评测侧代表；呼应「离线指标与硬件表现脱钩」。
- 跨 sim/real 任务对比相关性；提出 predictivity 概念。

## 对 wiki 的映射

- [paper-kadian-sim2real-predictivity](../../wiki/entities/paper-kadian-sim2real-predictivity.md)
- [freedof-sim2real-44-papers-technology-map](../../wiki/overview/freedof-sim2real-44-papers-technology-map.md)
- [sim2real-four-routes-identifiability](../../wiki/comparisons/sim2real-four-routes-identifiability.md)

## 一手全文核对

- **固定原文：** <https://arxiv.org/pdf/1912.06321v2>
- **核对范围：** §III–V、表 I、图 5–7：真机配对、排序指标和碰撞设置。
- **通读：** 已完成

配对 PointGoal 导航的 CODA 设置调优后，仿真与真机的成功率 SRCC 从 0.18 到 0.844，SPL 排序相关从 0.603 到 0.875；不是成功率本身上涨，也非全任务校准。

工程边界：对候选策略用相同地图、起终点与成功定义；分开测较强碰撞停止约束及滑墙近似对排序的影响，有条件时用独立场景验证调参效果。

[对应节点](../../wiki/entities/paper-kadian-sim2real-predictivity.md)。
