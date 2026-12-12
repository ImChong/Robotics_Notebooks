# PRIMO（arXiv:2609.23610）

> 来源归档（paper）

- **标题：** PRIMO: Prior-Informed Odometry from Human-Motion Tracking for Humanoid Robots
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.23610>
- **PDF：** <https://arxiv.org/pdf/2609.23610>
- **入库日期：** 2026-09-28
- **一句话说明：** 跟踪大量重定向人体动作扩分布；物理与对称先验约束速度/旋转预测。

## 历史开源状态

- **待发布**（步骤 2.5 核查，2026-09-28）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)
2. **机制：** Human-motion tracking data + physics/symmetry priors on odometry.

**对 wiki 的映射**

- [paper-primo-human-motion-odometry](../../wiki/entities/paper-primo-human-motion-odometry.md)

论文 v1 首页给出 <https://github.com/Agibot-Spatial-Intelligence/PRIMO>；是否具备全文配套训练产物不能仅从链接推定。

## 官方全文核对

- **固定原文：** <https://arxiv.org/pdf/2609.23610v1>
- **核对范围：** §II–IV、表 I–IV、图 3–5 与结论。
- **通读：** 已完成

表 I 的 Real-Walk 为 22 条真机轨迹，Real-Dynamic 为 10 条；PRIMO 的 1 m 相对位移误差为 0.058 m 和 0.131 m，绝对误差另列，真机只用于测试。

工程读法：回放不只读取 BVH，而是冻结跟踪器驱动模拟机器生成关节和 IMU 流。按策略 A/B 与动态动作分组，并在相同参考、初始化与对齐下比里程计。
