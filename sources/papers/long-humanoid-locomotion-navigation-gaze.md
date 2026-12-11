# LoNG: Learning Unified Humanoid Locomotion, Navigation, and Gaze

- **类型：** paper
- **作者或维护者：** Fan Yang、David Hoeller、Mitja Alge、Dylan Vogel、Julian Nubert、Nikita Rudin、Cesar Cadena、Marco Hutter
- **机构：** 苏黎世联邦理工学院 Robotic Systems Lab、Flexion Robotics
- **核对范围：** arXiv v1 正文 §§I–VI、补充材料 §§S1–S10，核对关键公式及表 III、S1、S9。
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2612.15247v1) · [PDF](https://arxiv.org/pdf/2612.15247v1) · [HTML](https://arxiv.org/html/2612.15247v1)

- **项目与演示：** [作者项目页](https://long-humanoid.github.io/) · [网页证据与公开范围](../sites/long-humanoid-project.md)

## 核心摘录

1. 深度帧按照头部姿态重投影为机器人坐标下的高度网格。短时程稳定和长时程到达由各自 critic 优化，回看先验鼓励头部关注之后将经过的区域，不需要参考人体动作或教师策略。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-long-humanoid-locomotion-navigation-gaze.md#核心原理)。
2. 障碍与迷宫仿真中，目标到达率为 80.9%；同奖励、共用时间尺度的对照最高 20.2%。真机是改装带两自由度颈部的 G1，演示含楼梯、避障以及超过 20 米的导航；表 S9 在三处场景记录了 77/85 次目标位姿到达，四次停滞、四次急停。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-long-humanoid-locomotion-navigation-gaze.md#评测与证据)。
3. 真机表 S9 无仿真采用的统一时限，77/85 不能与仿真到达率直接横比；标准头部固定的 G1 不具备相同的硬件接口。没有核实独立官方可运行代码。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-long-humanoid-locomotion-navigation-gaze.md#局限与风险)。
