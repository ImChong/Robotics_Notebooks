# LoNG: Learning Unified Humanoid Locomotion, Navigation, and Gaze

- **类型：** paper
- **作者或维护者：** Fan Yang、David Hoeller、Mitja Alge、Dylan Vogel、Julian Nubert、Nikita Rudin、Cesar Cadena、Marco Hutter
- **机构：** 苏黎世联邦理工学院 Robotic Systems Lab、Flexion Robotics
- **核对范围：** arXiv v1；论文训练目标、地形重投影、仿真及真机实验。重点核对已完成，完整正文与所需补充材料尚未全部逐节审阅。
- **通读：** 未完成
- **原文：** [摘要](https://arxiv.org/abs/2612.15247v1) · [PDF](https://arxiv.org/pdf/2612.15247v1) · [HTML](https://arxiv.org/html/2612.15247v1)

## 核心摘录

1. 深度帧按照头部姿态重投影为机器人坐标下的高度网格。短时程稳定和长时程到达由各自 critic 优化，回看先验鼓励头部关注之后将经过的区域，不需要参考人体动作或教师策略。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-long-humanoid-locomotion-navigation-gaze.md#核心原理)。
2. 障碍与迷宫仿真中，目标到达率为 80.9%；同奖励、共用时间尺度的对照最高 20.2%。真机是改装带两自由度颈部的 G1，演示含楼梯、避障以及超过 20 米的导航。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-long-humanoid-locomotion-navigation-gaze.md#评测与证据)。
3. 不能把真机演示计为与仿真同口径的成功率；标准头部固定的 G1 不具备相同的硬件接口。没有核实独立官方可运行代码。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-long-humanoid-locomotion-navigation-gaze.md#局限与风险)。
