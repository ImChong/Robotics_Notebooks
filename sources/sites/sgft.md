# SGFT：仿真价值引导真机微调 官方项目页

- **原文：** https://weirdlabuw.github.io/sgft/
- **论文：** https://arxiv.org/abs/2502.02705v1
- **代码：** https://github.com/WEIRDLabUW/sgft
- **核对范围：** 项目页正文、开放链接、图注和演示说明；不声称观看全部视频。
- **通读：** 已完成
- **核对日期：** 2026-12-29
- **开放边界：** 官方 MIT 代码只演示 DMC sim-to-sim TD-MPC2；不是论文真实FR3的完整源码，SAC真机版本及具体权重未见发布。代码默认配置 horizon=3；论文 MPC 实验 H=4，不可将配置直接当作复现实验。实际奖励依赖对象姿态或位置，不是从任意原始RGB直接学奖励。
- [论文](../papers/sgft.md) · [仓库](../repos/sgft.md) · [详情](../../wiki/entities/paper-sgft.md)
