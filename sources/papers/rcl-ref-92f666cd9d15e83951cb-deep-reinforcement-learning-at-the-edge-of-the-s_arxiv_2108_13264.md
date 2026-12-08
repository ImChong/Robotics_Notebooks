# Deep Reinforcement Learning at the Edge of the Statistical Precipice

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2108.13264v4>
- **PDF：** <https://arxiv.org/pdf/2108.13264v4>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2108.13264v4 正文第 1–6 节、社会影响声明、表 1 和附录 A.1–A.7

## 原文核对

- Atari 100k 每算法每游戏主实验为 100 次独立训练，再重采样比较少量运行时的偏差。附录 A.5 区分固定任务内重采样与任务也重采样，两者回答不同问题。图 A.17 中 SPR 的 3 次与 100 次运行的期望中位数差为 0.05，IQM 差为 0.006。
- 置信区间在任务内重采样运行。IQM 以跨任务分数的中间 50% 计算聚合。性能剖面和改进概率分别提供阈值分布与对比。
- 对应条目：[Deep Reinforcement Learning at the Edge of the Statistical Precipice](../../wiki/entities/paper-rcl-ref-92f666cd9d15e83951cb-deep-reinforcement-learning-at-the-edge-of-the-s.md)
- 源码运行入口：[google-research-rliable](../repos/google-research-rliable.md)。
