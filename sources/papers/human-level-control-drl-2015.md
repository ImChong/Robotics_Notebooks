# Human-level control through deep reinforcement learning

- **类型：** paper（Nature 518, 529–533，2015-02-26）
- **作者：** Volodymyr Mnih、Koray Kavukcuoglu、David Silver 等，完整署名见论文首页。
- **机构：** Google DeepMind。
- **原文：** [Nature 版本记录](https://doi.org/10.1038/nature14236) · [DeepMind 官方 PDF](https://deepmind-media.storage.googleapis.com/dqn/DQNNaturePaper.pdf)。
- **核对范围：** 2026-12-04 核对 DeepMind 发布的期刊版正文、Methods、算法 1 和附带 Extended Data；未将另外发布的 Supplementary Information 计入已读范围。
- **通读：** 已完成
- **配套源码：** [DeepMind DQN 3.0 仓库归档](../repos/deepmind-dqn-nature-2015.md)。

## 核心摘录与映射

1. Methods / Algorithm 1：独立目标网络只按周期同步，缓解估值本身随更新移动；训练误差另有裁剪。对 wiki 的映射：[方法](../../wiki/entities/paper-human-level-control-deep-reinforcement-learning.md#核心原理)。
2. Figure 3 / Extended Data Table 2：49 个游戏中 43 个超出此前 RL 方法，29 个超过随机—人类归一化的 75% 阈值，不能改写为 29 个超越人类。对 wiki 的映射：[评测与对比](../../wiki/entities/paper-human-level-control-deep-reinforcement-learning.md#评测与对比)。
3. 官方 Lua 仓库的启动器通过 AleWrap 驱动 ROM，公开实现限于指定学术用途。对 wiki 的映射：[源码运行时序](../../wiki/entities/paper-human-level-control-deep-reinforcement-learning.md#源码运行时序图)。
