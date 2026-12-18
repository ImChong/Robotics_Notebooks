# Asynchronous Methods for Deep Reinforcement Learning

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1602.01783) · [arXiv 摘要](https://arxiv.org/abs/1602.01783)
- **核对范围：** 下载并核对作者 PDF（19 页，v2）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `f56a70559364254c4d60d9b697e7345add402ae1de081075aaddc060c5cbe964`。

## 核心摘录（归纳）

1. 方法：不同 worker 采样降低相关性，不需要经验回放；A3C 以策略梯度和价值基线共同学习。
2. 指标与条件：论文包括 Atari、连续控制及 3D 游戏等，比较墙钟训练效率时要核对线程与硬件。
3. 使用边界：异步梯度可能滞后；与同步 A2C 的批更新节奏不同。

对 wiki 的映射：[A3C：异步优势 Actor–Critic](../../wiki/entities/paper-a3c.md)。
