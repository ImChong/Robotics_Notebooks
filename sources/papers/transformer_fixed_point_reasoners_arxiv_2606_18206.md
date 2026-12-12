# Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers

- **原文：** [arXiv:2606.18206v1](https://arxiv.org/abs/2606.18206v1) · [PDF](https://arxiv.org/pdf/2606.18206v1)
- **通读：** 已完成
- **范围：** arXiv v1；核对架构、评测与适用边界，重点是§3.5 固定点推理、表 1 与 §4.3 自适应步数。
- **研究团队：** Liquid AI、ETH Zürich 等。
- **发布核查：** [作者发布快照](https://github.com/nilskiKonjIzDunava/fprm/tree/b291252387b2656d7a7bc2719d9317e6d812b283)。

## 核对记录

- 方法：同一模块多次更新隐藏状态，用预归一化与残差缩放稳定多步传播，允许状态足够接近固定点时结束迭代。
- 实验：表 1 的 7M FPRM 在 Sudoku-Extreme、Maze-Hard 分别 94.2%、87.0%（pass@1），在 ARC-AGI-1/2 为 47.5%/6.2%（pass@2）；不是统一口径的平均分。
- 口径：工程上仍需最大步数和耗时约束。结果来自数独、迷宫、状态追踪与 ARC 等特定任务，未验证通用语言生成或机器人任务。
