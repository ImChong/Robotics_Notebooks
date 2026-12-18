# Tree-Based Batch Mode Reinforcement Learning

- **类型：** paper
- **原文：** [论文 PDF](https://jmlr.org/papers/volume6/ernst05a/ernst05a.pdf)
- **核对范围：** 下载并核对作者 PDF（54 页）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `ad7e51b742883a20b50df3c019d1ebe4a4ec6270a9e51366a3ab4036b24a6083`。

## 核心摘录（归纳）

1. 方法：将批量价值迭代改写为一系列监督回归；论文用树集成处理连续状态与不同的回归设置。
2. 指标与条件：以固定样本批比较回归器及策略性能；先核对数据支持的动作和终止定义。
3. 使用边界：不是 DQN 的神经网络与在线回放训练；分布外动作价值估计会误导取最大值。

对 wiki 的映射：[Fitted Q Iteration：批量 Q 回归](../../wiki/entities/paper-fitted-q.md)。
