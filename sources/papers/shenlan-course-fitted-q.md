# Tree-Based Batch Mode Reinforcement Learning

- **类型：** paper
- **原文：** [论文 PDF](https://jmlr.org/papers/volume6/ernst05a/ernst05a.pdf)
- **核对范围：** JMLR 6:503–556 全文 54 页，正文 §§1–6、附录 A–C；含 Extra-Trees 伪码、固定回归核收缩证明与五个仿真基准。
- **通读：** 已完成
- **版本指纹：** SHA-256 `ad7e51b742883a20b50df3c019d1ebe4a4ec6270a9e51366a3ab4036b24a6083`。

## 核心摘录（归纳）

1. 方法：将批量价值迭代改写为一系列监督回归；论文用树集成处理连续状态与不同的回归设置。
2. 指标与条件：以固定样本批比较回归器及策略性能；先核对数据支持的动作和终止定义。
3. 使用边界：不是 DQN 的神经网络与在线回放训练；分布外动作价值估计会误导取最大值。

对 wiki 的映射：[Fitted Q Iteration：批量 Q 回归](../../wiki/entities/paper-fitted-q.md)。

## 全文复核

用同一批转移从零 Q 开始每轮重新生成贝尔曼监督标签。固定归一化回归核的结论是收敛到经验算子固定点，不等于有限数据上的真实最优。Totally Randomized Trees 冻结树形而非叶值，Extra-Trees 不共享该严格保证。
