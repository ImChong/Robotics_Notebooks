# Efficient Reductions for Imitation Learning

- **类型：** paper
- **原文：** [论文 PDF](https://proceedings.mlr.press/v9/ross10a/ross10a.pdf)
- **核对范围：** 下载并核对作者 PDF（8 页）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `d7428c6ab7b6e467038932e103cf22eee16f126f7344b20870df4d544040fbd0`。

## 核心摘录（归纳）

1. 方法：Ross 和 Bagnell 区分固定专家状态上的监督误差与策略自身产生状态上的误差；论文给出高效模仿归约，连接后续 DAgger。
2. 指标与条件：看闭环损失与时域长度，不仅看独立帧的动作回归误差。
3. 使用边界：依赖对专家、任务损失及训练分布的假设；归约不是简单丢弃历史。

对 wiki 的映射：[顺序模仿的学习归约](../../wiki/entities/paper-sequential-reductions.md)。
