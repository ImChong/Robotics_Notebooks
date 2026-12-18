# Efficient Reductions for Imitation Learning

- **类型：** paper
- **原文：** [论文 PDF](https://proceedings.mlr.press/v9/ross10a/ross10a.pdf)
- **核对范围：** AISTATS 2010 正文 §§1–6（8 页）及作者补充（3 页）；核对定理 2.1/3.1/4.1、算法 3.1/4.1–4.3、图 2–4 与三状态反例。
- **通读：** 已完成
- **版本指纹：** SHA-256 `d7428c6ab7b6e467038932e103cf22eee16f126f7344b20870df4d544040fbd0`。

- **作者补充：** [AISTATS supplementary PDF](https://proceedings.mlr.press/v9/ross10a/ross10aSupple.pdf)。

## 核心摘录（归纳）

1. 方法：Ross 和 Bagnell 区分固定专家状态上的监督误差与策略自身产生状态上的误差；论文给出高效模仿归约，连接后续 DAgger。
2. 指标与条件：看闭环损失与时域长度，不仅看独立帧的动作回归误差。
3. 使用边界：依赖对专家、任务损失及训练分布的假设；归约不是简单丢弃历史。

对 wiki 的映射：[顺序模仿的学习归约](../../wiki/entities/paper-sequential-reductions.md)。

## 全文复核

Forward Training 按时间步训练不同子策略。SMILe 在训练期逐步撤走专家直接执行但仍向专家取标签，部署重归一化移除专家。行为克隆的二次时域界是最坏情形，近线性上界依赖恢复成本假设。实验是两个视频游戏，不是真机。
