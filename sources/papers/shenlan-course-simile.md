# Smooth Imitation Learning for Online Sequence Prediction

- **类型：** paper
- **原文：** [论文 PDF](https://proceedings.mlr.press/v48/le16.pdf)
- **核对范围：** 下载并核对作者 PDF（9 页）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `b4198862a8c0dcda7bc76a063699d287a214637f88ca0ada41a5b1f838d9b843`。

## 核心摘录（归纳）

1. 方法：在连续序列预测中把上一动作放入状态；在监督回归中加入平滑先验并迭代修正，区别于简单离线行为克隆。
2. 指标与条件：论文评估自动相机控制等序列任务；平滑性与跟随误差须分开。
3. 使用边界：不是任意机器人上的安全稳定性保证；过度平滑可能抹掉必要的快速修正。

对 wiki 的映射：[SIMILE：平滑的顺序模仿学习](../../wiki/entities/paper-simile.md)。
