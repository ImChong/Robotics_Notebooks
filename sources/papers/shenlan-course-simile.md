# Smooth Imitation Learning for Online Sequence Prediction

- **类型：** paper
- **原文：** [论文 PDF](https://proceedings.mlr.press/v48/le16.pdf)
- **核对范围：** ICML 2016 正文 §§1–7（9 页）与作者补充 A–B（7 页）；核对 Algorithm 1/2、稳定性假设和 Fig. 2–7。
- **通读：** 已完成
- **版本指纹：** SHA-256 `b4198862a8c0dcda7bc76a063699d287a214637f88ca0ada41a5b1f838d9b843`。

- **作者补充：** [ICML supplementary PDF](https://proceedings.mlr.press/v48/le16-supp.pdf)。

## 核心摘录（归纳）

1. 方法：在连续序列预测中把上一动作放入状态；在监督回归中加入平滑先验并迭代修正，区别于简单离线行为克隆。
2. 指标与条件：论文评估自动相机控制等序列任务；平滑性与跟随误差须分开。
3. 使用边界：不是任意机器人上的安全稳定性保证；过度平滑可能抹掉必要的快速修正。

对 wiki 的映射：[SIMILE：平滑的顺序模仿学习](../../wiki/entities/paper-simile.md)。

## 全文复核

虚拟训练标签混合相同时序上的预录专家动作与学习器动作，无需在线专家查询；输出插值为确定性连续动作，不是随机选策略。无时域长度依赖的界要求收缩条件；案例是广播摄像控制。
