# Neural Networks for Machine Learning — Lecture 6（神经网络小批量优化）

> 来源归档（course）

- **讲授：** Geoffrey Hinton；讲义署有 Nitish Srivastava、Kevin Swersky；第 6e 节将 RMSProp 的实验线索归于 Tijmen Tieleman。
- **原文：** [多伦多大学课程 PDF，31 页](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf)
- **核对范围：** 通读第 6a–6e 节全部 31 页文字与公式。小批量比较和学习率见第 6a/6b 节，经典动量和前瞻梯度见第 6c 节，逐权重增益和 RMSProp 见第 6d/6e 节。
- **通读：** 已完成
- **入库日期：** 2026-12-12

## 对照读法

- 6a/6b：全批量、逐样本和小批量使用不同数量的样本估计梯度。批量矩阵运算可比逐样本高效，但梯度含采样噪声；降低学习率会同时抑制波动和减慢更新。
- 6c：普通动量以当前位置梯度修正上一时刻的速度；前瞻式动量先沿旧速度走一段再计算梯度。讲义使用存储实际参数变化量的记法，需和存储未乘当前学习率的梯度缓冲区区分。
- 6d/6e：RProp 的仅按梯度符号更新会丢掉不同小批量的相对梯度幅度；RMSProp 改为用近期平方梯度的指数滑动均值开方做逐坐标缩放。0.9 是讲义递推的示例衰减，未规定各框架的 `eps` 位置、中心化或动量默认值。
- 这是主讲人课程资料，不是 Robbins–Monro、Polyak 或 Nesterov 的历史论文全集，也不是机器人训练实验、框架版本或源码发布记录。

## 沉淀到 wiki

- [SGD](../../wiki/methods/sgd.md)、[SGD Momentum](../../wiki/methods/sgd-momentum.md)、[Nesterov Momentum](../../wiki/methods/nesterov-momentum.md)、[RMSProp](../../wiki/methods/rmsprop.md)
