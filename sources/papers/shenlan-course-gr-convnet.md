# Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1909.04810) · [arXiv 摘要](https://arxiv.org/abs/1909.04810)
- **核对范围：** 下载并核对作者 PDF（9 页，v4）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `be4ab1ff7360a707e2300fb1348529015ce2e5db2691ae750a85377d69bf856d`。
- **作者仓入口：** [robotic-grasping 固定提交](https://github.com/skumra/robotic-grasping/tree/183c6f68c44c1c7ff0f07707e2db6fcfd6840d2d)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：生成式残差骨干直接回归抓取图；用两倍角的正余弦表达夹爪 180° 等价。
2. 指标与条件：Cornell/Jacquard 的图像矩形命中和真实抓取成功率分开；论文亦报告不同物体组的机器人实验。
3. 使用边界：图像分数并不保证三维可达或接触稳定；课程指定项目不是仓库官方实验的同义词。

对 wiki 的映射：[GR-ConvNet：生成式残差抓取预测](../../wiki/entities/paper-gr-convnet.md)。
