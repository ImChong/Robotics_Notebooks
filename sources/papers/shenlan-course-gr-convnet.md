# Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1909.04810) · [arXiv 摘要](https://arxiv.org/abs/1909.04810)
- **核对范围：** arXiv v4 全文 9 页，§§I–VIII、图 1–5、表 I–V；核对图像划分、矩形阈值及 Baxter 实验，无另附技术附录。
- **通读：** 已完成
- **版本指纹：** SHA-256 `be4ab1ff7360a707e2300fb1348529015ce2e5db2691ae750a85377d69bf856d`。
- **作者仓入口：** [robotic-grasping 固定提交](https://github.com/skumra/robotic-grasping/tree/183c6f68c44c1c7ff0f07707e2db6fcfd6840d2d)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：生成式残差骨干直接回归抓取图；用两倍角的正余弦表达夹爪 180° 等价。
2. 指标与条件：Cornell/Jacquard 的图像矩形命中和真实抓取成功率分开；论文亦报告不同物体组的机器人实验。
3. 使用边界：图像分数并不保证三维可达或接触稳定；课程指定项目不是仓库官方实验的同义词。

对 wiki 的映射：[GR-ConvNet：生成式残差抓取预测](../../wiki/entities/paper-gr-convnet.md)。

- **运行时序核对：** [固定提交 183c6f6](https://github.com/skumra/robotic-grasping/tree/183c6f68c44c1c7ff0f07707e2db6fcfd6840d2d) 的 `run_grasp_generator.py；GraspGenerator.run/generate`；available 文件只表明产出候选，不确认机械臂到达、碰撞检查或抓取成功。

## 全文复核

支持 n 通道输入，RGB-D 只是配置之一。Cornell 按图像分割 97.7%，按物体划分 96.6%；Jacquard 94.6%。矩形命中要求 IoU 大于 0.25、角差小于 30°；Baxter 家用集 334/350，对抗集 93/100，不和图像命中混报。
