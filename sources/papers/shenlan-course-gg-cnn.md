# Closing the Loop for Robotic Grasping: A Real-time, Generative Grasp Synthesis Approach

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1804.05172) · [arXiv 摘要](https://arxiv.org/abs/1804.05172)
- **核对范围：** arXiv v2 全文 10 页，§§I–VII、图 1–8、表 I–II；核对硬件、三类取物试验及闭环控制，无另附技术附录。
- **通读：** 已完成
- **版本指纹：** SHA-256 `35e28b828495b931f1c3ca451ad64f875535e701b355516cb6231b0e617cf6fc`。
- **作者仓入口：** [ggcnn 固定提交](https://github.com/dougsm/ggcnn/tree/0c50aa7600e8a30d44c5c85cebd6e3394a81f30e)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：不对候选矩形逐个打分；生成密集的夹爪抓取图，利用最新腕部观测改动作。
2. 指标与条件：论文报告未见对抗形状物体集 83%、家用物体集 88%、动态杂乱条件 81%；各自是作者设定，不与 Cornell 图像准确率直接对比。
3. 使用边界：平面夹爪先验不覆盖任意空间进给角；深度阴影及夹爪碰撞仍需独立检查。

对 wiki 的映射：[GG-CNN：生成式平面抓取与闭环](../../wiki/entities/paper-gg-cnn.md)。

- **运行时序核对：** [固定提交 0c50aa7](https://github.com/dougsm/ggcnn/tree/0c50aa7600e8a30d44c5c85cebd6e3394a81f30e) 的 `eval_ggcnn.py；models/common.py`；此路径只评离线图片，不等于论文技术中的腕部 PBVS；周期不可套用。

## 全文复核

动态移动条件下，对抗形状 66/80、家用物体 106/120；动态杂乱 76/94。6 ms 网络、19 ms 管线及约 50 Hz 能力与试验深度输入 30 Hz 区分；末端接近目标约 70 mm 后不再更新抓取目标。
