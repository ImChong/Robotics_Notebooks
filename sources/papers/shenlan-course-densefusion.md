# DenseFusion: 6D Object Pose Estimation by Iterative Dense Fusion

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1901.04780) · [arXiv 摘要](https://arxiv.org/abs/1901.04780)
- **核对范围：** 下载并核对作者 PDF（11 页，v1）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `e04a4c884ee00ccbbc22470ab002717f1c98bfb089a02cfc195f200da200acef`。
- **作者仓入口：** [DenseFusion 固定提交](https://github.com/j96w/DenseFusion/tree/f7af2d99a38890183fe1c97d84f6bf1488a175f5)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：把颜色和几何在同一个像素位置融合，不把整个实例压成一个全局特征后再融合；最高置信候选经学得的残差更新，而不是必跑 ICP。
2. 指标与条件：LineMOD、YCB-Video 的位姿指标和真实机器人抓放是不同测试；先做实例分割再估姿。
3. 使用边界：深度空洞、遮挡和 RGB-D 未对齐会破坏输入；训练与物体模型条件不同于 FoundationPose。

对 wiki 的映射：[DenseFusion：像素与点云密集融合](../../wiki/entities/paper-densefusion.md)。
