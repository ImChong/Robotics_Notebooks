# FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2312.08344) · [arXiv 摘要](https://arxiv.org/abs/2312.08344)
- **核对范围：** 下载并核对作者 PDF（15 页，v2）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `2f02b05d5c6ac8ca0b0828bce7d6ffeabfa1fea5f61934a5716acdb348fecebc`。
- **作者仓入口：** [FoundationPose 固定提交](https://github.com/NVlabs/FoundationPose/tree/a1b694b83e633c2cb6115b9063d940a687759392)。已核其公开 HEAD；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：共享渲染式比较、细化与评分结构；无 CAD 设定利用参考图像建立物体表示，并非无参考输入。跟踪从上一帧估计出发，初始化须比较多候选。
2. 指标与条件：论文分别测 model-based 与 model-free，以及检测和追踪；不同模式的频率不能互换。
3. 使用边界：遮挡丢跟踪时需重定位；运行前要校准深度、内参和物体系，不是开箱即用的抓取控制器。

对 wiki 的映射：[FoundationPose：新物体 6D 初始化与追踪](../../wiki/entities/paper-foundationpose.md)。
