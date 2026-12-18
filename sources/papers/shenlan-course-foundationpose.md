# FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2312.08344) · [arXiv 摘要](https://arxiv.org/abs/2312.08344)
- **核对范围：** arXiv v2 全文 15 页，正文 §§1–5 和附录 §§5.1–5.4；涵盖渲染、候选细化、评分、四设定、消融及部署限制。
- **通读：** 已完成
- **版本指纹：** SHA-256 `2f02b05d5c6ac8ca0b0828bce7d6ffeabfa1fea5f61934a5716acdb348fecebc`。
- **作者仓入口：** [FoundationPose 固定提交](https://github.com/NVlabs/FoundationPose/tree/a1b694b83e633c2cb6115b9063d940a687759392)。已核其公开 HEAD；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：共享渲染式比较、细化与评分结构；无 CAD 设定利用参考图像建立物体表示，并非无参考输入。跟踪从上一帧估计出发，初始化须比较多候选。
2. 指标与条件：论文分别测 model-based 与 model-free，以及检测和追踪；不同模式的频率不能互换。
3. 使用边界：遮挡丢跟踪时需重定位；运行前要校准深度、内参和物体系，不是开箱即用的抓取控制器。

对 wiki 的映射：[FoundationPose：新物体 6D 初始化与追踪](../../wiki/entities/paper-foundationpose.md)。

- **运行时序核对：** [固定提交 a1b694b](https://github.com/NVlabs/FoundationPose/tree/a1b694b83e633c2cb6115b9063d940a687759392) 的 `run_demo.py；estimater.py`；作者有 CAD 的示例，未检查硬件。有效深度点少于四个时走初始化的提前返回分支，不能当可靠姿态。

## 全文复核

无 CAD 分支通常使用 16 张带标定 RGB-D 参考并优化目标自己的神经场；共享位姿网络无需为每物体微调，不等于零参考。RTX 3090 单对象初始化约 1.3 s，成功初始化后的纯细化跟踪约 32 Hz。YCB-Video 的该设定用扰动过的真值框，不是开放场景自动检测结果。
