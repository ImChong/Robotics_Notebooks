# DenseFusion: 6D Object Pose Estimation by Iterative Dense Fusion

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1901.04780) · [arXiv 摘要](https://arxiv.org/abs/1901.04780)
- **核对范围：** arXiv v1 全文 11 页，正文 §§1–5，补充 §§6.1–6.3；核对密集融合、迭代精化、YCB-Video、LineMOD、遮挡和 Toyota HSR 实验。
- **通读：** 已完成
- **版本指纹：** SHA-256 `e04a4c884ee00ccbbc22470ab002717f1c98bfb089a02cfc195f200da200acef`。
- **作者仓入口：** [DenseFusion 固定提交](https://github.com/j96w/DenseFusion/tree/f7af2d99a38890183fe1c97d84f6bf1488a175f5)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：把颜色和几何在同一个像素位置融合，不把整个实例压成一个全局特征后再融合；最高置信候选经学得的残差更新，而不是必跑 ICP。
2. 指标与条件：LineMOD、YCB-Video 的位姿指标和真实机器人清台抓取是不同测试；先做实例分割再估姿。
3. 使用边界：深度空洞、遮挡和 RGB-D 未对齐会破坏输入；训练与物体模型条件不同于 FoundationPose。

对 wiki 的映射：[DenseFusion：像素与点云密集融合](../../wiki/entities/paper-densefusion.md)。

- **运行时序核对：** [固定提交 f7af2d9](https://github.com/j96w/DenseFusion/tree/f7af2d99a38890183fe1c97d84f6bf1488a175f5) 的 `tools/eval_ycb.py；lib/network.py`；这是 YCB 离线评测，未调用真实抓手。

## 全文复核

同掩码的表 1 比较中，精化使 YCB-Video 的 ADD-S 小于 2 cm 的比例由 93.2% 到 96.8%；AUC 从 93.0 到 93.1。作者在 Toyota HSR 上对五个已知物体各尝试 12 次清台抓取，成功率为 73%，没有单报验证放置效果。
