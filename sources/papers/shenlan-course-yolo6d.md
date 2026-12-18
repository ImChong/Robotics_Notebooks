# Real-Time Seamless Single Shot 6D Object Pose Prediction

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1711.08848) · [arXiv 摘要](https://arxiv.org/abs/1711.08848)
- **核对范围：** 下载并核对作者 PDF（16 页，v5）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `84521e209e1b3bdda33107a09836a98199544f934e90a97c6dea273541a3a406`。
- **作者仓入口：** [singleshotpose 固定提交](https://github.com/Microsoft/singleshotpose/tree/2c282619101f9f31666dd18b42393375bea1600f)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：网格输出投影关键点而非直接回归欧拉角；已知模型的三维角点与相机内参交给 PnP。
2. 指标与条件：作者在 LINEMOD/Occluded LINEMOD 报告位姿误差，文中 Titan X Pascal 上约 50 FPS 的口径不是机器人闭环频率。
3. 使用边界：需要已知实例的几何和有效对应，极度遮挡或对称物体会影响解的辨识。

对 wiki 的映射：[YOLO 6D：单次检测加 PnP](../../wiki/entities/paper-yolo6d.md)。
