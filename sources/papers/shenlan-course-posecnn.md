# PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation in Cluttered Scenes

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1711.00199) · [arXiv 摘要](https://arxiv.org/abs/1711.00199)
- **核对范围：** 下载并核对作者 PDF（10 页，v3）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `d19a33a45655a713e8028f6be0538fcbf7f7365a80e12dbc68e1f651b639b421`。

## 核心摘录（归纳）

1. 方法：每像素预测指向中心的单位方向并投票，再估中心深度；旋转分支对物体区域回归四元数。ShapeMatch-Loss 不因对称等价姿态误罚。
2. 指标与条件：YCB-Video 和 OccludedLINEMOD；RGB 主干结果与使用深度 ICP 的结果分别比较。
3. 使用边界：已知实例设定：不要把对已知网格的评测写成对未见物体的泛化；物体坐标系和对称性随数据集定义。

对 wiki 的映射：[PoseCNN：遮挡场景中的物体位姿](../../wiki/entities/paper-posecnn.md)。
