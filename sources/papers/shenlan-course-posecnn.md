# PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation in Cluttered Scenes

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1711.00199) · [arXiv 摘要](https://arxiv.org/abs/1711.00199)
- **核对范围：** arXiv v3 全文 10 页，正文 I–VI；核对中心编码与 Hough 投票、RoI 四元数、ShapeMatch-Loss、YCB-Video 标注、表 II/III 和局限。
- **通读：** 已完成
- **版本指纹：** SHA-256 `d19a33a45655a713e8028f6be0538fcbf7f7365a80e12dbc68e1f651b639b421`。

## 核心摘录（归纳）

1. 方法：每像素预测指向中心的单位方向并投票，再估中心深度；旋转分支对物体区域回归四元数。ShapeMatch-Loss 不因对称等价姿态误罚。
2. 指标与条件：YCB-Video 和 OccludedLINEMOD；RGB 主干结果与使用深度 ICP 的结果分别比较。
3. 使用边界：已知实例设定：不要把对已知网格的评测写成对未见物体的泛化；物体坐标系和对称性随数据集定义。

对 wiki 的映射：[PoseCNN：遮挡场景中的物体位姿](../../wiki/entities/paper-posecnn.md)。

## 全文复核

语义头输出每像素类别，实例是在同类方向投票后用中心峰和 NMS 分开，不是独立实例掩码分支。表 II 的全类 ADD／ADD-S AUC 从 RGB 的 53.7／75.9 提升到加入深度 ICP 的 79.3／93.0；AUC 距离上限为 10 cm。
