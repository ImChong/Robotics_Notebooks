# OccAnyScene: Towards Unified Indoor-Outdoor 3D Occupancy Prediction

- **类型：** 论文原文
- **原文：** <https://arxiv.org/html/2608.08696v3>
- **通读：** 已完成
- **核对范围：** 正文 §§1–6、表 1–6、Fig. 5 及作者所述局限；官方仓库只用于核对发布入口。

## 原文核对

PFFA 按相机几何构造像素视锥查询；FPGC 把预测表面深度、视锥尺寸和每像素偏移用于构造多个高斯。默认每视锥 3 个高斯。DAv3 分训的室内/室外语义 mIoU 为 59.92% / 23.06%，联合训练为 59.51% / 22.87%；联合训练包含两域训练数据，不是未见域零样本。视锥方法无法覆盖相机视野间缝隙，论文在这些区域补充可学习空间查询。

对应[知识页](../../wiki/entities/paper-occanyscene.md)。
