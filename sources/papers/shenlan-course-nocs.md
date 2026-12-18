# Normalized Object Coordinate Space for Category-Level 6D Object Pose and Size Estimation

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/1901.02970) · [arXiv 摘要](https://arxiv.org/abs/1901.02970)
- **核对范围：** arXiv v2 全文 12 页，正文 §§1–7、附录 A–D；核对类别规范坐标、掩码与对称损失、Umeyama/RANSAC、消融与失败例。
- **通读：** 已完成
- **版本指纹：** SHA-256 `d99c86f41430df0e41c7375cd4bf561405bed1d971303f39ffc2c11e21053931`。
- **作者仓入口：** [NOCS_CVPR2019 固定提交](https://github.com/hughw19/NOCS_CVPR2019/tree/dd58dbf68feede04c3d7bbafeb9212af1a43422f)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：用类别规范坐标建立实例间共享的几何对应；推理不要求测试实例 CAD，深度为对齐提供尺度。
2. 指标与条件：CAMERA 真实背景合成场景与 REAL 数据分开评测；观察 3D IoU 和旋转、平移阈值。
3. 使用边界：类别已知不等于开放类别；对称类和遮挡需求显式处理；与实例级 YOLO 6D 的资产假设不同。

对 wiki 的映射：[NOCS：类别级物体位姿与尺寸](../../wiki/entities/paper-nocs.md)。

## 全文复核

网络用 RGB 预测规范坐标与掩码；测得的深度在后段做 Umeyama/RANSAC 相似变换并恢复度量尺度。CAMERA 用真实背景合成前景；REAL275 是 2,750 张真实帧而不是抓取回合。类别已见不等于开放类别。
