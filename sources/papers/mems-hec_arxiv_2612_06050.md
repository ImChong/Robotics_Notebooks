# MEMS-HEC：用日常运动做无标靶多相机手眼标定

- **原题：** Skip the Calibration Dance: Targetless Multi-Eye Hand-Eye Calibration from Routine Robot Motion
- **作者：** Baoshan Song、Yuxuan Zhou、Kiran Singh、Li-Ta Hsu、Matthew Giamou
- **机构：** 香港理工大学、武汉大学、麦克马斯特大学
- **来源：** [摘要](https://arxiv.org/abs/2612.06050v1) · [HTML](https://arxiv.org/html/2612.06050v1) · [PDF](https://arxiv.org/pdf/2612.06050v1)
- **发布时间：** 2026-12-03（arXiv v1）
- **入库日期：** 2026-12-06
- **核对范围：** 正文 §I–VI、三张表与定理 1；核对相对位姿及尺度分组、两阶段证书、秩与零空间、数据来源及初步实验。
- **通读：** 已完成
- **Wiki：** [MEMS-HEC](../../wiki/entities/paper-mems-hec.md)

## 入库核对

表 III：Gazebo、EuRoC、DROID AUTOLab 01 的平均旋转/平移误差分别为 0.495°/5.44 mm、0.366°/5.00 mm、1.321°/39.31 mm。对各数据集指标选更好的单尺度基线，平移误差分别低约 98%、72%、9%。同目标的局部解若达到全局最优，数值可一致；AUTOLab 01 的随机初始化局部求解 100 次中有 3 次停在严格次优的局部极小点。

退化片段不保证能从日常数据自动消除歧义；前端匹配、运动同步和 FK 的误差仍会影响估计。载体示例中的精确姿态秩诊断不是对实体人形完成标定的实验。未找到该论文独立项目页、公开实现或可直接运行的权重。
