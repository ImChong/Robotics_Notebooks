# RoboPoint: A Vision-Language Model for Spatial Affordance Prediction for Robotics

- **类型：** 论文原文
- **原文：** <https://arxiv.org/html/2406.10721v1>
- **通读：** 已完成
- **核对范围：** 正文 §§1–6 的合成训练数据、像素命中比较、操作/导航/AR，以及附录的标注与数据示例。

## 原文核对

训练用可程序生成的关系化目标与空闲区域点标注，并混入真实图像 VQA 和物体标注。表 2 评估预测 2D 点落在真值掩码的比例，RoboRefIt 49.82%、Where2Place 46.77%、未见关系子集 44.48%。台面操作 3 个环境、7 项任务、每项 10 次；2D 点须借助深度反投影、末端偏移和运动规划才能执行。输出点数不可控，不提供置信度。

对应[知识页](../../wiki/entities/paper-robopoint.md)。
