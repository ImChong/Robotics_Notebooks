# Object Motion Guided Human Motion Synthesis（OMOMO）

- **作者：** Jiaman Li、Jiajun Wu、C. Karen Liu
- **出处：** ACM Transactions on Graphics 42(6)，SIGGRAPH Asia 2023
- **原文：** <https://arxiv.org/abs/2309.16237v1>
- **项目页：** <https://lijiaman.github.io/projects/omomo/>
- **源码：** <https://github.com/lijiaman/omomo_release>
- **核对范围：** 2026-12-07，论文 v1 正文 §1–7、图 2–10 与表 1–4，重点核对条件扩散、接触约束、动捕数据处理、未见对象拆分、感知评估和手部建模局限。项目页公开数据、代码及模型链接。
- **通读：** 已完成

## 原文要点

- 输入是带三维几何的物体轨迹。两阶段扩散先预测手部位置和修正接触，再用手部轨迹生成全身运动。
- 数据用 12 台 Vicon 相机以 120 FPS 同时捕获物体和人体，覆盖 17 位参与者及 15 种物体。论文实验按受试者拆分，并另测 5 种训练未见物体。
- 表 4 中，用真值手轨迹替代预测，未见物体的 MPJPE 从 13.06 cm 降至 7.73 cm，接触 F1 从 0.61 升至 0.67。该消融说明手部条件质量相当重要，且接触指标衡量的是几何关系。

## 对 wiki 的映射

- [OMOMO 数据集](../../wiki/entities/omomo-dataset.md)
- [官方实现归档](../repos/omomo_release.md)
