# VIStream: Visual-Inertial Fusion with Streaming 3D Model for Robust Tracking and Dense Reconstruction

- **类型：** 论文预印本
- **作者：** Yuantai Zhang、Artem Voronov、Hongjia Zhai、Xingxing Zuo（通讯作者，见官方项目页及代码 README）
- **机构：** 穆罕默德·本·扎耶德人工智能大学（Mohamed bin Zayed University of Artificial Intelligence，MBZUAI），四位作者均署该单位
- **版本：** arXiv:2612.04142v1，2026-12-02
- **原文：** [arXiv 版本记录](https://arxiv.org/abs/2612.04142) · [v1 PDF](https://arxiv.org/pdf/2612.04142v1)
- **项目页：** [VIStream](../sites/vistream-mbzuai.md)
- **代码：** [RCL-Robotics/VIStream](../repos/vistream-mbzuai.md)
- **核对范围：** v1 主文 §§1–9，含图 1–18、表 1–16，以及原文所引 RSS 2026 前序论文。项目页的 Supplementary 按钮无可用链接，主文提到的 S1 证明、逐序列附表和补充地图处理说明未核到独立文件；公开仓库另有论文地图导出和评分入口。
- **通读：** 已完成

## 原文要点

- §§3–4、式 (9)–(21)：短窗中的预测点用源像素重投影，与 IMU 预积分共同恢复尺度、初速度和重力方向。RANSAC 筛点后以区域尺度细化初值，避免用跨帧稀疏匹配来构造初始化残差。
- §§5–6、式 (28)–(34)：滑窗中的模型重投影、深度、位移因子同视觉和惯性残差联合求解。共享相似变换补偿模型参考系漂移，逐帧深度尺度由稀疏地标约束。缩放深度后，按优化位姿反投影并累积到全局点云。
- §§7–9：EuRoC 和 TUM-VI 用于初始化对照，Oxford Spires、KITTI-360 和 UMA-VI 用于在线跟踪评测。Oxford Spires 用地面激光扫描评地图，图 17–18 展示四足机载运行。模型预测局部一致性和运动激励仍影响结果。
- §1、§4 引用的前序工作为 [Efficient Feature-Free Initialization for Monocular Visual-Inertial Systems Using a Feed-Forward 3D Model](https://doi.org/10.15607/RSS.2026.XXII.047)，RSS 2026（[会议全文](https://www.roboticsproceedings.org/rss22/p047.pdf) · [前序预印本 arXiv:2605.17327](https://arxiv.org/abs/2605.17327) · [独立源码](https://github.com/Yuantai-Z/FF-VIO-Init)）。

## 对 wiki 的映射

- [VIStream（MBZUAI）论文实体](../../wiki/entities/paper-vistream-mbzuai.md)
