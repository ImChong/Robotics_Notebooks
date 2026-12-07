# Humanoid Occupancy: Enabling A Generalized Multimodal Occupancy Perception System on Humanoid Robots

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Humanoid Occupancy: Enabling A Generalized Multimodal Occupancy Perception System on Humanoid Robots
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/Humanoid_Occupancy__Generalized_Multimodal_Occupancy_Perception_System/Humanoid_Occupancy__Generalized_Multimodal_Occupancy_Perception_System.html>
- **分类：** 08_Navigation
- **arXiv：** <https://arxiv.org/abs/2507.20217>
- **入库日期：** 2026-07-10
- **一句话说明：** 人形技术快速演进，厂商推出各式异构视觉感知模块。在各种感知范式里，基于占据（occupancy）的表示被广泛认为特别适合人形——它同时提供丰富的语义与 3D 几何信息。本文提出 Humanoid Occupancy：一个通用的多模态占据感知系统，整合软硬件组件、数据采集设备与专用标注流水线。框架用多模态融合生成栅格化占据输出，编码占据状态 + 语义标签，从而为任务规划与导航等下游任务提供整体环境理解。针对人形特有挑战，克服运动学干扰与遮挡、建立有效传感器布局策略；并构建首个面向人形的全景占据数据集。网络融合多模态特征与时序信息以保证鲁棒感知，为标准化通用视觉模块奠定基础。
- **核对范围：** 2026-12-07，复核既有深读笔记并对读 arXiv:2507.20217 正文 §1–5，含 Fig. 3、5、7 及 Tables 2–5。
- **通读：** 已完成

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-humanoid-occupancy-enabling-a-generalized-multim](../../wiki/entities/paper-notebook-humanoid-occupancy-enabling-a-generalized-multim.md).

## 对 wiki 的映射

- [paper-notebook-humanoid-occupancy-enabling-a-generalized-multim](../../wiki/entities/paper-notebook-humanoid-occupancy-enabling-a-generalized-multim.md)
- 分类父节点：[paper-notebook-category-08-navigation](../../wiki/overview/paper-notebook-category-08-navigation.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/08_Navigation/Humanoid_Occupancy__Generalized_Multimodal_Occupancy_Perception_System/Humanoid_Occupancy__Generalized_Multimodal_Occupancy_Perception_System.html>
- 论文：<https://arxiv.org/abs/2507.20217>

## 本批核对

跨相机和 LiDAR 的可变形注意力引入畸变投影。180 个训练片段和 20 个验证片段的实验中，多模态 55.73 mIoU，高于仅相机 50.37 与仅 LiDAR 48.61，叠加多个历史帧可能因位姿误差降低性能。

- [论文页面](https://arxiv.org/abs/2507.20217v2)
- [论文 PDF](https://arxiv.org/pdf/2507.20217v2)
