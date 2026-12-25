# Cog-WM Nav 1.1：概念认知地图机制驱动的无预建图开放词汇与描述实例导航系统

- **类型：** 官方技术报告
- **机构：** 具脑磐石（EBKernel Technologies）
- **项目页：** <https://www.ebkernel.com/research/cog-wm-nav-1.1/>
- **正文：** <https://www.ebkernel.com/research/cog-wm-nav-1.1/article.md>
- **报告发布：** 2026-12-14（官网技术博客）
- **核验日期：** 2026-12-25
- **核对范围：** 121行公开 Markdown 四章正文、图1与表1、两段视频文字说明。无可获取独立论文或该配置的源码/权重、原始评测轨迹；未重跑。
- **通读：** 已完成
- **知识节点：** [EBKernel Cog-WM 路线](../../wiki/entities/ebkernel-cog-wm.md)

由 Nav1.0 的 Graph-Voxel 空间索引增加 Text-Topo 物体/地点/视点与关系图；依语义相关性、可能新观测、可达性与路程代价评估候选，并核对当前观测再停止。报告 HM3D v0.2 OVON Unseen 50.36% SR、18.24% SPL；TextNav 48.31% SR、17.01% SPL。BSC-Nav 40.20/32.50、44.90/32.50，后者按报告使用预建图，比较口径不同；SR 相对提高25.27%和7.59%，SPL 降低14.26和15.49个百分点，不足以归因到 Text-Topo 单独效应。

- [GLaM 论文](../papers/ebkernel_glam_arxiv_2609_14561.md)
