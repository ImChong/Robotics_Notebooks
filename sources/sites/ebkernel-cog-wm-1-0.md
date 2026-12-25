# Cog-WM 1.0 技术报告

- **类型：** 官方技术报告
- **机构：** 具脑磐石（EBKernel Technologies）
- **项目页：** <https://www.ebkernel.com/research/cog-wm-1.0/>
- **正文：** <https://www.ebkernel.com/api/report?lang=zh>（公开 JSON 的 markdown 字段）
- **报告发布：** 2026-09-14（官网技术博客）
- **核验日期：** 2026-12-25
- **核对范围：** 公开网页及其 renderer 所加载的中文报告正文四章、架构/图片/表格/视频说明，关联两份 arXiv 原文；未取得报告外的原始演示轨迹/钉钉附件或代码权重。
- **通读：** 已完成
- **知识节点：** [EBKernel Cog-WM 路线](../../wiki/entities/ebkernel-cog-wm.md)

该报告以选择性目标调控、Graph-Voxel 时空记忆、隐空间多层级预测串联 Nav 和 Manip 两条路线；Nav 50% HM3D 子集 86.89% SR/48.35% SPL，S1 定性演示；Manip 报告较早版本 98.2/84.6/43.2%，与 PAVE v3 的 98.9/87.0/45.2% 不同，应保留各自训练、种子和协议。报告提出未来融合导航与操作，不意味着已用同一组权重完成不同本体、任务。

- [GLaM 原文归档](../papers/ebkernel_glam_arxiv_2609_14561.md)
- [PAVE 原文归档](../papers/ebkernel_pave_arxiv_2608_30378.md)
