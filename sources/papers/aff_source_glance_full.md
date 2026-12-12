# GLANCE: Intermediate Connectors and Geometric Priors for Language-Guided Affordance Segmentation on Unseen Object Categories / 用中间连接器与几何先验做语言引导的未见类别可供性分割

> 一手资料核对，保留链接与结论，不转存出版社正文。

- **原始链接：** <https://openaccess.thecvf.com/content/ICCV2025/papers/Li_Intermediate_Connectors_and_Geometric_Priors_for_Language-Guided_Affordance_Segmentation_on_ICCV_2025_paper.pdf>（PDF SHA-256：`8ac379d51d2b25ca956e2d9673a89a1ec90b54920a750b9ef02adeb63ebecc45`）
- **补充链接：** <https://openaccess.thecvf.com/content/ICCV2025/supplemental/Li_Intermediate_Connectors_and_ICCV_2025_supplemental.pdf>（PDF SHA-256：`e69025902222acdd69cdb10039a3d0d65ae942a41395659a02c92a7888642dfd`）
- **通读：** 已完成
- **核对范围：** ICCV 2025 正文 10 页、补充材料 2 页及主文表 1–4。
- **核对日期：** 2026-12-12。
- **沉淀：** [独立论文节点](../../wiki/entities/paper-aff-glance-intermediate-connectors-and-geometric-priors-for.md)。

## 方法、评测与边界

- CMC 让冻结的点云分支和语言分支之间交换特征。GAQG 从渲染的多视角区域取得几何候选，通过视图内与跨视图一致性筛选，并把候选映射至三维；掩膜解码结合查询与输入问题给出逐点定位。
- LASO 表 1：Seen mIoU 23.3，GEAL 为 22.0；Unseen mIoU 18.7，GEAL 为 16.7。在 Unseen 的 SIM 上为 0.532 对 0.567，并非所有指标均领先。
- 未见类别设置并非无条件开放世界；三维掩膜也不是自动通过碰撞检查的机器人动作。

## 可复现边界

作者公开快照 README 未给完整复现说明；当前训练入口实际实例化 get_PointRefer，get_PointSAM 被注释，不把这些文件等同于论文完整组件或已跑通代码。 源码或项目入口：<https://github.com/Monoxide-Chen/GLANCE/tree/687285898c73b71cbe09f32c62ecf7206d161e0a>。
