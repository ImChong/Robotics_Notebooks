# Touch-AoE：从第一视角联合预测手部几何与相对触觉 · 官方源码与发布核对

- **原文：** <https://github.com/ant-research/Touch-AoE>
- **通读：** 已完成
- **核对范围：** 官方README、实际入口、相关模型/数据或硬件/采集模块、许可与发布边界；非完整环境运行。
- **项目页：** <https://ant-research.github.io/Touch-AoE/>

实际发布 FeelFormer-Base，固定 3ee9cfa；CLI `touch-aoe-infer` 读取视频、内参、checkpoint与外部MANO v1.2，历史不足以mask填充，默认batch4，CPU可用FP32。输出NPZ joints/vertices米、anchors/endpoints/field、contact sigmoid、intensity相对响应；`touch-aoe-visualize`需内参投影。HF 24bc48a非gated，GT约186GB、100h伪标注62.4GB/28,047 clips/10,726,364 frames，另1h 0.6GB；原视频另取。代码根无LICENSE，vendor V-JEPA MIT不代表整体；HF自定义数据许可允许署名商用但不授予代码/权重，MANO/HumanCOIN等另受许可，HumanCOIN非商用。

几何/触觉GT分轨，响应非牛顿/绝对压力；低光、模糊、手部错位时掌图仍可能看似合理。原论文2,000小时不等于公开100小时；公开推理非完整训练/评估代码，未下载权重或真机运行。

- [关联论文节点](../../wiki/entities/paper-touch-aoe.md)
