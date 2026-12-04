# World Tracing: Generative Pixel-Aligned Geometry Beyond the Visible

- **类型：** 论文，arXiv v1（2026-06-11）；作者项目页标注 NeurIPS 2026 Spotlight
- **作者：** Hao Zhang、Mohamed El Banani、Jen-Hao Cheng、Paul Zhang、Yi Hua、Ben Mildenhall、Christoph Lassner、Narendra Ahuja、Gengshan Yang
- **机构：** World Labs、伊利诺伊大学厄巴纳-香槟分校（UIUC）
- **原文：** [arXiv v1](https://arxiv.org/abs/2606.13652v1) · [HTML（含附录）](https://arxiv.org/html/2606.13652v1) · [PDF](https://arxiv.org/pdf/2606.13652v1)
- **PDF SHA-256：** `77597867040ef400d689e3fb86444f6ca7815458b00777e0525399f333a28c90`
- **项目页：** [作者项目页](https://haoz19.github.io/world-tracing-page/) · [发布核验](../sites/world-tracing.md) · [源码核验](../repos/world-tracing.md)
- **通读：** 已完成
- **核对范围：** v1 PDF 共 26 页，正文 §1–6、表 1–4、附录 A–F（坐标归一化、训练、数据评测、层覆盖率、真实场景深度、失效条件）。

## 原文证据索引

- §3、附录 A–B：从输入像素发出相机射线，以固定层数保存相机坐标 XYZ；深度剥离得监督，缺少交点则沿层重复上一有效点。混合噪声课程训练坐标端点；时域注意力只用于视频变体。
- 表 1–2、附录 C：物体全几何测试为 100 样本，随机方法看 8 个种子的最优结果。场景 3D-FRONT 留出 50 帧报告尺度和平移对齐后的质量；单层方法没有 All-L 指标。
- 表 3–4：动态变体在三组平均倒角平方距离领先，但在 ActionBench 不如 ActionMesh；噪声混合的全层 CD-L2 0.024，低于标准方案 0.027、平台化方案 0.031。
- §5 与附录 E–F：TRELLIS.2 混合方案不微调网格生成器；场景编辑和新视角视频是下游组合，不是多层点图自身的输出。真实深度表只测首层，不能外推遮挡结构质量；有限层数、反光/无纹理区域、迭代推理与长期身份跟踪仍有限。

- **沉淀到 wiki：** [World Tracing](../../wiki/entities/paper-world-tracing.md)
