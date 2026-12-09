# FoundationGeo｜单目米制几何的空间像素级场学习

- **标题：** FoundationGeo: Learning Spatial Pixel-Wise Fields for Monocular Metric Geometry
- **作者：** Muxin Liu、Xiaoyang Lyu、Tianhe Ren、Peng Dai、Xiaoshan Wu、Zhiyue Zhang、Jiaqi Zhang、Jiehong Lin、Shaoshuai Shi、Xiaojuan Qi
- **机构：** 香港大学；滴滴出行 Voyager Research
- **发表：** ECCV 2026，353–371 页；海报条目 3189。
- **会议原文：** [ECCV 条目](https://eccv.ecva.net/virtual/2026/poster/3189) · [会议 PDF](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/275.pdf)
- **arXiv：** [2607.11588v3](https://arxiv.org/abs/2607.11588v3) · [PDF（含补充材料）](https://arxiv.org/pdf/2607.11588v3)
- **核对范围：** 会议 PDF 19 页正文的作者、方法、表 2–6 及结论；通读 arXiv v3 PDF 共 28 页，含正文 §1–6、附录 A–E、算法、图表口径与局限；参考文献用于定位，不声称通读被引文献。
- **通读：** 已完成
- **入库日期：** 2026-12-09

## 要点

- Stage I：DINOv3 初始化 ViT，在约 1,020 万张跨域样本上学习仿射不变点图与可靠性掩码；按标签类型使用全局对齐、局部球面邻域、法线、边缘与掩码监督。
- Stage II：切平面的有界二维偏移更新射线方向并保持原欧氏距离；再用逐像素正尺度完成米制校准。尺度监督把真值点投影到修正后的相对射线，截断到物理范围后在 log 域监督。保留相对几何约束。
- 附录 C 的 23,700 张渲染图含 22,900 张主训练图、400 张物体子集和 400 张未用于训练的渲染；固定焦距对照为 1,320 px，场景与轨迹保持一致。
- 表 2（七个有效米制数据集，MoGe 预处理协议）：FoundationGeo 的平均 AbsRel 14.8%、δ₁ 80.8%，MoGe-2 为 15.7%、76.8%。NYUv2 与 ETH3D 上 MoGe-2 指标更好；相对深度另计八个数据集。
- 表 5 多焦距 FGD 相对不加 FGD：DIODE δ₁ 55.2%→69.7%，DDAD 69.6%→74.7%。表 6 平均角误差 2.889°→2.355°；不能解读成所有深度指标同步提升。
- 附录 E：焦距是本文干预的相机维度，不代表覆盖畸变、主点、传感器尺寸或全部成像条件；七个合成场景的资产多样性也有限。

## 对应节点
- [FoundationGeo](../../wiki/entities/paper-foundationgeo.md)
