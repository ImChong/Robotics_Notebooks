# Axolotl3D: a Unified Framework for Faithful 3D Shape Completion｜论文原文核对

- **类型：** paper
- **arXiv 版本：** [2607.20660v1](https://arxiv.org/abs/2607.20660v1)
- **原文 PDF：** https://arxiv.org/pdf/2607.20660v1
- **通读：** 已完成
- **核对范围：** 正文 §1–5 与附录 A–E（架构、数据处理、实验细节、无 ICP 评测与局限）。
- **核对日期：** 2026-12-08。

## 评测与适用边界

表 1 的默认比较采用归一化与 ICP 对齐。Toys4k 单视图合成遮挡 F-score 0.9046（ShapeR 0.7453），六视图 OmniObject3D 的 vIoU 与 CD 并非全部领先。附录 D.1 单列无 ICP 结果；附录 E 列出固定训练相机、噪声、稀疏点以及薄结构边界。

本次仅核对一手论文或公开项目材料，未下载模型、执行仿真、训练或上机。

对应[知识页](../../wiki/entities/paper-axolotl3d.md)。
