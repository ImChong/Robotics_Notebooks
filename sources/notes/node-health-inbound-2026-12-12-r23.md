# 原文核对：Hand Visibility Detector：逐关节手部可见性

- **原文：** <https://arxiv.org/pdf/2608.11574v1>
- **通读：** 已完成
- **归档依据：** arXiv 作者全文 PDF（7 页）、[仓库既有来源归档](../papers/hand_visibility_detector_arxiv_2608_11574.md)
- **核对范围：** 正文方法、HInt 结果、骨干/输出头消融、几何下游与参考文献。

## 核对记录

表 1 的 HInt 全模型 mAP 0.931 和 F1 0.896 是可见性分类；表 2 冻结 HaMeR 的 mAP 0.932 与 WiLoR 0.931 接近，不能宣称所有骨干和指标均领先。首选看几何下游的多视角误差，而不是把分类分数当作毫米误差。
