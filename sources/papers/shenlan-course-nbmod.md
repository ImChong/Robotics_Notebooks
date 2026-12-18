# NBMOD: Find It and Grasp It in Noisy Background

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2306.10265) · [arXiv 摘要](https://arxiv.org/abs/2306.10265)
- **核对范围：** 下载并核对作者 PDF（14 页，v1）标题、方法与本文引用的评测口径；尚未完成逐节、全部实验与附录复读。
- **通读：** 未完成
- **版本指纹：** SHA-256 `2ea7dec1c4bd2145f517e844b4c1e43c3d63ee50cf97cacea746496ea5c96dfc`。
- **作者仓入口：** [Grasp-Detection-NBMOD 固定提交](https://github.com/kmittle/Grasp-Detection-NBMOD/tree/41fe70a47d9ea4a3dc598122b1fd4ac017c3449e)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：NBMOD（Noisy Background Multi-Object Dataset）收录 31,500 张 RGB-D 图像、20 类水果；论文用 Rotation Anchor Mechanism（RAM）编码旋转的抓取候选。
2. 指标与条件：应在三组布景各自报告结果；论文中的检测准确率不是实际取物成功率。
3. 使用边界：水果域、背景扰动、标注方式会左右泛化；不是通用 6DoF 抓取基准。

对 wiki 的映射：[NBMOD：有背景干扰的目标抓取数据](../../wiki/entities/paper-nbmod.md)。
