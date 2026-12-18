# NBMOD: Find It and Grasp It in Noisy Background

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2306.10265) · [arXiv 摘要](https://arxiv.org/abs/2306.10265)
- **核对范围：** arXiv v1 全文 14 页，§§I–VI、RAM 式 1–10、图 1–10、表 I–VII；核对数据三分组、参数敏感性与局限。
- **通读：** 已完成
- **版本指纹：** SHA-256 `2ea7dec1c4bd2145f517e844b4c1e43c3d63ee50cf97cacea746496ea5c96dfc`。
- **作者仓入口：** [Grasp-Detection-NBMOD 固定提交](https://github.com/kmittle/Grasp-Detection-NBMOD/tree/41fe70a47d9ea4a3dc598122b1fd4ac017c3449e)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：NBMOD（Noisy Background Multi-Object Dataset）收录 31,500 张 RGB-D 图像、20 类水果；论文用 Rotation Anchor Mechanism（RAM）编码旋转的抓取候选。
2. 指标与条件：应在三组布景各自报告结果；论文中的检测准确率不是实际取物成功率。
3. 使用边界：水果域、背景扰动、标注方式会左右泛化；不是通用 6DoF 抓取基准。

对 wiki 的映射：[NBMOD：有背景干扰的目标抓取数据](../../wiki/entities/paper-nbmod.md)。

## 全文复核

SSS/NSS/MOS 分别含 13,500／13,000／5,000 张图像。量化测试只用 SSS/NSS 各 500 张；RAGT-3/3 的 99.0% 是两组判矩形命中结果，MOS 无该量化结果，也不是机器人取物成功率。
