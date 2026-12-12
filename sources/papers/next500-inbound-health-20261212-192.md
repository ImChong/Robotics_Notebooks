# CoReMatch（arXiv:2611.03932）：原文核对

- **类型：** papers
- **固定原文：** <https://arxiv.org/pdf/2611.03932v2>
- **核对范围：** 相对姿态、表 1、硬件局限。
- **通读：** 已完成

表 1 时间是在 AGX Orin、batch 1、FP16 测得；训练统一使用 MegaDepth，评测含 ScanNet。

报告两数据集 AUC 和目标硬件时间，别混用不同批量。

GPU 优化结果不自动外推到其他加速器。
