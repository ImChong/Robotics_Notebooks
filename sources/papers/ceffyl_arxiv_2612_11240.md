# CEFFYL: Modelling Deformable Object Shape for Improved Point Tracking

- **类型：** paper
- **原文：** [arXiv v1](https://arxiv.org/abs/2612.11240v1) · [PDF](https://arxiv.org/pdf/2612.11240v1)
- **作者：** Rhodri Guerrier、Ahmad Darkhalil、Adam W. Harley、Dima Damen
- **机构：** 布里斯托大学（University of Bristol）、Meta Reality Labs Research
- **版本：** v1，2026-12-07；项目页标注 ICLR 2027
- **项目页：** https://rhodriguerrier.github.io/CEFFYL/
- **代码：** https://github.com/rhodriguerrier/CEFFYL
- **核对范围：** arXiv PDF 20 页（正文 §1–5、图表及附录 A.1–A.7），项目页、官方仓库训练和评估入口、网络与数据读取器、HF 模型清单及 Showground 清单。
- **通读：** 已完成

## 原文核对与 wiki 映射

- §3：成对图像预测规范形状、多层点图、占据及描述符；几何近邻筛选和描述符重排。映射 [独立节点](../../wiki/entities/paper-ceffyl.md)。
- §4 表 1：Horse10/PFERD/Showground Horse 的 d_avg 63.4/83.9/62.3；与使用同样 SAM3 裁剪的 AllTracker 相比分别 +9.1/+18.4/+15.2 点。项目页摘要的 Horse10 +8.9 和 DualPM +7.9 不同于论文表 1；保留各自版本而不混用。
- 附录 A.3：训练动作继承 PFERD 动捕，未见马 ID=3 单独评测 88.6 vs DualPM 81.1 vs AllTracker+SAM3 67.3；并非主结果全部严格独立。
- 附录 A.6–7：Showground 为每类 10 个视频、每五帧人工标注（含遮挡/out-of-view）；跨物种定量主结果来自额外类别模型或联合模型。作者说明 Meta 参与者仅提供建议，没有取得模型或数据。
