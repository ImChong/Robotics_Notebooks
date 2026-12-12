# Context-based Affordance Segmentation from 2D Images for Robot Actions / 从二维图像按场景上下文分割机器人可供性

> 一手资料核对，保留链接与结论，不转存出版社正文。

- **原始链接：** <https://eckerlab.org/pdf/affordance_segmentation_preprint.pdf>（PDF SHA-256：`8a42a41adde6eaa67e0f815845a9d61f141e68022199dffbdcda61fae54b11db`）
- **通读：** 已完成
- **核对范围：** 哥廷根大学作者实验室公开的 18 页作者稿、表 1–7 和机器人演示小节。
- **核对日期：** 2026-12-12。
- **沉淀：** [独立论文节点](../../wiki/entities/paper-aff-context-based-affordance-segmentation-from-2d-images-for.md)。

## 方法、评测与边界

- 转换表把已有场景对象、部件语义映射到 12 类可重叠的可供性标签；无法可靠映射的值记为未知，选择性 BCE 不把未知当负例。全卷积编码和解码用图像上下文输出各可供性概率图，另用仿真样本补充监督。
- 论文从现有图像标注构建约 22,000 个部分标注样本。表 4 把自动转换的 ADEE 与人工修正的 Expert50 分列，也把两种 IoU 二值化阈值和 mAP 分开；后续机器人演示不与这些像素分数混报。
- 对象部件转换规则可能遗漏语境和交互对象状态；真人或场景未知标签并非负类。

## 可复现边界

作者公开的是简化版，README 指定 PyTorch 0.4 和独立 DRN 依赖，Expert50 原图不随仓提供。未下载外部权重、未跑训练。 源码或项目入口：<https://gitlab.gwdg.de/cns-group-public/aff-seg/-/tree/44389fce0af79db36499d1efd8bfae65e8486283>。
