# Double Deep Q-Learning and Faster R-CNN-Based Autonomous Vehicle Navigation and Obstacle Avoidance in Dynamic Environment

- **类型：** paper（期刊正式出版版）
- **作者：** Razin Bin Issa、Modhumonty Das、Md. Saferi Rahman、Monika Barua、Md. Khalilur Rhaman、Kazi Shah Nawaz Ripon、Md. Golam Rabiul Alam
- **机构：** 孟加拉国 BRAC 大学（BRAC University）、挪威东福尔大学学院（Østfold University College）
- **出版：** Sensors 2021, 21(4), 1468；2021-02-20
- **原文：** [MDPI 出版者全文](https://www.mdpi.com/1424-8220/21/4/1468) · [PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7923439/) · [DOI](https://doi.org/10.3390/s21041468)
- **核对范围：** 2026-12-04，全文 §1–8 和数据可用性声明，重点核对式 (2)–(3)、图 1、4、7、22–24 和表 3。
- **通读：** 已完成
- **许可：** 文章 CC BY 4.0；文章许可并不等于游戏或训练资源许可。
- **配套实现：** 期刊全文未链接官方项目代码、权重或论文用数据子集；数据可用性声明标为不适用。未把第三方检测器与游戏资源视为该论文的复现包。

## 原文证据与映射

1. §3 的障碍检测分支以 Open Images V5 子集训练 Faster R-CNN Inception V2，分别使用 8,335/2,360 张训练/测试图像，覆盖七类。对 wiki 的映射：[检测与决策分工](../../wiki/entities/paper-ddqn-faster-rcnn-driving.md#核心原理)。
2. §4 以 DDQN 解离动作选择和价值估计；§5 图 7 把视觉分类线索并入游戏中的导航决策。对 wiki 的映射：[主干流程](../../wiki/entities/paper-ddqn-faster-rcnn-driving.md#流程总览)。
3. §6–8 分别给出 94.06% 分类准确率、游戏中的换道及 Q 值对比，以及仅用视觉和未上实车的局限。对 wiki 的映射：[评测与对比](../../wiki/entities/paper-ddqn-faster-rcnn-driving.md#评测与对比)。
