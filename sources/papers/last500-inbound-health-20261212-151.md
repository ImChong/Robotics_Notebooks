# AVGGT：多视图几何注意力加速：原文核对

- **类型：** papers
- **固定原文：** <https://arxiv.org/pdf/2512.02541v1>
- **核对范围：** arXiv v1 主文与 Supplementary Materials，Tables 1–10。
- **通读：** 已完成

Tables 1–2 在两个稀疏输入基准报告相机位姿，Table 3 改测 DTU 点图，而 Table 4 采用 7-Scenes 密集输入。

稀疏与密集实验都须保持输入帧数、重叠、误差量和硬件，才比较注意力加速与几何质量。

吞吐加速不能等价成任意视图覆盖、动态遮挡或导航闭环中的质量提高。
