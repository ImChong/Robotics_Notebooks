# KLD-Sampling: Adaptive Particle Filters
- **作者：** Dieter Fox
- **机构：** University of Washington
- **发表：** NIPS 2001, Advances in NIPS 14
- **原文：** <https://papers.neurips.cc/paper_files/paper/2001/file/c5b2cebf15b205503560c4e8e6d1ea78-Paper.pdf>
- **出版页：** <https://papers.neurips.cc/paper_files/paper/2001/hash/c5b2cebf15b205503560c4e8e6d1ea78-Abstract.html>
- **核对范围：** 8 页全文，Sec.1–5、Eq.1–7、Fig.1–2、Table1、12 条参考文献；未独立复跑。
- **通读：** 已完成

关键在 multinomial 的似然比统计量渐近卡方，从非空 bin 数估计自由度 k−1，n=chi-square quantile/(2 epsilon)，Wilson–Hilferty 近似使用正态分位数 z 而不是概率。实际逐样本计数直到阈值；固定离散网格 50cm×50cm×10deg，99%置信设置，最大100,000样本。未知真实后验，用200,000粒子参考集，16次全局定位每次约150点，无实时约束下 KLD ~3000 个、固定 ~50000 个、似然法 ~36000 个达到 KL<.25。按实际时间戳丢帧的实时实验最低平均定位误差 44/79/114cm；参考位置来自激光估计，不能当独立真值。未核实作者代码。 

映射：[KLD Sampling](../../wiki/entities/paper-kld-sampling-2001.md)。
