# Robust Monte Carlo Localization for Mobile Robots
- **作者：** Sebastian Thrun、Dieter Fox、Wolfram Burgard、Frank Dellaert
- **机构：** Carnegie Mellon University、University of Freiburg（作者预印本署名）
- **发表：** Artificial Intelligence 128(1–2), 99–141, 2001；DOI <https://doi.org/10.1016/S0004-3702(01)00069-8>
- **原文：** <https://publications.ri.cmu.edu/storage/publications/pub_files/pub2/thrun_sebastian_2001_1/thrun_sebastian_2001_1.pdf>
- **核对范围：** CMU 官方作者接收预印本，2000-12-03，41页全文 Sec.1–8、Eq.1–22、Fig.1–20、Table1–2、63条参考文献；未另取得出版社最终排版全文；未独立复跑。
- **通读：** 已完成

常规运动提议与窄观测似然错配、对偶提议只看片刻观测易受噪声干扰。混合采样比例0.1，使用观测特征条件下学习的密度树产生位姿，经前向预测的密度或反投影前驱先验赋权。三种对偶赋权方法中第一种未实施，其余两种测试。模拟每数据点1000次，1%观测噪声 mixture 24.6cm、常规238cm、dual293cm；50粒子仍有效。Minerva 激光数据人工加入里程计错位，以偏差>2m的时间占比作错误率，较标准 MCL 下降最高70%，较掺5%均匀粒子下降32%。视觉4000s/20740图像单次回放，630s 后丢失并恢复；不能作为统计显著性证明。Nav2 的全图均匀随机补样不是本文观测条件采样；未找到原论文作者运行代码。

映射：[Mixture-MCL](../../wiki/entities/paper-robust-mcl-2001.md)。
