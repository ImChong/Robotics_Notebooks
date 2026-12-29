# Monte Carlo Localization: Efficient Position Estimation for Mobile Robots
- **作者：** Dieter Fox、Wolfram Burgard、Frank Dellaert、Sebastian Thrun
- **机构：** Carnegie Mellon University、University of Bonn
- **发表：** AAAI 1999；[机构记录](https://publications.ri.cmu.edu/monte-carlo-localization-efficient-position-estimation-for-mobile-robots)
- **原文：** <https://www.cs.cmu.edu/~thrun/papers/fox.aaai99.pdf>
- **核对范围：** 作者机构 PDF 全文 6 页，Introduction、Markov Localization、Prior Work、MCL、Adaptive Sample Set Sizes、实验、Conclusion、参考文献、Fig.1–10、Eq.(1)–(4)；未独立复跑。
- **通读：** 已完成

要点：带权连续位姿粒子实现非高斯、多峰 Bayes 定位；选上一粒子、采样运动、按传感器似然加权和归一化。早期自适应基于未归一化权重和达到阈值，少量均匀采样帮助脱困，尚非后来的 KLD。Fig.2–4 RHINO 对称环境消歧；Fig.6 实时条件下约 1000–5000 粒子最佳，20cm 网格相较 5000 样本约10倍内存；全局初期单扫描网格最高120s、MCL低于3s，锁定后两者相当。Minerva 700m 顶视图像定位可恢复但部分误差>1m。Fig.10 以人为注入里程计错误（方向180±90°、平移±2m，0.01概率每米）对比固定/自适应，不能当作真机被物理搬移成功率。无官方算法代码核实；历史论文非现代 Nav2 性能基准。

映射：[MCL](../../wiki/entities/paper-mcl-1999.md)。
