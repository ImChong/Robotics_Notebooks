# MERLoc: Robust Robot Localization in Dynamic Environments with Pose-Based Retrieval over 3D Gaussian Splatting References

- **作者：** Michael Baumgartner、Dario Mylonopoulos、Sammy Christen、Markus Gross、Moritz Bächer
- **机构：** 苏黎世联邦理工学院（ETH Zürich）、迪士尼研究（Disney Research）
- **版本：** arXiv:2611.34932v1，2026-11-25，预印本。
- **原文：** [摘要](https://arxiv.org/abs/2611.34932) · [HTML](https://arxiv.org/html/2611.34932v1) · [PDF](https://arxiv.org/pdf/2611.34932v1) · [Disney Research 官方演示](https://www.youtube.com/watch?v=JMwCxz9JZyg)
- **核对范围：** v1 PDF §I–V、图 1–8、表 I–III 及参考文献；核对官方演示入口和论文、演示所指公开资源。未运行定位或导航实验。
- **通读：** 已完成

## 原文证据

- §III：离线从米制场景扫描和碰撞网格采样实际可达的相机位姿，按目标内参渲染 RGB/深度，缓存后端所需参考特征并建位姿/外观双索引。在线用上一帧解或里程计给的先验，通过位置半径、视线方向排序、近邻选取依次检索；初始化、候选不足或连续失败达到阈值时转外观检索。
- §IV-D、表 III：在 14.2 m² 动捕场景录制静态及动态序列，真实图像以 10 Hz 离线查询。五后端×两分割中，九组相较普通 VPR 的位置 RMSE 下降约 15%–60%；π³ 动态分割反例从 29.7 cm 恶化到 34.8 cm。经典后端 + FRM 在动态分割为 86.4% Recall@5 cm/5°、8.2 cm RMSE。
- §IV-E–F：Jetson Orin NX 16 GB 仅经典后端 K=4 达到目标 5 Hz；实际走廊是两次导航试验、分别四个/三个目标、使用里程计传播先验。参考缓存的覆盖、显存和磁盘开销取决于平台、位姿采样带、密度与后端。论文未给出独立 MERLoc 实现仓库或数据下载；公共相对定位后端不是论文实现。

- **Wiki：** [MERLoc](../../wiki/entities/paper-merloc.md)
