# iPlanner: Imperative Path Planning

- **类型：** paper
- **作者：** Fan Yang、Chen Wang、Cesar Cadena、Marco Hutter
- **机构：** ETH Zürich；State University of New York at Buffalo
- **会议：** RSS 2023，[DOI](https://doi.org/10.15607/RSS.2023.XIX.064)
- **原文：** [正式版](https://roboticsproceedings.org/rss19/p064.pdf) · [arXiv v3](https://arxiv.org/abs/2302.11434v3)
- **核对范围：** 正式会议 PDF 9 页，§I–VII、公式1–11、表I–II、图1–11、参考文献；无附录；arXiv 提交记录最新 v3（2023-05-24，9页），未声明与正式 PDF 字节相同。对照官方项目页及固定源码。
- **通读：** 已完成

离线深度与位姿重建并平滑 ESDF，训练使用任务损失替代示范标签；近似双层优化通过轨迹插值、地图代价、关键点网络可微链传播。表 I 总体 SPL 89.52%，对照 86.13/47.80/71.21%；表 II RTX3080 推理 5.9 ms，Jetson Orin 11.4 ms，MP 24.9 ms。约 30k 图像中 10k 真机，不能称无真实数据；AnyMal+D435 人工逐个目标，实机展示不提供重复成功率。§VI 后续工作包括时间变化代价图及记忆的动/静态冲突。

- **对 wiki 的映射：** [iPlanner](../../wiki/entities/paper-iplanner.md)
