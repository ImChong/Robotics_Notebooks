# TokenGeo · 论文一手资料归档

- **原文：** [arXiv:2612.25006v1](https://arxiv.org/abs/2612.25006v1) · [HTML](https://arxiv.org/html/2612.25006v1) · [PDF](https://arxiv.org/pdf/2612.25006v1)
- **作者：** Cong Pan、Yueqiang Tang、Wentong Li、Jie Qin（通讯作者）；南京航空航天大学人工智能学院（College of Artificial Intelligence, Nanjing University of Aeronautics and Astronautics）。
- **首发日期：** 2026-12-15；本次以 arXiv v1 图表为准。论文页脚与作者仓库引用标注 AAAI 2027，未另外核对会议录。
- **核对范围：** 已公开 PDF 全 9 页正文、公式、图 1–4、表 1–5 和参考文献；与 HTML 及官方仓库交叉核对。正文提及 Appendix 中的补充采样、双向评分及更多跨数据集结果，但 v1 PDF/HTML 和所查仓库均未包含该附录，无法通读未公开部分，未引用其缺失数据。
- **通读：** 已完成
- **一手实现：** [官方 GitHub](https://github.com/YQtang04/TokenGeo) · [实现核对归档](../repos/tokengeo.md)。未运行模型及数据集评测。

作者的主要实验为跨视角图像检索。表 4 的 Dis@1 是检索到的参考图块中心与查询位置的距离，并非机器人闭环定位误差；表 1 的运行时间包含几何生成及检索，不是控制频率。单帧、14 帧及不同数据集协议不能混为同一种实验。

- [知识库详情](../../wiki/entities/paper-tokengeo.md)
