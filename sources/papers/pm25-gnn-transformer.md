# A graph neural network and Transformer-based model for PM2.5 prediction through spatiotemporal correlation

- **作者与版本：** Yao Ye、Yong Cao、Yibo Dong、Hua Yan；Environmental Modelling & Software 191:106501（2025）
- **原文：** [主来源](https://www.sciencedirect.com/science/article/pii/S1364815225001859) · [作者预印本入口](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4979506)
- **通读：** 未完成
- **核对范围：** 核对出版方摘要和引言可见部分、SSRN 作者稿记录；没有取得可通读版本。
- **对应节点：** [利用时空相关性的 GNN–Transformer 城市 PM2.5 预测](../../wiki/entities/paper-pm25-gnn-transformer.md)

**核对摘要：** 先用相位同步筛选邻近城市，再通过 GNN 和 Transformer 预测目标城市 PM2.5。

**实验口径：** 摘要报告华北平原及长江中下游实验，3 小时 MAE 为 6.35、R² 为 0.97；24 小时为 18.66、0.76。尚未核对这些数值的聚合和切分细节。

**边界：** 城市序列相关性不等于可归因的污染传输，未核实正式开源代码或阈值评测设置。
