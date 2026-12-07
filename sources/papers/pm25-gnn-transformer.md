# A graph neural network and Transformer-based model for PM2.5 prediction through spatiotemporal correlation

- **作者与版本：** Yao Ye、Yong Cao、Yibo Dong、Hua Yan；Environmental Modelling & Software 191:106501（2025），DOI 10.1016/j.envsoft.2025.106501。
- **原文：** [出版页](https://www.sciencedirect.com/science/article/pii/S1364815225001859) · [SSRN 作者稿记录](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4979506) · [作者稿 PDF](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=4979506&mirid=1)。
- **通读：** 已完成
- **核对范围：** SSRN 4979506 作者预印本 PDF 25 页，含方法、第 3.1–3.2 节、表 1–5、图 1–6、代码数据声明及参考文献；出版页用于匹配版本，不声称通读出版排版版。
- **对应节点：** [GNN–Transformer PM2.5 预测](../../wiki/entities/paper-pm25-gnn-transformer.md)
- **官方源码：** [代码与数据](https://github.com/1363285316/GNN-Transformer/tree/747c88390c3c649d13951f38e5b3da5e59bd0cc4) · [本库核对记录](../repos/pm25-gnn-transformer.md)。

**核对摘要：** 同步估计筛邻域、GNN 汇入地理与风场、Transformer 做多时距浓度预测。

**实验口径：** 时间维 8:1:1；表 4 分 3、6、9、15、24 小时，表 5 是 75 µg/m³ 的事件阈值，不能与浓度误差混为一谈。

**边界：** 图 5 同步性展示用完整数据；未明确最后的邻域选择只使用训练时段。预印本表 2 的 20 城与同节最优阈值实验的 10 城需区分。
