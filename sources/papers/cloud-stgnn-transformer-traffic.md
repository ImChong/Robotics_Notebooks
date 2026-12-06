# A Cloud-Based Spatio-Temporal GNN-Transformer Hybrid Model for Traffic Flow Forecasting with External Feature Integration

- **作者与版本：** Zhuo Zheng、Lingran Meng、Ziyu Lin；arXiv v1（2025-10-30）
- **原文：** [主来源](https://arxiv.org/abs/2510.27039v1) · [PDF](https://arxiv.org/pdf/2510.27039v1) · [同题期刊稿](https://fsrma.org/index.php/FSRMA/article/download/90/84)
- **通读：** 已完成
- **核对范围：** 通读 arXiv v1 第 1–5 节、实验表 1 与部署讨论；同题期刊稿只作版本入口。
- **对应节点：** [基于云端的时空 GNN–Transformer 交通预测](../../wiki/entities/paper-cloud-stgnn-transformer-traffic.md)

**核对摘要：** 在道路有向图上聚合空间信号，以 Transformer 建模时间，再加入天气、节假日和事故等上下文预测流量。

**实验口径：** 表 1 混合模型 MAE／RMSE／R² 为 10.53／17.92／0.90，Transformer 对照为 12.72／20.16／0.86，表中还列 LSTM、GRU 和 TCN；摘要提及的 GCN 并没有独立的表格行。

**边界：** 作者称六个月逾 500 万条分钟记录、300 路段节点，但城市、时序切分和预测步长披露不足；未核实发布同款数据或实现，也未给出云端端到端服务实测。
