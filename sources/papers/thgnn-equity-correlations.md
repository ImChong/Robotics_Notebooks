# Forecasting Equity Correlations with Hybrid Transformer Graph Neural Network

- **作者与版本：** Jack Fanshawe、Rumi Masih、Alexander Cameron；arXiv v1（2026-01-08）
- **原文：** [主来源](https://arxiv.org/html/2601.04602v1) · [PDF](https://arxiv.org/pdf/2601.04602v1) · [代码固定版本](https://github.com/flywiththetide/Forecasting-Equity-Correlations-with-Hybrid-Transformer-Graph-Neural-Network/tree/2e35b90488b61a5d45e34c1f8ef042fda182caaa)
- **通读：** 已完成
- **核对范围：** arXiv v1 正文第 1–7 节、附录 A.1–A.5，并核对官方演示 main.py。
- **对应节点：** [混合 Transformer 与图神经网络预测股票相关性](../../wiki/entities/paper-thgnn-equity-correlations.md)

**核对摘要：** 估计未来十日股票对的相关性，并把历史相关性作为基线，在 Fisher z 空间预测修正量。

**实验口径：** 表 1 的 2019–2024 样本外对照中，持久基线到 THGNN 的 MAE 从 0.3071 到 0.2302，RMSE 从 0.3852 到 0.2940，Pearson 从 0.310 到 0.778。

**边界：** 股票对与重叠窗口不是相互独立的样本；压力时期误差仍会上升。预测误差不等于交易收益。演示用 yfinance，而非论文数据，未核实根目录许可证或运行重现实验。 演示用 30 日窗口计算基础相关，且训练末端的预测标签可跨到验证起始日期；这两点是演示代码的口径，不归因于论文。
