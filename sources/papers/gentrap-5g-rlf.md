# A Generalized GNN-Transformer-Based Radio Link Failure Prediction Framework in 5G RAN

- **作者与版本：** Kazi Hasan、Khaleda Papry、Thomas Trappenberg、Israat Haque；IEEE Transactions on Machine Learning in Communications and Networking 3:710–724（2025）
- **原文：** [主来源](https://ieeexplore.ieee.org/document/11018489/) · [同研究的较早作者稿](https://arxiv.org/html/2407.05197v1) · [出版版全文镜像](https://www.researchgate.net/publication/392258533_A_Generalized_GNN-Transformer-Based_Radio_Link_Failure_Prediction_Framework_in_5G_RAN) · [Turkcell 基准数据](https://github.com/Turkcell/ITU-AIMLin5GChallenge-2021)
- **通读：** 已完成
- **核对范围：** 读作者稿第 I–VIII 节，对照最终发表版标题、作者及实验表。预印本作者和题名与定稿有差异，不另立节点。
- **对应节点：** [GenTrap：基于 GNN–Transformer 的 5G 无线链路故障预测](../../wiki/entities/paper-gentrap-5g-rlf.md)

**核对摘要：** 将链路 KPI 与附近气象站组合，按候选站聚合时间特征，并预测次日链路故障。

**实验口径：** Turkcell 城市与乡村约 260 万 KPI 点。定稿最佳 F1 分别为乡村 0.93、城市 0.79；预印本表 III 在部分链路训练／整个乡村拓扑评测的设定下，平均 F1 0.70，对照 LSTM+ 为 0.63，属不同实验。

**边界：** 最佳划分不代表所有线路，也不等于换运营商或完全隔离的新站点验证。原论文所列代码入口本次 HTTP 410，未核实可执行实现。
