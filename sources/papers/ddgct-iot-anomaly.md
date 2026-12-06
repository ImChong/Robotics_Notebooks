# Dynamic deep graph convolution with enhanced transformer networks for time series anomaly detection in IoT

- **作者与版本：** Rong Gao、Zhiwei Chen、Xinyun Wu、Yonghong Yu、Li Zhang；Cluster Computing 28:15（2025 卷，2024-10-17 线上出版）。
- **原文：** [出版页](https://link.springer.com/article/10.1007/s10586-024-04707-w) · [Royal Holloway 作者接收稿 PDF](https://pure.royalholloway.ac.uk/ws/files/63662617/Cluster_Computing.pdf)。
- **通读：** 已完成
- **核对范围：** 作者接收稿 PDF 30 页，含第 1–5 节、图 1–6、表 1–3、式 23–27、数据声明和参考文献；用出版方和机构记录核对身份，未将接收稿页码当成出版版页码。
- **对应节点：** [DDGCT](../../wiki/entities/paper-ddgct-iot-anomaly.md)

**核对摘要：** 逐层动态图与通道独立分块编码，融合后用下一时刻的预测残差和 SPOT 作异常判定。

**实验口径：** 五套历史基准、point adjustment；表 2–3 的 “AUC” 在第 4.4 节写成准确率公式。与逐点 F1、ROC AUC 和实时告警延迟分别记录。

**边界：** [SMD](https://github.com/NetManAIOps/OmniAnomaly) 与 [SMAP/MSL](https://github.com/khundman/telemanom) 是基准入口，不是 DDGCT 实现。未确认官方模型代码或权重。
