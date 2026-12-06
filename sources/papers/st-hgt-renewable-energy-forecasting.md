# Spatio-Temporal Hybrid Graph-Transformer Model for High-Fidelity Renewable Energy Forecasting

- **作者与版本：** Muhammad Ali Iqbal、Junho Ahn、Soo Kyun Kim；Journal of Modern Power Systems and Clean Energy 14(4):1348–1360（2026）
- **原文：** [主来源](https://www.mpce.info/mpce/article/html/202604015) · [期刊站](https://www.mpce.info/mpce/home) · [IEEE PDF 入口](https://ieeexplore.ieee.org/iel8/8685265/8816648/11434871.pdf) · [期刊文章记录](https://www.mpce.info/mpce/article/abstract/202604015)
- **通读：** 已完成
- **核对范围：** 通读期刊官方 HTML 正文 I–VII（包括表 II–XI、消融和概率预测），逐项核对时间窗、次日口径和风光分别训练。
- **对应节点：** [ST-HGT：可再生能源预测的时空混合图 Transformer](../../wiki/entities/paper-st-hgt-renewable-energy-forecasting.md)

**核对摘要：** 用距离和相关性的站点图、图注意力和四个并行时序专家预测次日风电与光伏发电量。

**实验口径：** 表 III 风电完整模型 RMSE 为 853 kWh、R² 为 0.99；去掉 GAT 后 R² 为 0.90。表 VI–VII 光伏完整模型 RMSE 21.71 kWh、R² 0.999，Informer 基线 RMSE 527.64 kWh。表 VIII–XI 还按站点和条件报告预测区间覆盖率与宽度。

**边界：** 日级同区域评估不能证明小时级或跨电网迁移；作者说明站点小时级电量没有公开。主表中不使用空间图的基线按站点训练，和模型使用跨站信息不是同输入范围的架构消融。未核实官方实现或电网实装。
